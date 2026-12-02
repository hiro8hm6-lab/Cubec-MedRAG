import sys
import types

# ragas が古い langchain_community.chat_models.vertexai を参照するエラーを回避
dummy_vertexai = types.ModuleType("langchain_community.chat_models.vertexai")
dummy_vertexai.ChatVertexAI = object
sys.modules["langchain_community.chat_models.vertexai"] = dummy_vertexai

import json
import os
import time
from typing import Any
import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from ragas import evaluate
from ragas.metrics import faithfulness
from rag_backend import (
    DailyQuotaExceededError,
    _is_retryable_error,
    is_daily_quota_error,
    query_rag_single_paper,
)

load_dotenv()


def _get_gemini_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "環境変数 GEMINI_API_KEY（または GOOGLE_API_KEY）が設定されていません。.env を確認してください。"
        )
    return api_key


def _load_cache(cache_path: str) -> dict[str, dict[str, Any]]:
    """既存のキャッシュ（質問キー -> 評価レコード）を読み込む"""
    if not os.path.exists(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def _save_cache(cache_path: str, cache_map: dict[str, dict[str, Any]]) -> None:
    """生成済みの回答・コンテキストを中間キャッシュへ保存する"""
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache_map, f, ensure_ascii=False, indent=2)


def _evaluate_with_retry(
    hf_dataset: Dataset,
    eval_models: list[str] | None = None,
    max_retries_per_model: int = 5,
    base_delay: float = 3.0,
    max_sleep: float = 25.0,
):
    """RAGAS評価を実行し、一時的エラーは待機リトライ、日次上限は即停止する"""
    if eval_models is None:
        eval_models = [
            "gemini-3.8-flash",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
        ]

    api_key = _get_gemini_api_key()
    last_error: Exception | None = None

    for model_name in eval_models:
        evaluator_llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            max_retries=2,
        )
        for attempt in range(1, max_retries_per_model + 1):
            try:
                return evaluate(
                    dataset=hf_dataset,
                    metrics=[faithfulness],
                    llm=evaluator_llm,
                )
            except Exception as exc:
                if is_daily_quota_error(exc):
                    raise DailyQuotaExceededError(
                        f"[RAGAS評価 | {model_name}] 1日あたりのAPI上限（RPD）に達したため即時停止します: {exc}"
                    ) from exc
                last_error = exc
                if not _is_retryable_error(exc):
                    raise
                if attempt < max_retries_per_model:
                    sleep_sec = min(base_delay * (2 ** (attempt - 1)), max_sleep)
                    print(
                        f"[RAGAS評価 | {model_name}] 一時的エラーのため {sleep_sec:.1f}秒 待機して再試行します "
                        f"({attempt}/{max_retries_per_model}): {exc}"
                    )
                    time.sleep(sleep_sec)
                else:
                    print(f"[RAGAS評価 | {model_name}] 再試行上限に達しました。次の候補モデルへ切り替えます。")

    raise RuntimeError(f"すべての評価モデルでRAGAS評価に失敗しました: {last_error}")


def run_ragas_evaluation(
    dataset_path: str = "eval_dataset.json",
    output_csv: str = "ragas_eval_results.csv",
    cache_path: str = "eval_cache.json",
    top_k: int = 3,
    sleep_between_items: float = 18.0,
    max_items: int | None = 3,
) -> pd.DataFrame | None:
    """API消費を抑えつつ、キャッシュを活用しながらFaithfulnessを計測する"""
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"評価データセットが見つかりません: {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as f:
        eval_items: list[dict[str, Any]] = json.load(f)

    if len(eval_items) == 0:
        raise ValueError("eval_dataset.json に評価項目が1件も含まれていません。")

    if max_items is not None:
        eval_items = eval_items[:max_items]

    cache_map = _load_cache(cache_path)
    records: list[dict[str, Any]] = []

    try:
        for idx, item in enumerate(eval_items, start=1):
            pdf_file = item["pdf_file"]
            question = item["question"]
            ground_truth = item["ground_truth"]
            cache_key = f"{pdf_file}::{question}"

            if cache_key in cache_map and cache_map[cache_key].get("answer"):
                print(f"[{idx}/{len(eval_items)}] キャッシュ再利用（API消費なし）: {question[:30]}...")
                cached = cache_map[cache_key]
                records.append({
                    "question": cached["question"],
                    "answer": cached["answer"],
                    "contexts": cached["contexts"],
                    "ground_truth": cached["ground_truth"],
                })
                continue

            print(f"[{idx}/{len(eval_items)}] RAG回答生成中: {pdf_file} | {question[:30]}...")
            result_dict = query_rag_single_paper(pdf_file, question, top_k=top_k)
            contexts = [src["text"] for src in result_dict["sources"]]

            rec = {
                "question": question,
                "answer": result_dict["answer"],
                "contexts": contexts,
                "ground_truth": ground_truth,
            }
            cache_map[cache_key] = rec
            _save_cache(cache_path, cache_map)
            records.append(rec)

            if idx < len(eval_items) and sleep_between_items > 0:
                time.sleep(sleep_between_items)

    except DailyQuotaExceededError as exc:
        print(f"\n[中断] {exc}")
        print(f"これまでに生成した {len(records)} 件は `{cache_path}` に保存済みです。枠回復後に再実行すると続きから再開できます。")
        return None

    if len(records) == 0:
        print("評価対象レコードがありません。")
        return None

    try:
        hf_dataset = Dataset.from_list(records)
        result = _evaluate_with_retry(hf_dataset)
    except DailyQuotaExceededError as exc:
        print(f"\n[中断] RAGAS採点中に日次上限に達したため即時停止しました: {exc}")
        print(f"回答・コンテキストは `{cache_path}` に保存済みです。枠回復後に再実行してください。")
        return None

    df = result.to_pandas()
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print("\n=== RAGAS 評価完了（API節約モード: Faithfulness） ===")
    print(result)
    print(f"詳細結果を保存しました: {output_csv}")
    return df


if __name__ == "__main__":
    run_ragas_evaluation(max_items=3)