import asyncio
import json
import os
import time
from typing import Any

import pandas as pd
from datasets import Dataset
from llama_index.core import Settings
from openai import OpenAI
from ragas import evaluate
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics import faithfulness
from ragas.run_config import RunConfig

from rag_backend import DEFAULT_EMBED_MODEL, get_embedding_model, query_rag_single_paper

DEFAULT_DATASET_PATH = "eval_dataset.json"
DEFAULT_CACHE_PATH = "eval_cache.json"
DEFAULT_OUTPUT_CSV = "ragas_eval_results.csv"
DEFAULT_MAX_ITEMS = 3
DEFAULT_TOP_K = 3
DEFAULT_EVAL_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EVAL_MAX_TOKENS = 4096
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

PDF_KEY_CANDIDATES = ("pdf_file", "pdf_path", "pdf", "file_path", "source", "doc_path")
QUESTION_KEY_CANDIDATES = ("question", "query", "user_input", "prompt")
GROUND_TRUTH_KEY_CANDIDATES = ("ground_truth", "reference", "answer_gt", "expected_answer")


def extract_pdf_path(item: dict[str, Any]) -> str:
    for key in PDF_KEY_CANDIDATES:
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    raise KeyError(
        f"PDFパスを示すキーが見つかりません（確認したキー: {PDF_KEY_CANDIDATES} / 実際のキー: {list(item.keys())}）"
    )


def extract_question(item: dict[str, Any]) -> str:
    for key in QUESTION_KEY_CANDIDATES:
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    raise KeyError(
        f"質問を示すキーが見つかりません（確認したキー: {QUESTION_KEY_CANDIDATES} / 実際のキー: {list(item.keys())}）"
    )


def extract_ground_truth(item: dict[str, Any]) -> str:
    for key in GROUND_TRUTH_KEY_CANDIDATES:
        val = item.get(key)
        if isinstance(val, str):
            return val
    return ""


def _resolve_gemini_api_key() -> str:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY または GEMINI_API_KEY が環境変数に設定されていません。")
    return api_key


def build_evaluator_llm(
    model_name: str = DEFAULT_EVAL_MODEL,
    max_tokens: int = DEFAULT_EVAL_MAX_TOKENS,
) -> Any:
    api_key = _resolve_gemini_api_key()
    client = OpenAI(api_key=api_key, base_url=GEMINI_OPENAI_BASE_URL)
    try:
        return llm_factory(model_name, client=client, max_tokens=max_tokens)
    except TypeError:
        return llm_factory(model_name, client=client)


def build_evaluator_embeddings() -> Any:
    if getattr(Settings, "_embed_model", None) is None:
        Settings.embed_model = get_embedding_model()
    embed_model = Settings.embed_model
    model_name = getattr(embed_model, "model_name", DEFAULT_EMBED_MODEL)
    return HuggingFaceEmbeddings(model=model_name)


def load_eval_dataset(dataset_path: str = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"評価データセットが見つかりません: {dataset_path}")
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("eval_dataset.json はリスト形式である必要があります。")
    return data


def load_cache(cache_path: str = DEFAULT_CACHE_PATH) -> dict[str, dict[str, Any]]:
    if not os.path.exists(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        return loaded if isinstance(loaded, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_cache(cache: dict[str, dict[str, Any]], cache_path: str = DEFAULT_CACHE_PATH) -> None:
    tmp_path = f"{cache_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, cache_path)


def is_daily_quota_exceeded(exc: BaseException) -> bool:
    msg = str(exc)
    quota_markers = [
        "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
        "generate_content_free_tier_requests",
        "PerDay",
        "limit: 20",
    ]
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return any(marker in msg for marker in quota_markers)
    return False


def is_transient_error(exc: BaseException) -> bool:
    msg = str(exc)
    return any(
        token in msg
        for token in [
            "503",
            "UNAVAILABLE",
            "high demand",
            "TimeoutError",
            "timed out",
            "429",
            "RESOURCE_EXHAUSTED",
        ]
    )


def generate_single_record(
    item: dict[str, Any],
    top_k: int = DEFAULT_TOP_K,
    max_retries: int = 1,
    base_sleep: float = 2.0,
) -> dict[str, Any]:
    pdf_path = extract_pdf_path(item)
    question = extract_question(item)
    ground_truth = extract_ground_truth(item)

    last_exc: BaseException | None = None
    for attempt in range(max_retries + 1):
        try:
            answer, retrieved_nodes = query_rag_single_paper(
                pdf_path=pdf_path,
                query_text=question,
                top_k=top_k,
            )
            contexts = [
                node.node.get_content() if hasattr(node, "node") else str(node)
                for node in retrieved_nodes
            ]
            return {
                "pdf_path": pdf_path,
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": ground_truth,
            }
        except Exception as exc:
            last_exc = exc
            if is_daily_quota_exceeded(exc):
                raise
            if attempt < max_retries and is_transient_error(exc):
                sleep_sec = base_sleep * (attempt + 1)
                print(
                    f"[一時エラー] {sleep_sec:.1f}秒 待機して再試行します "
                    f"({attempt + 1}/{max_retries}): {exc}"
                )
                time.sleep(sleep_sec)
                continue
            raise

    assert last_exc is not None
    raise last_exc


def load_existing_scores(output_csv: str) -> tuple[pd.DataFrame | None, set[str]]:
    if not os.path.exists(output_csv):
        return None, set()
    try:
        df = pd.read_csv(output_csv)
    except Exception:
        return None, set()

    if "user_input" not in df.columns or "faithfulness" not in df.columns:
        return df, set()

    valid_rows = df.dropna(subset=["faithfulness"])
    scored_questions = set(valid_rows["user_input"].astype(str).tolist())
    return df, scored_questions


def merge_results(
    prev_df: pd.DataFrame | None,
    new_df: pd.DataFrame,
    ordered_questions: list[str],
) -> pd.DataFrame:
    if prev_df is None or prev_df.empty:
        merged = new_df.copy()
    else:
        if "user_input" in new_df.columns and "user_input" in prev_df.columns:
            updated_inputs = set(new_df["user_input"].astype(str).tolist())
            kept_prev = prev_df[~prev_df["user_input"].astype(str).isin(updated_inputs)]
            merged = pd.concat([kept_prev, new_df], ignore_index=True)
        else:
            merged = pd.concat([prev_df, new_df], ignore_index=True)

    if "user_input" in merged.columns:
        order_map = {q: idx for idx, q in enumerate(ordered_questions)}
        merged["_order"] = merged["user_input"].astype(str).map(
            lambda q: order_map.get(q, len(order_map))
        )
        merged = merged.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)

    return merged


def run_evaluation(
    dataset_path: str = DEFAULT_DATASET_PATH,
    cache_path: str = DEFAULT_CACHE_PATH,
    output_csv: str = DEFAULT_OUTPUT_CSV,
    max_items: int = DEFAULT_MAX_ITEMS,
    top_k: int = DEFAULT_TOP_K,
) -> None:
    dataset_items = load_eval_dataset(dataset_path)[:max_items]
    cache = load_cache(cache_path)
    records: list[dict[str, Any]] = []

    total = len(dataset_items)
    for idx, item in enumerate(dataset_items, start=1):
        pdf_path = extract_pdf_path(item)
        question = extract_question(item)
        ground_truth = extract_ground_truth(item)
        cache_key = f"{pdf_path}::{question}"

        if cache_key in cache and cache[cache_key].get("answer"):
            print(f"[{idx}/{total}] キャッシュ再利用（API消費なし）: {question[:40]}...")
            rec = dict(cache[cache_key])
            rec.setdefault("ground_truth", ground_truth)
            records.append(rec)
            continue

        print(f"[{idx}/{total}] RAG回答生成中: {pdf_path} | {question[:40]}...")
        try:
            rec = generate_single_record(item=item, top_k=top_k)
            cache[cache_key] = rec
            save_cache(cache, cache_path)
            records.append(rec)
        except Exception as exc:
            if is_daily_quota_exceeded(exc):
                print(
                    f"\n[中断] 1日あたりのAPI上限（RPD）に達したため即時停止します: {exc}"
                )
                print(
                    f"これまでに生成した {len(records)} 件は `{cache_path}` に保存済みです。"
                    "枠回復後に再実行すると続きから再開できます。"
                )
                return
            raise

    prev_df, scored_questions = load_existing_scores(output_csv)
    pending_records = [
        r for r in records if str(r["question"]) not in scored_questions
    ]
    ordered_questions = [str(r["question"]) for r in records]

    if not pending_records:
        print("\n全件すでに採点済みのため、RAGAS再評価をスキップしました（API消費なし）。")
        final_df = prev_df if prev_df is not None else pd.DataFrame()
    else:
        print(
            f"\n未採点 {len(pending_records)} 件に対して RAGAS Faithfulness 評価を実行します..."
        )
        evaluator_llm = build_evaluator_llm()
        evaluator_embeddings = build_evaluator_embeddings()

        eval_payload = {
            "user_input": [r["question"] for r in pending_records],
            "response": [r["answer"] for r in pending_records],
            "retrieved_contexts": [r["contexts"] for r in pending_records],
            "reference": [r["ground_truth"] for r in pending_records],
        }
        hf_dataset = Dataset.from_dict(eval_payload)

        metric = faithfulness
        if hasattr(metric, "llm"):
            metric.llm = evaluator_llm
        run_config = RunConfig(timeout=300, max_workers=1)

        try:
            ragas_result = evaluate(
                dataset=hf_dataset,
                metrics=[metric],
                llm=evaluator_llm,
                embeddings=evaluator_embeddings,
                run_config=run_config,
            )
        except Exception as exc:
            if is_daily_quota_exceeded(exc):
                print(
                    f"\n[中断] RAGAS評価中に1日あたりのAPI上限（RPD）に達したため即時停止します: {exc}"
                )
                print(
                    f"回答キャッシュ `{cache_path}` は保持されています。"
                    "枠回復後に再実行すると続きから再開できます。"
                )
                return
            raise

        scored_df = ragas_result.to_pandas()
        final_df = merge_results(prev_df, scored_df, ordered_questions)
        final_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    mean_score = (
        float(final_df["faithfulness"].dropna().mean())
        if not final_df.empty
        and "faithfulness" in final_df.columns
        and not final_df["faithfulness"].dropna().empty
        else float("nan")
    )
    print("\n=== RAGAS 評価完了（API節約モード: Faithfulness） ===")
    print({"faithfulness": round(mean_score, 4) if mean_score == mean_score else None})
    if os.path.exists(output_csv):
        print(f"詳細結果を保存しました: {output_csv}")


def main() -> None:
    try:
        run_evaluation()
    except KeyboardInterrupt:
        print("\nユーザー操作により中断しました。")


if __name__ == "__main__":
    if os.name == "nt" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    main()