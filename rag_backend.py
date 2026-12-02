import os
import time
from typing import Any
from llama_index.core import (
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from rag_pdf_reader import load_pdf_documents

STORAGE_ROOT = "./storage"
MODEL_CANDIDATES = [
    "models/gemini-3.8-flash",
    "models/gemini-2.5-flash",
    "models/gemini-2.5-flash-lite",
]
_EMBED_MODEL_CACHE: HuggingFaceEmbedding | None = None


class DailyQuotaExceededError(RuntimeError):
    """1日あたり（RPD）のクォータ上限に達したことを表す例外"""


def _get_api_key() -> str | None:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def is_daily_quota_error(exc: Exception) -> bool:
    """RPD（日次上限）超過かどうかを判定する"""
    msg = str(exc).upper()
    has_long_retry = False
    if "RETRYDELAY" in msg:
        tail = msg.split("RETRYDELAY", 1)[-1][:12]
        digits = "".join(ch for ch in tail if ch.isdigit())
        if digits and int(digits) > 300:
            has_long_retry = True

    return (
        "GENERATEREQUESTSPERDAY" in msg
        or "PER DAY" in msg
        or "LIMIT: 20" in msg
        or ("429" in msg and ("1H" in msg or "2H" in msg or has_long_retry))
    )


def _is_retryable_error(exc: Exception) -> bool:
    """503や一時的なRPM/混雑など、再試行で回復し得るエラーか判定する"""
    if is_daily_quota_error(exc):
        return False
    msg = str(exc).upper()
    return (
        "503" in msg
        or "UNAVAILABLE" in msg
        or "429" in msg
        or "RESOURCE_EXHAUSTED" in msg
        or "OVERLOADED" in msg
        or "HIGH DEMAND" in msg
    )


def call_llm_with_retry(
    prompt: str,
    max_retries_per_model: int = 5,
    base_delay: float = 3.0,
    max_sleep: float = 25.0,
) -> str:
    """一時的エラー時は待機リトライし、日次上限（RPD）時は即座に中断する"""
    api_key = _get_api_key()
    last_error: Exception | None = None

    for model_name in MODEL_CANDIDATES:
        llm = GoogleGenAI(model=model_name, api_key=api_key)
        for attempt in range(1, max_retries_per_model + 1):
            try:
                res = llm.complete(prompt)
                return str(res)
            except Exception as exc:
                if is_daily_quota_error(exc):
                    raise DailyQuotaExceededError(
                        f"[{model_name}] 1日あたりのAPI上限（RPD）に達したため即時停止します: {exc}"
                    ) from exc
                last_error = exc
                if not _is_retryable_error(exc):
                    raise
                if attempt < max_retries_per_model:
                    sleep_sec = min(base_delay * (2 ** (attempt - 1)), max_sleep)
                    print(
                        f"[{model_name}] 一時的エラーのため {sleep_sec:.1f}秒 待機して再試行します "
                        f"({attempt}/{max_retries_per_model}): {exc}"
                    )
                    time.sleep(sleep_sec)
                else:
                    print(f"[{model_name}] 再試行上限に達しました。次の候補モデルへ切り替えます。")

    raise RuntimeError(f"候補モデルで応答に失敗しました: {last_error}")


def init_settings(model_name: str = "models/gemini-3.8-flash") -> None:
    """LLM（Gemini）と多言語埋め込みモデル（BAAI/bge-m3）を初期化する"""
    global _EMBED_MODEL_CACHE
    api_key = _get_api_key()

    Settings.llm = GoogleGenAI(
        model=model_name,
        api_key=api_key,
    )
    if _EMBED_MODEL_CACHE is None:
        _EMBED_MODEL_CACHE = HuggingFaceEmbedding(model_name="BAAI/bge-m3")
    Settings.embed_model = _EMBED_MODEL_CACHE

    Settings.node_parser = SentenceSplitter(
        chunk_size=512,
        chunk_overlap=64,
    )


def get_or_create_paper_index(pdf_path: str) -> VectorStoreIndex:
    """論文ごとのインデックスを作成・保存し、既存ならディスクから読み込む（完全ローカル処理）"""
    init_settings()
    paper_id = os.path.splitext(os.path.basename(pdf_path))[0]
    persist_dir = os.path.join(STORAGE_ROOT, paper_id)

    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
        return load_index_from_storage(storage_context)

    docs = load_pdf_documents(pdf_path)
    index = VectorStoreIndex.from_documents(docs)
    os.makedirs(persist_dir, exist_ok=True)
    index.storage_context.persist(persist_dir=persist_dir)
    return index


def _build_rag_prompt(question: str, context_blocks: list[str]) -> str:
    joined_context = "\n\n".join(context_blocks)
    return (
        "以下の医学論文から抽出された根拠コンテキストのみをもとに、質問に日本語で正確かつ簡潔に回答してください。"
        "コンテキストに書かれていない事実は推測で補わず、「記載が確認できません」と明記してください。\n\n"
        f"--- 根拠コンテキスト ---\n{joined_context}\n\n"
        f"--- 質問 ---\n{question}"
    )


def query_rag_single_paper(pdf_path: str, question: str, top_k: int = 3) -> dict[str, Any]:
    """RAGモード：単一論文を検索し、回答と出典（ファイル名・ページ・抜粋）を返す"""
    index = get_or_create_paper_index(pdf_path)
    retriever = index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(question)

    sources = []
    context_blocks = []
    for idx, node in enumerate(nodes, start=1):
        file_name = node.metadata.get("file_name", "unknown")
        page = node.metadata.get("page", "?")
        content = node.node.get_content()
        context_blocks.append(f"[抜粋{idx} | {file_name} p.{page}]\n{content}")
        sources.append({
            "file_name": file_name,
            "page": page,
            "score": round(node.score, 3) if node.score is not None else None,
            "text": content[:300] + "...",
        })

    prompt = _build_rag_prompt(question, context_blocks)
    answer = call_llm_with_retry(prompt)

    return {
        "answer": answer,
        "sources": sources,
    }


def query_fulltext_single_paper(pdf_path: str, question: str) -> dict[str, Any]:
    """全文モード：論文の全ページテキストを直接コンテキストとして渡して回答する"""
    init_settings()
    docs = load_pdf_documents(pdf_path)
    full_text = "\n\n".join(
        [f"[Page {d.metadata['page']}]\n{d.text}" for d in docs]
    )
    prompt = (
        "以下の医学論文の全文データのみを根拠に、質問に日本語で回答してください。"
        "回答には必ず該当するページ番号（例: Page 3）を明記してください。\n\n"
        f"--- 論文全文 ---\n{full_text}\n\n"
        f"--- 質問 ---\n{question}"
    )
    answer = call_llm_with_retry(prompt)
    return {
        "answer": answer,
        "sources": [{
            "file_name": os.path.basename(pdf_path),
            "page": "全文投入",
            "score": None,
            "text": "論文全体（全ページ）をコンテキストとして使用",
        }],
    }