import os
import time
from typing import Any

from dotenv import load_dotenv
from llama_index.core import (
    Document,
    PromptTemplate,
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.vector_stores import SimpleVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.google_genai import GoogleGenAI

load_dotenv()

DEFAULT_EMBED_MODEL = "BAAI/bge-m3"
DEFAULT_STORAGE_DIR = "./storage"
DEFAULT_TOP_K = 3
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 64

MODEL_CANDIDATES = [
    "models/gemini-3.8-flash",
    "models/gemini-2.5-flash",
]

STRICT_QA_PROMPT = PromptTemplate(
    "あなたは医学論文の読解アシスタントです。\n"
    "以下の【コンテキスト】に明記されている事実のみに基づいて質問に回答してください。\n"
    "【厳守ルール】\n"
    "1. 【コンテキスト】に書かれていない一般知識・推測・補足説明は一切追加しないでください。\n"
    "2. モデル名・データセット名・評価指標・数値は【コンテキスト】の記述に正確に従ってください。\n"
    "3. 【コンテキスト】に根拠がない項目は、推測せず「提供されたコンテキストには記載がありません」と明記してください。\n\n"
    "【コンテキスト】\n"
    "{context_str}\n\n"
    "【質問】\n"
    "{query_str}\n\n"
    "【回答】\n"
)

STRICT_REFINE_PROMPT = PromptTemplate(
    "あなたは医学論文の読解アシスタントです。\n"
    "既存の回答を、新しい【コンテキスト】に明記されている事実のみを用いて必要に応じて更新または補完してください。\n"
    "【厳守ルール】\n"
    "1. 【コンテキスト】および既存の回答に書かれていない一般知識・推測・補足説明は一切追加しないでください。\n"
    "2. 新しい【コンテキスト】に無関係な情報や根拠のない記述は含めないでください。\n"
    "3. 根拠が不足している点は推測せず、「提供されたコンテキストには記載がありません」と扱ってください。\n\n"
    "【質問】\n"
    "{query_str}\n\n"
    "【既存の回答】\n"
    "{existing_answer}\n\n"
    "【新しいコンテキスト】\n"
    "{context_msg}\n\n"
    "【更新後の回答】\n"
)


def _resolve_api_key() -> str | None:
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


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


def is_retriable_transient_error(exc: BaseException) -> bool:
    msg = str(exc)
    return any(
        token in msg
        for token in [
            "503",
            "UNAVAILABLE",
            "high demand",
            "TimeoutError",
            "timed out",
        ]
    )


def get_embedding_model(model_name: str = DEFAULT_EMBED_MODEL) -> HuggingFaceEmbedding:
    return HuggingFaceEmbedding(model_name=model_name)


def get_llm(
    model_name: str | None = None,
    max_retries: int = 1,
) -> GoogleGenAI:
    api_key = _resolve_api_key()
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY または GEMINI_API_KEY が環境変数に設定されていません。")

    target_model = model_name or MODEL_CANDIDATES[0]
    return GoogleGenAI(
        model=target_model,
        api_key=api_key,
        max_retries=max_retries,
    )


def _load_or_create_index(
    pdf_path: str,
    storage_dir: str = DEFAULT_STORAGE_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> VectorStoreIndex:
    # Settings.embed_model を先に参照するとデフォルト(OpenAI)解決が走るため、先にセットする
    if getattr(Settings, "_embed_model", None) is None:
        Settings.embed_model = get_embedding_model()

    safe_name = os.path.basename(pdf_path).replace("/", "_").replace("\\", "_")
    persist_dir = os.path.join(storage_dir, safe_name)

    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
        return load_index_from_storage(storage_context)

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDFファイルが見つかりません: {pdf_path}")

    try:
        import pymupdf  # type: ignore

        doc = pymupdf.open(pdf_path)
        pages_text = [page.get_text("text") for page in doc]
        doc.close()
        full_text = "\n\n".join(pages_text)
    except Exception as exc:
        raise RuntimeError(f"PDFの読み込みに失敗しました ({pdf_path}): {exc}") from exc

    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    nodes = splitter.get_nodes_from_documents([Document(text=full_text, metadata={"source": pdf_path})])

    os.makedirs(persist_dir, exist_ok=True)
    storage_context = StorageContext.from_defaults(vector_store=SimpleVectorStore())
    index = VectorStoreIndex(nodes, storage_context=storage_context)
    index.storage_context.persist(persist_dir=persist_dir)
    return index


def _query_with_model_fallback(
    index: VectorStoreIndex,
    query_text: str,
    top_k: int = DEFAULT_TOP_K,
    per_model_retries: int = 1,
    base_sleep: float = 2.0,
) -> tuple[str, list[Any]]:
    last_exc: BaseException | None = None

    for model_name in MODEL_CANDIDATES:
        for attempt in range(per_model_retries + 1):
            try:
                llm = get_llm(model_name=model_name, max_retries=0)
                Settings.llm = llm
                query_engine = index.as_query_engine(
                    similarity_top_k=top_k,
                    llm=llm,
                    text_qa_template=STRICT_QA_PROMPT,
                    refine_template=STRICT_REFINE_PROMPT,
                )
                response = query_engine.query(query_text)
                source_nodes = getattr(response, "source_nodes", []) or []
                return str(response), list(source_nodes)
            except Exception as exc:
                last_exc = exc
                if is_daily_quota_exceeded(exc):
                    raise
                if is_retriable_transient_error(exc):
                    if attempt < per_model_retries:
                        sleep_sec = base_sleep * (attempt + 1)
                        print(
                            f"[{model_name}] 一時的エラーのため {sleep_sec:.1f}秒 待機して再試行します "
                            f"({attempt + 1}/{per_model_retries}): {exc}"
                        )
                        time.sleep(sleep_sec)
                        continue
                    print(f"[{model_name}] 代替モデルへフォールバックします: {exc}")
                    break
                raise

    assert last_exc is not None
    raise last_exc


def query_rag_single_paper(
    pdf_path: str,
    query_text: str,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[str, list[Any]]:
    """単一論文PDFを対象に検索・回答生成を行い、(回答文字列, 取得ノード一覧) を返す。"""
    index = _load_or_create_index(pdf_path=pdf_path)
    return _query_with_model_fallback(
        index=index,
        query_text=query_text,
        top_k=top_k,
    )


def query_rag(
    query_text: str,
    pdf_path: str = "PDF/CheXNet.pdf",
    top_k: int = DEFAULT_TOP_K,
) -> tuple[str, list[Any]]:
    """既存呼び出し元（query_rag）との互換用ラッパー。"""
    return query_rag_single_paper(
        pdf_path=pdf_path,
        query_text=query_text,
        top_k=top_k,
    )