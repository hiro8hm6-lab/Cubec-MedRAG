import glob
import os
import streamlit as st
from dotenv import load_dotenv
from rag_backend import query_fulltext_single_paper, query_rag_single_paper

load_dotenv()

st.set_page_config(page_title="Cubec-MedRAG", layout="wide")
st.title("Cubec-MedRAG：医療論文クロス分析・根拠追跡システム")

st.sidebar.header("検索・分析設定")
mode = st.sidebar.radio(
    "実行モードを選択",
    options=[
        "RAGモード（ベクトル検索＋根拠抽出）",
        "全文モード（全ページ直接投入）",
    ],
    index=0,
)

top_k = st.sidebar.slider(
    "取得する根拠チャンク数（RAGモード時）",
    min_value=1,
    max_value=8,
    value=4,
    disabled=not mode.startswith("RAG"),
)

pdf_files = sorted(glob.glob("./PDF/*.pdf"))
if not pdf_files:
    st.warning("./PDF フォルダにPDFファイルが見つかりません。")
    st.stop()

default_pdfs = pdf_files[:2] if len(pdf_files) >= 2 else pdf_files
selected_pdfs = st.sidebar.multiselect(
    "分析・比較する論文を選択（複数選択可）",
    options=pdf_files,
    default=default_pdfs,
    format_func=lambda p: os.path.basename(p),
)

question = st.text_area(
    "質問を入力してください（例：研究対象・手法・評価指標と結果の違いを比較してください）",
    height=100,
)

if st.button("分析を実行", type="primary"):
    if not question.strip():
        st.warning("質問を入力してください。")
    elif not selected_pdfs:
        st.warning("分析する論文を1つ以上選択してください。")
    else:
        cols = st.columns(len(selected_pdfs))
        for col, pdf_path in zip(cols, selected_pdfs):
            paper_name = os.path.basename(pdf_path)
            with col:
                st.subheader(f"📄 {paper_name}")
                with st.spinner("検索・分析中..."):
                    if mode.startswith("RAG"):
                        result = query_rag_single_paper(pdf_path, question, top_k=top_k)
                    else:
                        result = query_fulltext_single_paper(pdf_path, question)

                st.markdown("### 回答")
                st.write(result["answer"])

                st.markdown("### 出典・根拠ノード")
                for idx, src in enumerate(result["sources"], start=1):
                    score_str = f" / score: {src['score']}" if src["score"] is not None else ""
                    with st.expander(f"根拠 {idx}: {src['file_name']} (Page {src['page']}{score_str})"):
                        st.caption(src["text"])