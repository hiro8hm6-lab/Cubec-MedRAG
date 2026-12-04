# Cubec-MedRAG

医学部での臨床・研究の知見を活かし、膨大な医療論文やPDFから正確に知見を抽出・クロス分析するために開発した、マルチモーダル医療研究論文RAG（Retrieval-Augmented Generation）システムです。

## 🚀 主な機能・特徴
- **マルチモーダル論文解析**: 医学論文PDF（放射線科・画像診断や臨床研究等）を読み込み、高度なセマンティック検索と情報抽出を実行。
- **ローカル＆クラウドのハイブリッド構成**: 安定した処理とプライバシー配慮を両立させるためのローカル埋め込み（`BAAI/bge-m3`）・検索バックエンド（`./storage` 永続化）と Gemini API の統合。
- **Docker対応**: 環境構築の属人性を排し、コンテナ技術によってどこでもワンコマンドで再現・デプロイ可能な設計。
- **評価・精度検証モジュール（RAGAS）**: `eval_dataset.json` と `rag_evaluator.py` により、単一論文 RAG（`top_k=3`）の回答・コンテキストを収集して `Faithfulness`（根拠への忠実度）を検証する仕組みを実装。無料枠（RPD=20）や `503` 高負荷に備え、中間キャッシュ（`eval_cache.json`）によるスキップ再開、代替モデルへのフォールバック、日次上限検知時の即停止に対応。

## 🛠️ 技術スタック
- **言語**: Python 3.13
- **AI / RAG**: LlamaIndex, HuggingFace Embeddings (`BAAI/bge-m3`), Gemini API, RAGAS
- **UI / インフラ**: Streamlit, Docker / Docker Compose
- **PDF処理**: PyMuPDF (`fitz`)

## 📂 ディレクトリ構成
- `app.py`: StreamlitによるメインUIおよびアプリケーション制御
- `rag_backend.py` / `rag_pdf_reader.py`: PDFの読み込み・前処理およびRAGバックエンド処理
- `rag_evaluator.py` / `eval_dataset.json`: RAGASによる評価パイプラインおよび評価用データセット（実行時に中間キャッシュ `eval_cache.json` と結果CSV `ragas_eval_results.csv` を生成）
- `analyze_papers.py` / `multi_paper_analyzer.py`: 複数論文のクロス分析・評価ロジック
- `Dockerfile` / `.dockerignore`: コンテナ化のための設定ファイル

## 📊 評価状況（RAGAS）
- 単一論文 RAG（`top_k=3`、`CheXNet.pdf` 対象 3 件）における `Faithfulness` 平均スコアは **`0.5000`**（有効スコア 2 件がいずれも `0.5`、1 件は評価時に `TimeoutError` で未算出、`ragas_eval_results.csv` に出力済み）。
- 取得チャンク（`top_k=3`）への該当箇所の取り込み改善やタイムアウト対策、評価データセットの拡充は今後の改善課題としています。
