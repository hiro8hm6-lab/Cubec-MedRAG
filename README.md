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
単一論文 RAG（`CheXNet.pdf` 対象・3問、`top_k=3`）に対して RAGAS の `Faithfulness`（回答の根拠忠実性）を用いた定量評価と改善を実施しました。

| バージョン | 構成・変更内容 | Faithfulness | 備考 |
|---|---|---|---|
| **Baseline** | デフォルト QA プロンプト | **0.4333** | 取得コンテキスト外の一般知識や補足説明が混入し減点 |
| **v2（現行）** | `STRICT_QA_PROMPT` / `STRICT_REFINE_PROMPT` 導入 | **1.0000** | コンテキスト外の推測・補足を禁止し、全3問で満点を達成 |

### 評価パイプラインの技術的工夫
* **API コスト・レート制限対策**：無料枠（RPD）の上限検知による即時中断、回答キャッシュ（`eval_cache.json`）の再利用、および未採点レコードのみを評価して既存 CSV とマージする差分採点機能（`rag_evaluator.py`）を実装。
* **耐障害性・フォールバック設計**：モデルの高負荷（`503 UNAVAILABLE`）や一時的エラーに対する待機・リトライ処理、および代替モデルへの自動フォールバック（`rag_backend.py`）を組み込み、安定した評価実行を実現。