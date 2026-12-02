FROM python:3.13-slim

WORKDIR /app

# ライブラリのビルドやPDF処理に必要な最小限のシステムパッケージを導入
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 先に requirements.txt だけコピーしてキャッシュを効かせる
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# アプリケーションコードをコピー
COPY . .

# Streamlit のデフォルトポートを公開
EXPOSE 8501

# コンテナ起動時に Streamlit を立ち上げる
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]