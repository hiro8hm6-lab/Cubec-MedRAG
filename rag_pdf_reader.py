import os
import fitz  # PyMuPDF
from llama_index.core import Document


def load_pdf_documents(pdf_path: str) -> list[Document]:
    """PDFファイルをページ単位で読み込み、ファイル名とページ番号をメタデータに付与する"""
    docs: list[Document] = []
    file_name = os.path.basename(pdf_path)

    with fitz.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if not text:
                continue
            docs.append(
                Document(
                    text=text,
                    metadata={
                        "file_name": file_name,
                        "page": page_idx,
                    },
                )
            )

    return docs