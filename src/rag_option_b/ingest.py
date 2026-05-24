from __future__ import annotations

from pathlib import Path
from typing import Iterable

from pypdf import PdfReader

from .models import Document


ALLOWED_SUFFIXES = {".md", ".txt", ".pdf"}


def _read_text(file_path: Path) -> str:
    if file_path.suffix.lower() in {".md", ".txt"}:
        return file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".pdf":
        return "\n\n".join((page.extract_text() or "") for page in PdfReader(str(file_path)).pages)
    raise ValueError(f"Unsupported file type: {file_path.suffix}")


def load_documents(data_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for file_path in sorted(data_dir.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in ALLOWED_SUFFIXES:
            continue
        text = _read_text(file_path).strip()
        if not text:
            continue
        docs.append(
            Document(
                doc_id=file_path.stem,
                title=file_path.stem.replace("_", " ").title(),
                text=text,
            )
        )
    return docs


def iter_document_stats(docs: Iterable[Document]) -> list[dict]:
    return [
        {
            "doc_id": doc.doc_id,
            "title": doc.title,
            "char_count": len(doc.text),
            "word_count": len(doc.text.split()),
        }
        for doc in docs
    ]
