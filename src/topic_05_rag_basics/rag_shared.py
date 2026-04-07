from __future__ import annotations

from pathlib import Path
import json
import os
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings

from common.config import load_environment
from common.models import get_chat_model


def get_embeddings(provider: str):
    if provider == "openai":
        return OpenAIEmbeddings(model="text-embedding-3-small")
    if provider == "gemini":
        return GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    raise ValueError("Provider must be openai or gemini")


def load_kb_documents() -> list[Document]:
    kb_path = Path(__file__).resolve().parents[2] / "data" / "rag_customer_support_kb.json"
    items = json.loads(kb_path.read_text(encoding="utf-8"))
    return [Document(page_content=item["page_content"], metadata=item["metadata"]) for item in items]


def build_vectorstore(provider: str | None = None) -> Chroma:
    load_environment()
    selected = (provider or os.getenv("DEFAULT_PROVIDER", "openai")).lower()
    embeddings = get_embeddings(selected)
    docs = load_kb_documents()
    return Chroma.from_documents(documents=docs, embedding=embeddings)


def build_answer_llm(provider: str | None = None):
    return get_chat_model(provider=provider, temperature=0)


def format_docs_with_sources(docs: list[Document]) -> str:
    formatted = []
    for index, doc in enumerate(docs, start=1):
        title = doc.metadata.get("title", f"Doc {index}")
        product = doc.metadata.get("product", "unknown")
        doc_type = doc.metadata.get("doc_type", "unknown")
        formatted.append(
            f"[{index}] {title} | product={product} | type={doc_type}\n{doc.page_content}"
        )
    return "\n\n".join(formatted)
