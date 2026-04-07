from __future__ import annotations

import argparse
import importlib
import shutil
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "knowledge_base.txt"
VECTOR_DIR = PROJECT_ROOT / "vector_store"
COLLECTION_NAME = "local_kb"


def _load_langchain_objects() -> tuple[Any, Any, Any, Any]:
    """Load optional LangChain packages at runtime with a helpful error message."""
    try:
        chroma_cls = importlib.import_module("langchain_chroma").Chroma
        embeddings_cls = importlib.import_module("langchain_community.embeddings").HuggingFaceEmbeddings
        document_cls = importlib.import_module("langchain_core.documents").Document
        splitter_cls = importlib.import_module("langchain_text_splitters").RecursiveCharacterTextSplitter
        return chroma_cls, embeddings_cls, document_cls, splitter_cls
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing dependencies. Run 'pip install -r requirements.txt' inside rag-local-project first."
        ) from exc


def get_embeddings() -> Any:
    # Local embeddings model (downloaded once and reused).
    _, embeddings_cls, _, _ = _load_langchain_objects()
    return embeddings_cls(model_name="sentence-transformers/all-MiniLM-L6-v2")


def load_documents() -> list[Any]:
    _, _, document_cls, _ = _load_langchain_objects()
    raw_text = DATA_FILE.read_text(encoding="utf-8")
    sections = [section.strip() for section in raw_text.split("\n\n") if section.strip()]
    return [
        document_cls(page_content=section, metadata={"source": "knowledge_base.txt", "chunk_id": idx})
        for idx, section in enumerate(sections)
    ]


def build_vector_store(reset: bool = False) -> None:
    chroma_cls, _, _, splitter_cls = _load_langchain_objects()

    if reset and VECTOR_DIR.exists():
        shutil.rmtree(VECTOR_DIR)

    docs = load_documents()
    splitter = splitter_cls(chunk_size=300, chunk_overlap=60)
    chunks = splitter.split_documents(docs)

    chroma_cls.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=str(VECTOR_DIR),
        collection_name=COLLECTION_NAME,
    )

    print(f"Indexed {len(chunks)} chunks into local vector store at: {VECTOR_DIR}")


def get_vector_store() -> Any:
    chroma_cls, _, _, _ = _load_langchain_objects()
    return chroma_cls(
        persist_directory=str(VECTOR_DIR),
        embedding_function=get_embeddings(),
        collection_name=COLLECTION_NAME,
    )


def ask(question: str, k: int) -> None:
    store = get_vector_store()
    results = store.similarity_search_with_relevance_scores(question, k=k)

    if not results:
        print("No relevant context found.")
        return

    print("\nQuery:")
    print(question)
    print("\nTop retrieved chunks:\n")

    for idx, (doc, score) in enumerate(results, start=1):
        print(f"[{idx}] score={score:.4f}")
        print(doc.page_content)
        print("-" * 60)

    # Simple answer synthesis for a lightweight RAG demo.
    combined_context = "\n".join(doc.page_content for doc, _ in results)
    print("\nSimple RAG Answer (context-only):\n")
    print(combined_context[:700])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple local RAG with persistent Chroma vector store")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild vector store from scratch")
    parser.add_argument("--query", type=str, default="How can I reset my password?", help="Question to search against the local KB")
    parser.add_argument("--k", type=int, default=3, help="How many chunks to retrieve")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.rebuild or not VECTOR_DIR.exists():
        build_vector_store(reset=args.rebuild)
    else:
        print(f"Using existing local vector store at: {VECTOR_DIR}")

    ask(args.query, args.k)


if __name__ == "__main__":
    main()
