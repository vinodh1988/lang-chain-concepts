from __future__ import annotations

from pathlib import Path
import os
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from rag_shared import build_answer_llm, build_vectorstore, format_docs_with_sources


def dedupe_docs(docs: list[Document]) -> list[Document]:
    seen: set[tuple[str, str]] = set()
    unique_docs: list[Document] = []
    for doc in docs:
        key = (doc.metadata.get("title", ""), doc.page_content)
        if key not in seen:
            seen.add(key)
            unique_docs.append(doc)
    return unique_docs


if __name__ == "__main__":
    provider = os.getenv("DEFAULT_PROVIDER", "openai").lower()
    llm = build_answer_llm(provider)
    vectorstore = build_vectorstore(provider)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    user_question = "How should an enterprise customer think about outages, SLAs, and incident updates?"

    multi_query_chain = (
        ChatPromptTemplate.from_template(
            "Generate 3 short retrieval queries for this user question.\n"
            "Return one query per line.\nQuestion: {question}"
        )
        | llm
        | StrOutputParser()
    )
    generated = multi_query_chain.invoke({"question": user_question})
    queries = [line.strip("- ") for line in generated.splitlines() if line.strip()]

    retrieved_docs: list[Document] = []
    for query in queries:
        retrieved_docs.extend(retriever.invoke(query))

    merged_docs = dedupe_docs(retrieved_docs)
    context = format_docs_with_sources(merged_docs)

    answer_chain = (
        ChatPromptTemplate.from_template(
            "Use the retrieved context to answer the question.\n\nQuestion: {question}\n\nContext:\n{context}"
        )
        | llm
        | StrOutputParser()
    )
    answer = answer_chain.invoke({"question": user_question, "context": context})

    print("Generated retrieval queries:")
    for query in queries:
        print("-", query)
    print("\nAnswer:")
    print(answer)
