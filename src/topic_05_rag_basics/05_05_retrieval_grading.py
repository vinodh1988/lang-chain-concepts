from __future__ import annotations

from pathlib import Path
import os
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from rag_shared import build_answer_llm, build_vectorstore, format_docs_with_sources


def keep_relevant_docs(llm, question: str, docs: list[Document]) -> list[Document]:
    grader = (
        ChatPromptTemplate.from_template(
            "You are grading retrieval relevance.\n"
            "Question: {question}\n"
            "Document: {document}\n\n"
            "Return only yes or no."
        )
        | llm
        | StrOutputParser()
    )

    kept: list[Document] = []
    for doc in docs:
        verdict = grader.invoke({"question": question, "document": doc.page_content}).strip().lower()
        if verdict.startswith("y"):
            kept.append(doc)
    return kept


if __name__ == "__main__":
    provider = os.getenv("DEFAULT_PROVIDER", "openai").lower()
    llm = build_answer_llm(provider)
    vectorstore = build_vectorstore(provider)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    question = "How do AtlasCRM customers handle API throttling and 429 errors?"
    docs = retriever.invoke(question)
    filtered_docs = keep_relevant_docs(llm, question, docs)
    context = format_docs_with_sources(filtered_docs)

    answer_chain = (
        ChatPromptTemplate.from_template(
            "Use only the graded relevant context to answer.\n\nQuestion: {question}\n\nContext:\n{context}"
        )
        | llm
        | StrOutputParser()
    )
    answer = answer_chain.invoke({"question": question, "context": context})

    print(f"Retrieved docs before grading: {len(docs)}")
    print(f"Retrieved docs after grading: {len(filtered_docs)}")
    print("\nAnswer:")
    print(answer)
