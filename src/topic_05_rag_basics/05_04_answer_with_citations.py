from __future__ import annotations

from pathlib import Path
import os
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from rag_shared import build_answer_llm, build_vectorstore, format_docs_with_sources


if __name__ == "__main__":
    provider = os.getenv("DEFAULT_PROVIDER", "openai").lower()
    llm = build_answer_llm(provider)
    vectorstore = build_vectorstore(provider)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    question = "What are the refund rules for AtlasCRM and are renewals refundable?"
    docs = retriever.invoke(question)
    context = format_docs_with_sources(docs)

    answer_chain = (
        ChatPromptTemplate.from_template(
            "Answer the question using only the context. Cite sources inline like [1] or [2].\n\n"
            "Question: {question}\n\nContext:\n{context}"
        )
        | llm
        | StrOutputParser()
    )
    answer = answer_chain.invoke({"question": question, "context": context})

    print("Retrieved context:")
    print(context)
    print("\nAnswer with citations:")
    print(answer)
