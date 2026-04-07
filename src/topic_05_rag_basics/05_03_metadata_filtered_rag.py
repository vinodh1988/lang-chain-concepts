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

    user_question = "Can admins enable SSO on AtlasCRM and what do they need to configure?"
    metadata_filter = {"product": "AtlasCRM", "audience": "admin"}

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3, "filter": metadata_filter}
    )
    docs = retriever.invoke(user_question)
    context = format_docs_with_sources(docs)

    answer_chain = (
        ChatPromptTemplate.from_template(
            "Answer for an admin user using only the filtered context.\n\n"
            "Question: {question}\n"
            "Metadata filter: {metadata_filter}\n\n"
            "Context:\n{context}"
        )
        | llm
        | StrOutputParser()
    )
    answer = answer_chain.invoke(
        {
            "question": user_question,
            "metadata_filter": metadata_filter,
            "context": context,
        }
    )

    print("Applied metadata filter:")
    print(metadata_filter)
    print("\nAnswer:")
    print(answer)
