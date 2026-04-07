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

    chat_history = """
User: I am the admin for an AtlasCRM workspace in the EU.
Assistant: I can help with security, billing, and residency policies.
User: We also might move regions later.
""".strip()
    follow_up = "What would that involve and where is the data now?"

    rewrite_chain = (
        ChatPromptTemplate.from_template(
            "Rewrite the latest user question into a standalone retrieval query.\n\n"
            "Chat history:\n{history}\n\nLatest question: {question}"
        )
        | llm
        | StrOutputParser()
    )
    standalone_question = rewrite_chain.invoke(
        {"history": chat_history, "question": follow_up}
    )

    docs = retriever.invoke(standalone_question)
    context = format_docs_with_sources(docs)

    answer_chain = (
        ChatPromptTemplate.from_template(
            "You are answering a follow-up question in a multi-turn support conversation.\n"
            "Use only the retrieved context.\n\n"
            "Original follow-up: {follow_up}\n"
            "Standalone retrieval question: {standalone_question}\n\n"
            "Context:\n{context}"
        )
        | llm
        | StrOutputParser()
    )
    answer = answer_chain.invoke(
        {
            "follow_up": follow_up,
            "standalone_question": standalone_question,
            "context": context,
        }
    )

    print("Standalone retrieval question:")
    print(standalone_question)
    print("\nAnswer:")
    print(answer)
