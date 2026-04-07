from __future__ import annotations

from pathlib import Path
import os
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from rag_shared import build_answer_llm, build_vectorstore, format_docs_with_sources


if __name__ == "__main__":
    provider = os.getenv("DEFAULT_PROVIDER", "openai").lower()
    llm = build_answer_llm(provider)
    vectorstore = build_vectorstore(provider)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    chat_history = "Customer asked earlier about AtlasCRM admin security features and enterprise setup."
    follow_up_question = "What about SSO?"

    rewrite_chain = (
        ChatPromptTemplate.from_template(
            "Rewrite the follow-up question into a standalone retrieval query.\n"
            "History: {history}\n"
            "Follow-up: {question}"
        )
        | llm
        | StrOutputParser()
    )
    standalone_question = rewrite_chain.invoke(
        {"history": chat_history, "question": follow_up_question}
    )

    docs = retriever.invoke(standalone_question)
    context = format_docs_with_sources(docs)

    answer_chain = ChatPromptTemplate.from_template(
        "Answer the user's question using only the retrieved context.\n\n"
        "Question: {question}\n\n"
        "Context:\n{context}"
    ) | llm | StrOutputParser()

    answer = answer_chain.invoke({"question": follow_up_question, "context": context})

    print("Standalone query:")
    print(standalone_question)
    print("\nAnswer:")
    print(answer)
