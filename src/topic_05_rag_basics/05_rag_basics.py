from __future__ import annotations

from pathlib import Path
import os
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from common.config import load_environment
from common.models import get_chat_model


def get_embeddings(provider: str):
    if provider == "openai":
        return OpenAIEmbeddings(model="text-embedding-3-small")
    if provider == "gemini":
        return GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    raise ValueError("Provider must be openai or gemini")


if __name__ == "__main__":
    load_environment()
    provider = os.getenv("DEFAULT_PROVIDER", "openai").lower()

    source_path = Path(__file__).resolve().parents[2] / "data" / "langchain_intro.txt"
    text = source_path.read_text(encoding="utf-8")

    splitter = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=20)
    docs = splitter.create_documents([text])

    embeddings = get_embeddings(provider)
    vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    query = "What is LangGraph used for?"
    context_docs = retriever.invoke(query)
    context = "\n".join(doc.page_content for doc in context_docs)

    prompt = ChatPromptTemplate.from_template(
        """
Use only the context below to answer.

Context:
{context}

Question: {question}
""".strip()
    )

    llm = get_chat_model(provider=provider)
    rag_chain = prompt | llm
    answer = rag_chain.invoke({"context": context, "question": query})

    print("Retrieved chunks:")
    for idx, doc in enumerate(context_docs, start=1):
        print(f"{idx}. {doc.page_content}")

    print("\nFinal answer:")
    print(answer.content)
