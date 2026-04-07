from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_FILE = PROJECT_ROOT / "data" / "knowledge_base.txt"
INDEX_DIR = PROJECT_ROOT / "vector_store"
INDEX_NAME = "faiss_index"


def _load_deps() -> dict[str, Any]:
    try:
        return {
            "st": importlib.import_module("streamlit"),
            "load_dotenv": importlib.import_module("dotenv").load_dotenv,
            "HuggingFaceEmbeddings": importlib.import_module("langchain_community.embeddings").HuggingFaceEmbeddings,
            "FAISS": importlib.import_module("langchain_community.vectorstores").FAISS,
            "AIMessage": importlib.import_module("langchain_core.messages").AIMessage,
            "HumanMessage": importlib.import_module("langchain_core.messages").HumanMessage,
            "SystemMessage": importlib.import_module("langchain_core.messages").SystemMessage,
            "ChatOpenAI": importlib.import_module("langchain_openai").ChatOpenAI,
            "RecursiveCharacterTextSplitter": importlib.import_module(
                "langchain_text_splitters"
            ).RecursiveCharacterTextSplitter,
        }
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing dependencies. Run 'pip install -r requirements.txt' in rag-faiss-chat-memory first."
        ) from exc


def get_embeddings() -> Any:
    embeddings_cls = _load_deps()["HuggingFaceEmbeddings"]
    return embeddings_cls(model_name="sentence-transformers/all-MiniLM-L6-v2")


def build_vector_store() -> Any:
    splitter_cls = _load_deps()["RecursiveCharacterTextSplitter"]
    faiss_cls = _load_deps()["FAISS"]

    text = DATA_FILE.read_text(encoding="utf-8")
    splitter = splitter_cls(chunk_size=350, chunk_overlap=60)
    docs = splitter.create_documents([text], metadatas=[{"source": "knowledge_base.txt"}])

    vector_store = faiss_cls.from_documents(docs, embedding=get_embeddings())
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(INDEX_DIR), index_name=INDEX_NAME)
    return vector_store


def load_or_create_vector_store() -> Any:
    faiss_cls = _load_deps()["FAISS"]

    index_file = INDEX_DIR / f"{INDEX_NAME}.faiss"
    store_file = INDEX_DIR / f"{INDEX_NAME}.pkl"

    if index_file.exists() and store_file.exists():
        return faiss_cls.load_local(
            folder_path=str(INDEX_DIR),
            embeddings=get_embeddings(),
            index_name=INDEX_NAME,
            allow_dangerous_deserialization=True,
        )
    return build_vector_store()


def format_history(history: list[Any], human_message_cls: Any) -> str:
    lines: list[str] = []
    for msg in history:
        role = "User" if isinstance(msg, human_message_cls) else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines[-10:])


def build_answer(question: str, vector_store: Any, history: list[Any], llm: Any) -> tuple[str, list[Any]]:
    deps = _load_deps()
    human_message_cls = deps["HumanMessage"]
    ai_message_cls = deps["AIMessage"]
    system_message_cls = deps["SystemMessage"]

    retrieved_docs = vector_store.similarity_search(question, k=4)
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    history_text = format_history(history, human_message_cls)

    system_prompt = (
        "You are a helpful customer support assistant. "
        "Answer only using the provided context when possible. "
        "If context is insufficient, say what is missing."
        "if the question is unrelated to the context, say you don't know.  the question is not within the context except for general greeting messages"
    )

    user_prompt = (
        f"Conversation history:\n{history_text or 'No prior messages.'}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Provide a concise answer and include a short confidence note."
    )

    response = llm.invoke([
        system_message_cls(content=system_prompt),
        human_message_cls(content=user_prompt),
    ])

    updated_history = [*history, human_message_cls(content=question), ai_message_cls(content=response.content)]
    return response.content, updated_history


def main() -> None:
    deps = _load_deps()
    st = deps["st"]
    load_dotenv = deps["load_dotenv"]
    human_message_cls = deps["HumanMessage"]
    chat_openai_cls = deps["ChatOpenAI"]

    load_dotenv()

    st.set_page_config(page_title="FAISS RAG Chat", page_icon="💬", layout="wide")
    st.title("FAISS RAG Chat App")
    st.caption("Local vector store + conversation memory")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "vector_store" not in st.session_state:
        with st.spinner("Loading local FAISS index..."):
            st.session_state.vector_store = load_or_create_vector_store()

    with st.sidebar:
        st.header("Controls")
        if st.button("Rebuild Local FAISS Index", use_container_width=True):
            with st.spinner("Rebuilding index from local knowledge base..."):
                st.session_state.vector_store = build_vector_store()
            st.success("FAISS index rebuilt.")

        if st.button("Clear Chat Memory", use_container_width=True):
            st.session_state.messages = []
            st.success("Chat memory cleared.")

    for msg in st.session_state.messages:
        with st.chat_message("user" if isinstance(msg, human_message_cls) else "assistant"):
            st.markdown(msg.content)

    user_input = st.chat_input("Ask about password reset, billing, refunds, shipping, and support...")
    if not user_input:
        return

    with st.chat_message("user"):
        st.markdown(user_input)

    llm = chat_openai_cls(model="gpt-4o-mini", temperature=0.2)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, updated_history = build_answer(
                question=user_input,
                vector_store=st.session_state.vector_store,
                history=st.session_state.messages,
                llm=llm,
            )
            st.markdown(answer)

    st.session_state.messages = updated_history


if __name__ == "__main__":
    main()
