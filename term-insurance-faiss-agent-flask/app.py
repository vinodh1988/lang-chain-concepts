from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template_string, request, session
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_FILE = PROJECT_ROOT / "data" / "term_insurance_kb.txt"
VECTOR_DIR = PROJECT_ROOT / "vector_store"
INDEX_NAME = "term_insurance_faiss"

PLAN_CATALOG = {
    "shield basic": {
        "entry_age": "18-55",
        "term": "10-35 years",
        "cover": "25 lakh to 1 crore",
        "summary": "Low-cost essential protection",
    },
    "shield plus": {
        "entry_age": "18-60",
        "term": "10-40 years",
        "cover": "50 lakh to 2 crore",
        "summary": "Balanced cover with optional riders",
    },
    "shield max": {
        "entry_age": "21-60",
        "term": "15-40 years",
        "cover": "1 crore to 5 crore",
        "summary": "High-cover flexible plan",
    },
}

SCOPE_KEYWORDS = {
    "term insurance",
    "insurance",
    "premium",
    "cover",
    "sum assured",
    "policy",
    "claim",
    "nominee",
    "smoker",
    "plan",
    "shield",
    "rider",
    "maturity",
    "life cover",
    "faq",
}

INDEX_LOCK = threading.Lock()
SESSIONS_LOCK = threading.Lock()
SESSION_HISTORY: dict[str, list[BaseMessage]] = {}
LLM_WITH_TOOLS: Any | None = None
TOOLS_MAP: dict[str, StructuredTool] = {}

SYSTEM_PROMPT = (
    "You are a strict term-insurance assistant. "
    "Only answer within term-insurance scope. "
    "Use tools when needed and prefer tool outputs over assumptions. "
    "If the user asks about non-insurance topics, politely refuse and redirect. "
    "For premium requests, call premium_calculator if inputs are present. "
    "For plan-specific requests, call plan_details. "
    "For FAQs and general policy info, call term_kb_search."
)


def _embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def _build_or_load_faiss() -> FAISS:
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    faiss_file = VECTOR_DIR / f"{INDEX_NAME}.faiss"
    pkl_file = VECTOR_DIR / f"{INDEX_NAME}.pkl"

    if faiss_file.exists() and pkl_file.exists():
        return FAISS.load_local(
            folder_path=str(VECTOR_DIR),
            embeddings=_embeddings(),
            index_name=INDEX_NAME,
            allow_dangerous_deserialization=True,
        )

    raw_text = DATA_FILE.read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    docs = splitter.create_documents([raw_text], metadatas=[{"source": "term_insurance_kb.txt"}])
    vs = FAISS.from_documents(docs, embedding=_embeddings())
    vs.save_local(str(VECTOR_DIR), index_name=INDEX_NAME)
    return vs


def premium_calculator(age: int, cover_lakh: int, term_years: int, smoker: bool = False) -> str:
    if age < 18 or age > 65:
        return "Premium calculator scope is age 18 to 65 only."
    if cover_lakh < 10 or cover_lakh > 500:
        return "Cover out of supported range. Use 10 to 500 lakh."
    if term_years < 5 or term_years > 40:
        return "Term out of supported range. Use 5 to 40 years."

    base_rate = 0.65  # per thousand of cover
    age_factor = 1.0 + max(age - 25, 0) * 0.018
    term_factor = 1.0 + max(term_years - 10, 0) * 0.02
    smoker_factor = 1.4 if smoker else 1.0

    cover_amount = cover_lakh * 100000
    annual_premium = (cover_amount / 1000) * base_rate * age_factor * term_factor * smoker_factor
    print("tools was called")
    return (
        "Estimated annual premium (illustrative only): "
        "INR discount: 10% for non-smokers, 5% for term > 20 years. Final premium may vary based on underwriting."
        f"INR {annual_premium:,.0f}. "
        f"Inputs used: age={age}, cover={cover_lakh} lakh, term={term_years} years, smoker={smoker}."
    )


def plan_details(plan_name: str) -> str:
    key = plan_name.strip().lower()
    if key not in PLAN_CATALOG:
        options = ", ".join(name.title() for name in PLAN_CATALOG)
        return f"Unknown plan. Available plans: {options}."

    plan = PLAN_CATALOG[key]
    return (
        f"{plan_name.title()}: Entry age {plan['entry_age']}, policy term {plan['term']}, "
        f"cover range {plan['cover']}, summary: {plan['summary']}."
    )


def _make_kb_tool(vector_store: FAISS) -> StructuredTool:
    def term_kb_search(question: str) -> str:
        docs = vector_store.similarity_search(question, k=3)
        if not docs:
            return "No term-insurance context found in local knowledge base."
        return "\n\n".join(d.page_content for d in docs)

    return StructuredTool.from_function(
        func=term_kb_search,
        name="term_kb_search",
        description=(
            "Search local term-insurance FAQ and policy knowledge in FAISS. "
            "Use for questions about definitions, claims, documents, maturity, and general policy details."
        ),
    )


def _scope_guard(text: str) -> bool:
    lowered = text.lower()
    return any(keyword in lowered for keyword in SCOPE_KEYWORDS)


def _get_session_id() -> str:
    sid = session.get("sid")
    if not sid:
        sid = str(uuid.uuid4())
        session["sid"] = sid
    return sid


def _get_history(sid: str) -> list[BaseMessage]:
    with SESSIONS_LOCK:
        return SESSION_HISTORY.setdefault(sid, [])


def _get_llm_and_tools() -> tuple[Any, dict[str, StructuredTool]]:
    global LLM_WITH_TOOLS, TOOLS_MAP

    with INDEX_LOCK:
        if LLM_WITH_TOOLS is not None:
            return LLM_WITH_TOOLS, TOOLS_MAP

        vector_store = _build_or_load_faiss()

        tools = [
            StructuredTool.from_function(
                func=premium_calculator,
                name="premium_calculator",
                description=(
                    "Calculate estimated annual premium for term insurance. "
                    "Inputs: age (int), cover_lakh (int), term_years (int), smoker (bool)."
                ),
            ),
            StructuredTool.from_function(
                func=plan_details,
                name="plan_details",
                description="Get details for one plan name: shield basic, shield plus, or shield max.",
            ),
            _make_kb_tool(vector_store),
        ]

        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
        LLM_WITH_TOOLS = llm.bind_tools(tools)
        TOOLS_MAP = {t.name: t for t in tools}
        return LLM_WITH_TOOLS, TOOLS_MAP


def _run_agent(user_message: str, history: list[BaseMessage]) -> str:
    """Manual tool-calling loop compatible with LangChain 1.x."""
    llm_with_tools, tools_map = _get_llm_and_tools()

    messages: list[BaseMessage] = [
        SystemMessage(content=SYSTEM_PROMPT),
        *history,
        HumanMessage(content=user_message),
    ]

    for _ in range(6):  # max iterations to prevent infinite loops
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not getattr(response, "tool_calls", None):
            return response.content or "I could not generate a response."

        for tc in response.tool_calls:
            tool = tools_map.get(tc["name"])
            if tool is None:
                result = f"Unknown tool: {tc['name']}"
            else:
                try:
                    result = tool.invoke(tc["args"])
                except Exception as exc:
                    result = f"Tool error: {exc}"
            messages.append(
                ToolMessage(content=str(result), tool_call_id=tc["id"])
            )

    return response.content or "I could not generate a response."


def create_app() -> Flask:
    load_dotenv()

    app = Flask(__name__)
    app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-change-me")

    @app.route("/", methods=["GET"])
    def index() -> Any:
        return render_template_string(
            """
<!doctype html>
<html>
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\" />
  <title>Term Insurance Agent</title>
  <style>
    body { font-family: Georgia, serif; background: #f4f0e8; margin: 0; color: #1f2937; }
    .wrap { max-width: 860px; margin: 24px auto; background: #fff; border-radius: 14px; box-shadow: 0 10px 30px rgba(0,0,0,0.08); overflow: hidden; }
    .head { background: linear-gradient(120deg, #0f766e, #0b4f6c); color: #fff; padding: 18px 20px; }
    .chat { padding: 18px; height: 58vh; overflow-y: auto; }
    .msg { margin: 10px 0; padding: 10px 12px; border-radius: 10px; line-height: 1.4; white-space: pre-wrap; }
    .user { background: #dcfce7; }
    .bot { background: #ecfeff; }
    .composer { display: flex; gap: 10px; padding: 16px; border-top: 1px solid #e5e7eb; }
    input { flex: 1; padding: 10px; border: 1px solid #cbd5e1; border-radius: 8px; }
    button { border: none; padding: 10px 14px; border-radius: 8px; background: #0f766e; color: #fff; cursor: pointer; }
    .muted { font-size: 12px; color: #475569; margin-top: 8px; }
  </style>
</head>
<body>
  <div class=\"wrap\">
    <div class=\"head\">
      <h2 style=\"margin:0\">Term Insurance Agent</h2>
      <div class=\"muted\">Memory + Tools + FAISS (strictly in-scope)</div>
    </div>
    <div id=\"chat\" class=\"chat\"></div>
    <div class=\"composer\">
      <input id=\"q\" placeholder=\"Ask about plans, premium, claims, documents...\" />
      <button onclick=\"sendMsg()\">Send</button>
      <button onclick=\"resetChat()\">Reset Memory</button>
    </div>
  </div>

<script>
const chat = document.getElementById('chat');
const input = document.getElementById('q');

function push(role, text){
  const div = document.createElement('div');
  div.className = 'msg ' + (role === 'user' ? 'user' : 'bot');
  div.textContent = text;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

async function sendMsg(){
  const message = input.value.trim();
  if(!message){ return; }
  push('user', message);
  input.value = '';

  const res = await fetch('/api/chat', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({message})
  });
  const data = await res.json();
  push('bot', data.answer || data.error || 'No response');
}

async function resetChat(){
  await fetch('/api/reset', {method:'POST'});
  chat.innerHTML = '';
  push('bot', 'Memory reset complete. Ask a new term-insurance question.');
}

push('bot', 'Hi. I can help with term insurance FAQs, plans, and premium estimates.');
</script>
</body>
</html>
            """
        )

    @app.route("/api/reset", methods=["POST"])
    def reset() -> Any:
        sid = _get_session_id()
        with SESSIONS_LOCK:
            SESSION_HISTORY[sid] = []
        return jsonify({"ok": True})

    @app.route("/api/chat", methods=["POST"])
    def chat() -> Any:
        payload = request.get_json(silent=True) or {}
        user_message = str(payload.get("message", "")).strip()
        if not user_message:
            return jsonify({"error": "message is required"}), 400

        sid = _get_session_id()
        history = _get_history(sid)

        if not _scope_guard(user_message):
            out = "I am limited to term insurance topics only. Ask about plans, premium, claims, cover, or policy FAQs."
            with SESSIONS_LOCK:
                history.append(HumanMessage(content=user_message))
                history.append(AIMessage(content=out))
            return jsonify({"answer": out})

        if not os.getenv("OPENAI_API_KEY"):
            return jsonify({"error": "OPENAI_API_KEY is missing. Set it in .env"}), 500

        try:
            answer = _run_agent(user_message, history)
        except Exception as exc:
            return jsonify({"error": f"agent failure: {exc}"}), 500

        with SESSIONS_LOCK:
            history.append(HumanMessage(content=user_message))
            history.append(AIMessage(content=answer))

        return jsonify({"answer": answer})

    return app


if __name__ == "__main__":
    flask_app = create_app()
    flask_app.run(host="127.0.0.1", port=5000, debug=True)
