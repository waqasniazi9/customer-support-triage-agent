import os
import json
import sqlite3
from datetime import datetime
from typing import List, Dict, Literal

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

try:
    import chromadb
except Exception:
    chromadb = None

try:
    from tavily import TavilyClient
except Exception:
    TavilyClient = None


load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

KB_FILE = "knowledge_base.txt"
DB_FILE = "triage_tickets.db"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "support_kb"

DUMMY_FAQS = [
    "How do I reset my password? Click Forgot Password on the login page and follow the email link.",
    "How long does shipping take? Standard shipping takes 3 to 5 business days.",
    "What is your refund policy? Refunds are available within 30 days of purchase.",
    "How do I cancel my subscription? Go to Account Settings, then Billing, then Cancel Subscription.",
    "Which payment methods are accepted? We accept Visa, Mastercard, PayPal, and Apple Pay.",
    "How do I apply a promo code? Enter the promo code at checkout in the discount field.",
    "Where can I find invoices? Invoices are available in Billing History as PDF downloads.",
    "How do I change my email address? Update it from your Account Settings profile page.",
    "Do you offer a warranty? Hardware products include a 1-year manufacturer warranty.",
    "How do I close my account? Contact support from your registered email address."
]


def ensure_kb_file():
    if not os.path.exists(KB_FILE):
        with open(KB_FILE, "w", encoding="utf-8") as f:
            f.write("\n".join(DUMMY_FAQS))


def load_kb_lines() -> List[str]:
    ensure_kb_file()
    with open(KB_FILE, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def ensure_db():
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS escalations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            complaint TEXT NOT NULL,
            reason TEXT NOT NULL,
            priority TEXT NOT NULL,
            suggested_query TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def save_escalation(complaint: str, reason: str, priority: str, suggested_query: str):
    ensure_db()
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO escalations (complaint, reason, priority, suggested_query) VALUES (?, ?, ?, ?)",
        (complaint, reason, priority, suggested_query),
    )
    conn.commit()
    conn.close()


def parse_json_safe(text: str) -> Dict:
    try:
        return json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                return {}
        return {}


def simple_rank_search(query: str, top_k: int = 3) -> Dict:
    lines = load_kb_lines()
    q_tokens = set(query.lower().replace("?", "").replace(",", "").split())

    scored = []
    for line in lines:
        text = line.lower()
        t_tokens = set(text.replace("?", "").replace(",", "").split())
        overlap = len(q_tokens & t_tokens)
        bonus = 0
        if any(word in text for word in ["refund", "cancel", "password", "shipping", "payment", "invoice", "warranty"]):
            bonus += 1
        scored.append((overlap + bonus, line))

    scored.sort(key=lambda x: x[0], reverse=True)
    matches = [{"score": s, "text": t} for s, t in scored[:top_k] if s > 0]
    return {"found": bool(matches), "matches": matches}


def chroma_search(query: str, top_k: int = 3) -> Dict:
    if chromadb is None:
        return simple_rank_search(query, top_k=top_k)

    ensure_kb_file()
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    existing = collection.count()
    if existing == 0:
        docs = load_kb_lines()
        ids = [f"faq_{i}" for i in range(len(docs))]
        collection.add(documents=docs, ids=ids)

    results = collection.query(query_texts=[query], n_results=top_k)
    docs = results.get("documents", [[]])[0]
    dists = results.get("distances", [[]])[0]

    matches = []
    for doc, dist in zip(docs, dists):
        score = max(0.0, 1.0 - float(dist))
        matches.append({"score": round(score, 4), "text": doc})

    return {"found": len(matches) > 0, "matches": matches}


def tavily_search(query: str) -> Dict:
    if TavilyClient is None or not TAVILY_API_KEY:
        return {"found": False, "results": []}

    tavily = TavilyClient(api_key=TAVILY_API_KEY)
    res = tavily.search(query=query, max_results=3)
    return {"found": True, "results": res.get("results", [])[:3]}


def escalate_to_human(reason: str, complaint: str, priority: str = "HIGH") -> Dict:
    suggested_query = f"Please answer this complaint clearly: {complaint}"
    save_escalation(complaint, reason, priority, suggested_query)
    return {
        "escalated": True,
        "priority": priority,
        "reason": reason,
        "suggested_query": suggested_query,
    }


def build_system_prompt() -> str:
    return (
        "You are a customer support triage agent.\n"
        "Use ReAct reasoning internally: Thought -> Action -> Observation.\n"
        "First search the knowledge base.\n"
        "If the KB is not enough, consider web search as backup.\n"
        "If still not enough, escalate to a human with HIGH priority.\n"
        "Return only valid JSON with keys: outcome, draft_reply, human_priority, human_query."
    )


def get_client():
    if not OPENAI_API_KEY:
        return None
    return OpenAI(api_key=OPENAI_API_KEY)


def run_triage(complaint: str, use_chroma: bool = True) -> Dict:
    client = get_client()
    if client is None:
        return {
            "outcome": "ESCALATED",
            "draft_reply": "OPENAI_API_KEY is missing.",
            "human_priority": "HIGH",
            "human_query": "Set your OpenAI API key in .env or environment variables.",
            "logs": []
        }

    logs = []
    messages = [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": complaint},
    ]

    draft = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.0,
    ).choices[0].message.content or ""
    logs.append({"step": "Thought", "content": draft})

    kb = chroma_search(
        complaint) if use_chroma else simple_rank_search(complaint)
    logs.append({"tool": "search_kb", "observation": kb})

    if kb.get("found") and kb.get("matches"):
        best = kb["matches"][0]["text"]
        reply = f"Thanks for contacting support. Based on our knowledge base: {best}"
        return {
            "outcome": "RESOLVED",
            "draft_reply": reply,
            "human_priority": "LOW",
            "human_query": "",
            "logs": logs,
        }

    web = tavily_search(complaint)
    logs.append({"tool": "tavily_search", "observation": web})

    if web.get("found"):
        esc = escalate_to_human(
            "No definitive KB answer. Web results exist, but human validation is required.",
            complaint,
            "HIGH",
        )
        logs.append({"tool": "escalate_to_human", "observation": esc})
        return {
            "outcome": "ESCALATED",
            "draft_reply": "We are escalating your request to a human support agent.",
            "human_priority": "HIGH",
            "human_query": f"Please answer this complaint clearly: {complaint}",
            "logs": logs,
        }

    esc = escalate_to_human(
        "No matching KB answer and no reliable web fallback.",
        complaint,
        "HIGH",
    )
    logs.append({"tool": "escalate_to_human", "observation": esc})

    return {
        "outcome": "ESCALATED",
        "draft_reply": "We are escalating your request to a human support agent.",
        "human_priority": "HIGH",
        "human_query": f"Please answer this complaint clearly: {complaint}",
        "logs": logs,
    }


st.set_page_config(page_title="ReAct Customer Support Triage",
                   page_icon="🎫", layout="wide")
st.title("🎫 ReAct Customer Support Triage Agent")
st.caption("Local KB + ChromaDB + Tavily fallback + SQLite escalation logging")

ensure_kb_file()
ensure_db()

with st.sidebar:
    st.header("Settings")
    use_chroma = st.toggle("Use ChromaDB", value=True)
    st.write("ChromaDB runs locally and can persist data on disk.")
    st.write("Tavily works as a backup web search tool.")
    st.write("Escalations are saved to SQLite.")

complaint = st.text_area(
    "Enter customer complaint",
    value="I want to cancel my subscription and get a refund."
)

if st.button("Run Triage"):
    if not complaint.strip():
        st.error("Please enter a complaint.")
    else:
        result = run_triage(complaint.strip(), use_chroma=use_chroma)

        st.subheader("Result")
        if result["outcome"] == "RESOLVED":
            st.success("Resolved")
        else:
            st.warning("Escalated")

        st.write("**Draft reply:**")
        st.write(result["draft_reply"])

        st.write("**Human priority:**")
        st.write(result["human_priority"])

        st.write("**Human query:**")
        st.write(result["human_query"])

        with st.expander("Debug logs"):
            st.json(result["logs"])
