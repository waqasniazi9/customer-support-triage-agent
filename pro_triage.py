import os
import json
from typing import List, Dict, Literal
from dataclasses import dataclass

from openai import OpenAI

# --------------- CONFIG ---------------

KB_FILE = "knowledge_base.txt"
MODEL_NAME = "gpt-4o-mini"   # or any chat model you have access to

# --------------- DATA MODELS ---------------


@dataclass
class ToolResult:
    name: str
    observation: str


@dataclass
class TriageResult:
    outcome: Literal["RESOLVED", "ESCALATED"]
    draft_reply: str
    human_note: str


# --------------- KNOWLEDGE BASE SETUP ---------------

DUMMY_FAQS = [
    "Q: What is your refund policy? A: You can request a full refund within 30 days of purchase.",
    "Q: How long does shipping take? A: Standard shipping takes 3-5 business days.",
    "Q: How can I reset my password? A: Click 'Forgot Password' on the login page and follow the email link.",
    "Q: How do I cancel my subscription? A: Go to Account Settings > Billing > Cancel Subscription.",
    "Q: Do you offer a warranty? A: Yes, we provide a 1-year warranty on all devices.",
    "Q: Which payment methods are accepted? A: We accept Visa, MasterCard, PayPal, and Apple Pay.",
    "Q: How can I apply a promo code? A: Enter your code in the discount field at checkout.",
    "Q: Where can I download invoices? A: Invoices are available under Account > Billing History.",
    "Q: How do I permanently delete my account? A: Contact support from your registered email.",
    "Q: Do you have a premium plan? A: Yes, you can upgrade to Premium from your dashboard."
]


def ensure_kb_file():
    """Create a dummy KB file with 10 FAQ entries if it does not exist."""
    if not os.path.exists(KB_FILE):
        with open(KB_FILE, "w", encoding="utf-8") as f:
            for line in DUMMY_FAQS:
                f.write(line + "\n")


def load_kb() -> List[str]:
    """Load KB lines."""
    ensure_kb_file()
    with open(KB_FILE, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


# --------------- TOOLS (ReAct Actions) ---------------

def search_kb(query: str) -> str:
    """
    Tool: search_kb(query)
    Very simple semantic search: looks for FAQs that share words with the query.
    In a real system, this would be ChromaDB or another vector store.
    """
    kb_items = load_kb()
    query_tokens = set(query.lower().split())
    best_score = 0
    best_item = None

    for item in kb_items:
        tokens = set(item.lower().split())
        score = len(query_tokens & tokens)
        if score > best_score:
            best_score = score
            best_item = item

    if best_score == 0 or best_item is None:
        return "No relevant FAQ found for this query."

    return f"Matched FAQ: {best_item}"


def escalate_to_human(reason: str) -> str:
    """
    Tool: escalate_to_human(reason)
    In real life, this might create a ticket or send an email.
    Here we just return a message describing the escalation.
    """
    return (
        "Ticket escalated with HIGH PRIORITY.\n"
        f"Reason: {reason}\n"
        "Please provide a detailed answer and update this FAQ if needed."
    )


# --------------- REACT LOOP ---------------

REACT_SYSTEM_PROMPT = """
You are a ReAct-based customer support triage agent.

Your job:
1. Read a customer complaint.
2. Decide whether you can answer using the local FAQ knowledge base via the `search_kb` tool.
3. If the FAQ answer is sufficient, draft a clear, friendly reply to the customer.
4. If the FAQ is missing or not enough, use `escalate_to_human` to flag this ticket for a human.

You must follow this loop:

Thought: Analyze the complaint and think whether the KB might have an answer.
Action: Use exactly one tool at a time: `search_kb` or `escalate_to_human`.
Observation: Read the result and think again if it's enough.
Final: Return a JSON object with:
- outcome: "RESOLVED" or "ESCALATED"
- draft_reply: the message to the customer (if resolved) or a suggested reply saying it's being escalated
- human_note: instructions for the human if escalated, otherwise a short note.

Always try `search_kb` first before deciding to escalate.
Use simple, clear English.
Return ONLY valid JSON in the final step.
"""


def run_react_triage(client: OpenAI, complaint: str) -> TriageResult:
    """
    Runs a manual ReAct loop:
    - Ask the model what tool to call.
    - Execute the tool.
    - Feed observation back.
    - Ask for final JSON output.
    """

    messages: List[Dict] = [
        {"role": "system", "content": REACT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Customer complaint: {complaint}"}
    ]

    # --- Step 1: Thought -> Action (tool decision) ---
    tool_decision = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.0
    )

    decision_text = tool_decision.choices[0].message.content or ""
    # Very simple parsing for a demo: look for tool name in the text
    # e.g., "Action: search_kb(\"...query...\")"
    tool_name = None
    tool_arg = complaint  # default: pass original complaint as query

    if "search_kb" in decision_text:
        tool_name = "search_kb"
    elif "escalate_to_human" in decision_text:
        tool_name = "escalate_to_human"

    # --- Step 2: Execute Action -> Observation ---
    tool_results: List[ToolResult] = []

    if tool_name == "search_kb":
        obs = search_kb(tool_arg)
        tool_results.append(ToolResult(name="search_kb", observation=obs))
    elif tool_name == "escalate_to_human":
        obs = escalate_to_human("Model decided this issue is not in the KB.")
        tool_results.append(ToolResult(
            name="escalate_to_human", observation=obs))
    else:
        # Fallback: escalate if no recognized tool
        obs = escalate_to_human("No tool selected; fallback escalation.")
        tool_results.append(ToolResult(
            name="escalate_to_human", observation=obs))

    # --- Step 3: Observation -> Final JSON ---
    # Add tool observation to messages as "assistant" + "observation" role
    observation_block = "\n\n".join(
        [f"Tool: {tr.name}\nObservation: {tr.observation}" for tr in tool_results]
    )

    messages.append({
        "role": "assistant",
        "content": f"Observation: {observation_block}"
    })

    messages.append({
        "role": "user",
        "content": "Now return the final decision as JSON with keys: outcome, draft_reply, human_note."
    })

    final_completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.0
    )

    final_text = final_completion.choices[0].message.content or ""

    # Parse JSON safely
    try:
        parsed = json.loads(final_text)
    except json.JSONDecodeError:
        # Fallback if model returned extra text; try to extract JSON substring
        start = final_text.find("{")
        end = final_text.rfind("}")
        if start != -1 and end != -1 and end > start:
            parsed = json.loads(final_text[start:end + 1])
        else:
            # As last resort, mark as escalated
            return TriageResult(
                outcome="ESCALATED",
                draft_reply="We are escalating your request to a human agent.",
                human_note="Model output was not valid JSON; please check logs."
            )

    outcome = parsed.get("outcome", "ESCALATED")
    draft_reply = parsed.get("draft_reply", "")
    human_note = parsed.get("human_note", "")

    # Normalize outcome
    if outcome not in ["RESOLVED", "ESCALATED"]:
        outcome = "ESCALATED"

    return TriageResult(
        outcome=outcome,
        draft_reply=draft_reply,
        human_note=human_note
    )


# --------------- CLI ENTRYPOINT ---------------

def main():
    # Read API key from environment variable for safety
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: Please set the OPENAI_API_KEY environment variable.")
        return

    client = OpenAI(api_key=api_key)

    ensure_kb_file()
    print("=== ReAct Customer Support Triage Agent ===")
    print("Enter a customer complaint (or blank line to exit).")

    while True:
        complaint = input("\nComplaint: ").strip()
        if not complaint:
            print("Exiting.")
            break

        result = run_react_triage(client, complaint)

        print("\n--- TRIAGE RESULT ---")
        print(f"Outcome    : {result.outcome}")
        print(f"Draft Reply:\n{result.draft_reply}")
        if result.outcome == "ESCALATED":
            print("\n--- HUMAN NOTE ---")
            print(result.human_note)


if __name__ == "__main__":
    main()
