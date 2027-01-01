import os
import json
import time
import base64
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional, List
from io import BytesIO
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

import streamlit as st
from PIL import Image
from pydantic import BaseModel, Field, ValidationError
from dotenv import load_dotenv

load_dotenv()

DB_PATH = Path("data/expenses.db")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
# Uses the model already installed on the user's computer.
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen38-local:latest")


class Expense(BaseModel):
    amount: Optional[float] = Field(
        default=None,
        description="Exact amount only. Use null if missing, unreadable, or uncertain."
    )
    currency: Optional[str] = None
    category: str = Field(description="One of fuel, parking, spare_parts, meals, other.")
    description: str
    expense_date: Optional[str] = None
    technician: Optional[str] = None
    needs_clarification: bool
    clarification_question: Optional[str] = None


class ExtractionResult(BaseModel):
    expenses: List[Expense] = Field(default_factory=list)
    general_message: Optional[str] = None


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                amount REAL NOT NULL,
                currency TEXT,
                category TEXT NOT NULL,
                description TEXT NOT NULL,
                expense_date TEXT,
                technician TEXT,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()


def save_expense(expense: Expense, source: str) -> bool:
    # Never store a missing or uncertain amount.
    if expense.amount is None or expense.needs_clarification:
        return False

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO expenses
            (amount, currency, category, description, expense_date, technician, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            expense.amount, expense.currency, expense.category, expense.description,
            expense.expense_date, expense.technician, source,
            datetime.now().isoformat(timespec="seconds")
        ))
        conn.commit()
    return True


def get_expenses():
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM expenses ORDER BY id DESC").fetchall()
    return [dict(row) for row in rows]


def extract_expenses(message: str, image: Optional[Image.Image]) -> ExtractionResult:
    prompt = f"""
You are an expense extraction assistant for a field services company in Egypt.
Extract all distinct expenses from the technician's message and optional receipt image.

STRICT ACCURACY RULES:
1. Never guess, estimate, round, or invent an amount.
2. If an amount is missing, unreadable, ambiguous, or uncertain, set amount to null
   and needs_clarification to true.
3. Do not save an expense if its amount is null or needs_clarification is true.
4. If a message contains multiple expenses, return each expense separately.
5. Use only these categories: fuel, parking, spare_parts, meals, other.
6. Do not assume a currency. Use it only if stated or clearly visible.
7. Do not invent the date or technician name.
8. Ask a short clarification question in Arabic when the user's message is Arabic.
9. If there is no identifiable expense, return an empty expenses array and explain why.

Technician message:
{message or "[No text provided. Inspect the attached receipt image.]"}
"""

    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "format": ExtractionResult.model_json_schema(),
        "options": {"temperature": 0},
        "messages": [{
            "role": "user",
            "content": prompt
        }]
    }

    if image is not None:
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        payload["messages"][0]["images"] = [
            base64.b64encode(buffer.getvalue()).decode("ascii")
        ]

    request = Request(
        f"{OLLAMA_URL.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    last_error = None
    for attempt in range(3):
        try:
            with urlopen(request, timeout=180) as response:
                raw = json.loads(response.read().decode("utf-8"))

            content = raw.get("message", {}).get("content", "")
            if not content:
                raise ValueError("Ollama returned an empty response.")

            return ExtractionResult.model_validate_json(content)

        except (URLError, HTTPError, TimeoutError, ValueError,
                ValidationError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(
        f"Could not process the request after 3 attempts. "
        f"Check that Ollama is running and the model is available. Details: {last_error}"
    )


def main():
    st.set_page_config(
        page_title="Tareeq Expense Tracker",
        page_icon="🧾",
        layout="wide"
    )
    init_db()

    st.title("🧾 Tareeq Expense Tracker")
    st.caption("Expense extraction using your locally installed Ollama model.")

    with st.sidebar:
        st.header("Ollama settings")
        st.write(f"Server: `{OLLAMA_URL}`")
        st.write(f"Model: `{OLLAMA_MODEL}`")
        st.success("No Gemini API key or cloud API is required.")
        st.metric("Saved expenses", len(get_expenses()))

    chat_tab, records_tab = st.tabs(["💬 Expense chat", "📊 Saved expenses"])

    with chat_tab:
        if "messages" not in st.session_state:
            st.session_state.messages = []

        for item in st.session_state.messages:
            with st.chat_message(item["role"]):
                st.markdown(item["content"])

        uploaded_image = st.file_uploader(
            "Attach a receipt image (optional)",
            type=["png", "jpg", "jpeg", "webp"],
            key="receipt_upload"
        )
        user_message = st.chat_input("Example: دفعت 120 جنيه بنزين")

        if user_message or uploaded_image:
            shown = user_message or "📷 Receipt image attached"
            st.session_state.messages.append({"role": "user", "content": shown})

            with st.chat_message("user"):
                st.markdown(shown)
                if uploaded_image:
                    st.image(uploaded_image, caption="Uploaded receipt", width=320)

            with st.chat_message("assistant"):
                try:
                    image = (
                        Image.open(uploaded_image).convert("RGB")
                        if uploaded_image else None
                    )

                    with st.spinner("Ollama is analyzing the expense..."):
                        result = extract_expenses(user_message or "", image)

                    saved_count = 0
                    clarification_questions = []

                    for expense in result.expenses:
                        source = "image" if uploaded_image else "text"
                        if save_expense(expense, source):
                            saved_count += 1
                        else:
                            question = expense.clarification_question or (
                                f"ما المبلغ الصحيح للمصروف: {expense.description}؟"
                            )
                            clarification_questions.append(question)

                    response_parts = []
                    if saved_count:
                        response_parts.append(
                            f"✅ تم حفظ {saved_count} مصروف/مصروفات مؤكدة."
                        )
                    if clarification_questions:
                        response_parts.append(
                            "❓ لم أحفظ المصروفات غير المؤكدة. محتاج توضيح:\n"
                            + "\n".join(f"- {q}" for q in clarification_questions)
                        )
                    if not result.expenses:
                        response_parts.append(
                            result.general_message
                            or "لم أتمكن من تحديد مصروف واضح. أرسل تفاصيل أكثر."
                        )

                    answer = "\n\n".join(response_parts) or "لم يتم حفظ أي مصروف."
                    st.markdown(answer)

                    for expense in result.expenses:
                        with st.expander(expense.description or "Extracted expense"):
                            st.json(expense.model_dump())

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as exc:
                    answer = (
                        "❌ حصلت مشكلة أثناء معالجة المصروف. لم يتم حفظ بيانات غير مؤكدة. "
                        "تأكد أن Ollama يعمل وأن اسم الموديل صحيح، ثم جرّب مرة أخرى.\n\n"
                        f"Technical details: `{str(exc)[:500]}`"
                    )
                    st.error(answer)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

    with records_tab:
        rows = get_expenses()
        if rows:
            st.dataframe(rows, use_container_width=True, hide_index=True)
            total = sum(row["amount"] for row in rows)
            st.metric("Total saved expenses", f"{total:,.2f}")
            st.download_button(
                "Download expenses as JSON",
                data=json.dumps(rows, ensure_ascii=False, indent=2),
                file_name="expenses.json",
                mime="application/json"
            )
        else:
            st.info("No expenses have been saved yet.")


if __name__ == "__main__":
    main()
