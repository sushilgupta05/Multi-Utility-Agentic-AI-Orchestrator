"""Meow Streamlit page and session interactions."""

import uuid
from html import escape
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, ToolMessage

from meow.agent import get_chatbot
from meow.chat import generate_chat_title, load_conversation, stream_reply
from meow.config import ConfigurationError
from meow.documents import ingest_pdf

ASSETS = Path(__file__).parent / "assets"
MEOW_MARK = ASSETS / "meow.png"

st.set_page_config(page_title="Meow", page_icon=str(MEOW_MARK), layout="wide")
st.html(ASSETS / "meow.css")

try:
    get_chatbot()
except ConfigurationError as exc:
    st.error(str(exc))
    st.stop()
except Exception:
    st.error("Meow could not initialize. Check your PostgreSQL connection and service configuration.")
    st.stop()


# =========================== Utilities ===========================
def generate_thread_id():
    return str(uuid.uuid4())

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []
    st.session_state["chat_titles"][thread_id] = "Untitled Chat"

def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

def select_thread(thread_id):
    try:
        messages = load_conversation(thread_id)
    except Exception:
        st.session_state["history_error"] = "Conversation could not be loaded. Try again."
        return
    st.session_state["thread_id"] = thread_id
    st.session_state["message_history"] = messages


def start_prompt(prompt):
    st.session_state["starter_prompt"] = prompt

# ======================= Session Initialization ===================
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = []

if "chat_titles" not in st.session_state:
    st.session_state["chat_titles"] = {}

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

add_thread(st.session_state["thread_id"])

thread_key = str(st.session_state["thread_id"])
thread_docs = st.session_state["ingested_docs"].setdefault(thread_key, {})
threads = st.session_state["chat_threads"][::-1]
if history_error := st.session_state.pop("history_error", None):
    st.error(history_error)

with st.sidebar:
    st.html('<div class="wordmark">Meow</div>')
    st.button("New conversation", icon=":material/add:", key="new_chat",
              type="primary", width="stretch", on_click=reset_chat)
    st.html('<h2 class="rail-heading">Conversations</h2>')
    for t_id in threads:
        title = st.session_state["chat_titles"].get(t_id, "Untitled Chat")
        button_label = "Untitled conversation" if title == "Untitled Chat" else title
        with st.container(key=f"nav_{'active' if t_id == thread_key else 'item'}_{t_id}"):
            st.button(button_label, key=f"side-thread-{t_id}", icon=":material/chat_bubble_outline:",
                      type="tertiary", width="stretch", on_click=select_thread, args=(t_id,))

    st.divider()
    st.html('<h2 class="rail-heading documents-heading">Documents</h2>')
    uploaded_pdf = st.file_uploader("Attach a PDF to this conversation", type=["pdf"],
                                    key=f"pdf_{thread_key}", label_visibility="collapsed")
    if uploaded_pdf and uploaded_pdf.name not in thread_docs:
        with st.status("Indexing document…") as status_box:
            try:
                summary = ingest_pdf(
                    uploaded_pdf.getvalue(), thread_id=thread_key, filename=uploaded_pdf.name
                )
            except ConfigurationError as exc:
                status_box.update(label=str(exc), state="error")
            except Exception:
                status_box.update(
                    label="PDF indexing failed. Check the PDF and document service settings.",
                    state="error",
                )
            else:
                thread_docs[uploaded_pdf.name] = summary
                status_box.update(label="Document ready", state="complete")
    for name in thread_docs:
        st.caption(f":material/task_alt: {escape(name)}")

# ============================ Main Layout ========================
typed_input = st.chat_input("Message Meow…", key="composer")
user_input = st.session_state.pop("starter_prompt", None) or typed_input
history = st.session_state["message_history"]
chat_title = st.session_state["chat_titles"].get(thread_key, "Untitled Chat")
display_title = "New conversation" if chat_title == "Untitled Chat" else chat_title
if not history and not user_input:
    with st.container(key="welcome", horizontal_alignment="center", gap=None):
        st.image(str(MEOW_MARK), width=50)
        st.html("""
            <header class="intro">
              <h1>Meow</h1>
              <p>Ask a question, search the web, or explore a PDF.</p>
            </header>
        """)
    starters = [
        ("travel_explore", "Search the web", "What's new in space exploration this week?"),
        ("monitoring", "Check a stock", "What is the latest stock price for Apple (AAPL)?"),
        ("calculate", "Run a calculation", "What is 18% of 245?"),
    ]
    if thread_docs:
        starters[0] = ("description", "Explore the PDF", "Summarize the key points in my uploaded PDF.")
    with st.container(key="starters", gap=None):
        for icon, label, prompt in starters:
            st.button(f"**{label}**\n\n{prompt}", icon=f":material/{icon}:",
                      key=f"starter_{icon}", width="stretch", wrap=True,
                      on_click=start_prompt, args=(prompt,))
else:
    st.html(f'<header class="conversation-title"><span>Meow</span>'
            f'<h1>{escape(display_title)}</h1></header>')

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"], avatar=str(MEOW_MARK) if message["role"] == "assistant" else ":material/person:"):
        st.markdown(message["content"])

if user_input:

    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar=str(MEOW_MARK)):
        status_holder = {"box": None, "failed": False}

        def ai_only_stream():
            try:
                for message_chunk in stream_reply(user_input, thread_key):
                    if isinstance(message_chunk, ToolMessage):
                        tool_name = getattr(message_chunk, "name", "tool")
                        if status_holder["box"] is None:
                            status_holder["box"] = st.status(
                                f"Using {tool_name.replace('_', ' ')}…", expanded=False
                            )
                        else:
                            status_holder["box"].update(
                                label=f"Using {tool_name.replace('_', ' ')}…",
                                state="running",
                                expanded=False,
                            )

                    if isinstance(message_chunk, AIMessage) and message_chunk.content:
                        yield message_chunk.content

            except Exception:
                status_holder["failed"] = True
                yield "\n\n*Meow could not complete this response. Check your service connections and try again.*"

        ai_message = st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            if status_holder["failed"]:
                status_holder["box"].update(
                    label="Tool request failed", state="error", expanded=False
                )
            else:
                status_holder["box"].update(
                    label="Tool request complete", state="complete", expanded=False
                )

    if ai_message:
        st.session_state["message_history"].append(
            {"role": "assistant", "content": ai_message}
        )

        if len(st.session_state["message_history"]) == 2 and not status_holder["failed"]:
            new_title = generate_chat_title(user_input, ai_message)
            st.session_state["chat_titles"][st.session_state["thread_id"]] = new_title
            st.rerun()
