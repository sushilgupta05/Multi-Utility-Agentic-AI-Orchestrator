"""Conversation history, streaming responses, and display titles."""

import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from meow.agent import get_chatbot
from meow.models import get_chat_model


def load_conversation(thread_id: str) -> list[dict]:
    state = get_chatbot().get_state(config={"configurable": {"thread_id": thread_id}})
    return [
        {"role": "user" if isinstance(msg, HumanMessage) else "assistant", "content": msg.content}
        for msg in state.values.get("messages", [])
        if not isinstance(msg, (SystemMessage, ToolMessage)) and msg.content
    ]


def stream_reply(user_text: str, thread_id: str):
    config = {
        "configurable": {"thread_id": thread_id},
        "metadata": {"thread_id": thread_id},
        "run_name": "agent_turn",
    }
    for message, _ in get_chatbot().stream(
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
        stream_mode="messages",
    ):
        if isinstance(message, (AIMessage, ToolMessage)):
            yield message


def generate_chat_title(user_text: str, ai_text: str) -> str:
    prompt = (
        "Create a short, 3-to-5 word title for a conversation that starts with this context. "
        f"User asked: '{user_text}'. AI replied: '{ai_text}'. "
        "Only return the title, no quotes, no punctuation, and no extra conversational text."
    )
    try:
        response = get_chat_model().invoke([HumanMessage(content=prompt)])
        title = re.sub(r"<think>.*?</think>", "", response.content, flags=re.DOTALL)
        return title.strip(' \n"') or user_text[:40]
    except Exception:
        return user_text[:40] or "New conversation"
