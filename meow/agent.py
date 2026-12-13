"""LangGraph message state and tool routing."""

from functools import lru_cache
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from meow.models import get_chat_model
from meow.database import get_checkpointer
from meow.tools import tools

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState, config=None):
    system_message = SystemMessage(
        content=(
            "You are a versatile, multi-utility AI assistant. Follow these routing rules strictly:\n"
            "1. For general knowledge, recipes, basic coding, or facts: Answer directly from your internal knowledge. DO NOT use the search tool.\n"
            "2. For live data, current events, or recent news: Use the `search_tool`.\n"
            "3. For questions about uploaded documents: Use the `rag_tool`.\n"
            "4. For math equations: Use the `calculator`.\n"
            "5. For stock market data: Use `get_stock_price`.\n"
            "CRITICAL: If the user's input is fragmented, ambiguous, or lacks context (e.g., 'Right now, which is ?'), DO NOT use any tools. Ask the user for clarification directly."
        )
    )

    messages = [system_message, *state["messages"]]
    response = get_chat_model().bind_tools(tools).invoke(messages, config=config)
    return {"messages": [response]}


@lru_cache(maxsize=1)
def get_chatbot():
    """Build the agent once per process, with persistent checkpoints."""
    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
    return graph.compile(checkpointer=get_checkpointer())
