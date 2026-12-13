"""Tools exposed to the chat model."""

import requests
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from meow.config import ConfigurationError, get_settings
from meow.documents import retrieve_documents

class SearchInput(BaseModel):
    query: str = Field(description="The specific web search query string.")

_raw_search = DuckDuckGoSearchRun(region="us-en")

@tool(args_schema=SearchInput)
def search_tool(query: str) -> str:
    """Search the web for current events, definitions, and live data."""
    try:
        return _raw_search.invoke(query)
    except Exception:
        return "Search failed. The search provider is unavailable. Try again shortly."


class CalcInput(BaseModel):
    first_num: float = Field(description="The first number.")
    second_num: float = Field(description="The second number.")
    operation: str = Field(description="The mathematical operation: 'add', 'sub', 'mul', or 'div'.")

@tool(args_schema=CalcInput)
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """Perform basic arithmetic."""
    if operation == "add":
        return {"result": first_num + second_num}
    if operation == "sub":
        return {"result": first_num - second_num}
    if operation == "mul":
        return {"result": first_num * second_num}
    if operation == "div":
        if second_num == 0:
            return {"error": "Division by zero."}
        return {"result": first_num / second_num}
    return {"error": f"Unsupported operation '{operation}'"}


class StockInput(BaseModel):
    symbol: str = Field(description="The stock ticker symbol, e.g., AAPL.")

@tool(args_schema=StockInput)
def get_stock_price(symbol: str) -> dict:
    """Fetch latest stock price for a given ticker symbol."""
    settings = get_settings()
    if not settings.alpha_vantage_api_key:
        return {"error": "Alpha Vantage API key not configured."}
    try:
        response = requests.get(
            "https://www.alphavantage.co/query",
            params={
                "function": "GLOBAL_QUOTE",
                "symbol": symbol,
                "apikey": settings.alpha_vantage_api_key,
            },
            timeout=settings.request_timeout,
        )
        response.raise_for_status()
        return response.json()
    except requests.Timeout:
        return {"error": "The stock price request timed out. Try again shortly."}
    except (requests.RequestException, ValueError):
        return {"error": "The stock provider returned an unsuccessful or invalid response."}


class RAGInput(BaseModel):
    query: str = Field(description="The specific question to ask about the uploaded document.")

@tool(args_schema=RAGInput)
def rag_tool(query: str, config: RunnableConfig) -> dict:
    """Retrieve relevant information from the uploaded PDF to answer the user's query."""
    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        return {"error": "thread_id missing. Cannot perform vector search."}

    try:
        return retrieve_documents(query, str(thread_id))
    except ConfigurationError as exc:
        return {"error": str(exc)}
    except Exception:
        return {"error": "Document search failed. Check the embedding service and Pinecone connection."}


tools = [search_tool, get_stock_price, calculator, rag_tool]
