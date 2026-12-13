"""Service tests use local doubles and never require credentials."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from meow.agent import get_chatbot
from meow.config import ConfigurationError, Settings, get_settings
from meow.documents import ingest_pdf, retrieve_documents
from meow.models import GeminiEmbeddings, get_embeddings
from meow.tools import calculator, get_stock_price, rag_tool, search_tool


class ToolTests(unittest.TestCase):
    @patch("meow.models.genai.Client")
    def test_gemini_embedding_formats_documents_and_queries(self, client):
        client.return_value.models.embed_content.return_value.embeddings = [
            type("Embedding", (), {"values": [0.5] * 384})()
        ]
        embeddings = GeminiEmbeddings("private", "gemini-embedding-2")
        self.assertEqual(len(embeddings.embed_documents(["A cat"])[0]), 384)
        self.assertEqual(len(embeddings.embed_query("What animal?")), 384)
        calls = client.return_value.models.embed_content.call_args_list
        self.assertEqual(calls[0].kwargs["contents"], "title: none | text: A cat")
        self.assertEqual(
            calls[1].kwargs["contents"],
            "task: question answering | query: What animal?",
        )
        self.assertEqual(calls[0].kwargs["config"].output_dimensionality, 384)

    @patch("meow.models.GeminiEmbeddings")
    @patch("meow.models.get_settings")
    def test_embedding_provider_is_gemini(self, settings, gemini):
        get_embeddings.cache_clear()
        self.addCleanup(get_embeddings.cache_clear)
        settings.return_value = Settings("groq", "db", gemini_api_key="private")
        self.assertIs(get_embeddings(), gemini.return_value)

    @patch("meow.documents.PineconeVectorStore")
    @patch("meow.documents.get_embeddings")
    @patch("meow.documents.get_settings")
    def test_gemini_vectors_use_separate_namespace(self, settings, embeddings, store):
        from meow.documents import get_vector_store

        settings.return_value = Settings(
            "groq", "db", gemini_api_key="private", pinecone_api_key="pinecone"
        )
        get_vector_store("thread-a")
        self.assertEqual(store.call_args.kwargs["namespace"], "thread-a-gemini2")
        settings.return_value = Settings("groq", "db", pinecone_api_key="pinecone")
        with self.assertRaisesRegex(ConfigurationError, "GEMINI_API_KEY"):
            get_vector_store("thread-a")

    def test_calculator_operations_and_errors(self):
        for operation, expected in (("add", 9), ("sub", 3), ("mul", 18), ("div", 2)):
            with self.subTest(operation=operation):
                self.assertEqual(calculator.invoke({
                    "first_num": 6, "second_num": 3, "operation": operation
                }), {"result": expected})
        self.assertIn("error", calculator.invoke({
            "first_num": 6, "second_num": 0, "operation": "div"
        }))
        self.assertIn("error", calculator.invoke({
            "first_num": 6, "second_num": 3, "operation": "power"
        }))

    @patch("meow.tools.requests.get")
    @patch("meow.tools.get_settings")
    def test_stock_timeout_invalid_response_and_missing_key(self, settings, request):
        settings.return_value = Settings("groq", "db", alpha_vantage_api_key="private")
        request.side_effect = requests.Timeout("private")
        self.assertIn("timed out", get_stock_price.invoke({"symbol": "AAPL"})["error"])
        self.assertEqual(request.call_args.kwargs["timeout"], 30)
        request.side_effect = None
        request.return_value.raise_for_status.side_effect = requests.HTTPError("private")
        result = get_stock_price.invoke({"symbol": "AAPL"})
        self.assertIn("error", result)
        self.assertNotIn("private", str(result))
        request.return_value.raise_for_status.side_effect = None
        request.return_value.json.side_effect = ValueError("invalid JSON")
        self.assertIn("error", get_stock_price.invoke({"symbol": "AAPL"}))
        request.reset_mock()
        settings.return_value = Settings("groq", "db")
        self.assertIn("not configured", get_stock_price.invoke({"symbol": "AAPL"})["error"])
        request.assert_not_called()

    @patch("meow.tools._raw_search")
    def test_search_failure(self, search):
        search.invoke.side_effect = RuntimeError("provider exception")
        self.assertIn("Search failed", search_tool.invoke({"query": "news"}))

    @patch("meow.tools.retrieve_documents")
    def test_rag_receives_current_thread(self, retrieve):
        retrieve.return_value = {"context": ["a passage"]}
        config = {"configurable": {"thread_id": "existing-thread"}}
        self.assertEqual(rag_tool.invoke({"query": "summary"}, config=config), retrieve.return_value)
        retrieve.assert_called_once_with("summary", "existing-thread")
        retrieve.reset_mock()
        self.assertIn("error", rag_tool.invoke({"query": "summary"}, config={}))
        retrieve.assert_not_called()

    def test_missing_settings_are_named(self):
        get_settings.cache_clear()
        self.addCleanup(get_settings.cache_clear)
        with patch("meow.config.load_dotenv"), patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ConfigurationError, "GROQ_API_KEY.*POSTGRES_URI"):
                get_settings()

    @patch("meow.documents.get_vector_store")
    @patch("meow.documents.PyPDFLoader")
    def test_pdf_retry_ids_metadata_and_cleanup(self, loader, store):
        loader.return_value.load.return_value = [Document(page_content="A document paragraph.")]
        store.return_value.add_documents.side_effect = [RuntimeError("interrupted"), None]
        with self.assertRaises(RuntimeError):
            ingest_pdf(b"test fixture", "thread-a", "notes.pdf")
        failed_path = Path(loader.call_args.args[0])
        self.assertFalse(failed_path.exists())
        result = ingest_pdf(b"test fixture", "thread-a", "notes.pdf")
        calls = store.return_value.add_documents.call_args_list
        self.assertEqual(calls[0].kwargs["ids"], calls[1].kwargs["ids"])
        self.assertEqual(calls[1].args[0][0].metadata["source"], "notes.pdf")
        self.assertEqual(result["chunks"], 1)
        self.assertFalse(Path(loader.call_args.args[0]).exists())
        store.assert_called_with("thread-a")

    @patch("meow.documents.get_vector_store")
    def test_retrieval_uses_thread_namespace(self, store):
        store.return_value.similarity_search.return_value = [
            Document(page_content="Existing content", metadata={"page": 2})
        ]
        result = retrieve_documents("question", "old-thread")
        store.assert_called_once_with("old-thread")
        store.return_value.similarity_search.assert_called_once_with("question", k=4)
        self.assertEqual(result["context"], ["Existing content"])

    @patch("meow.agent.get_checkpointer", return_value=InMemorySaver())
    @patch("meow.agent.get_chat_model")
    def test_graph_executes_tool_and_restores_messages(self, model, checkpoint):
        get_chatbot.cache_clear()
        self.addCleanup(get_chatbot.cache_clear)
        model.return_value.bind_tools.return_value.invoke.side_effect = [
            AIMessage(content="", tool_calls=[{
                "name": "calculator", "args": {"first_num": 7, "second_num": 6, "operation": "mul"},
                "id": "calculate-1", "type": "tool_call",
            }]),
            AIMessage(content="42"),
        ]
        graph = get_chatbot()
        config = {"configurable": {"thread_id": "test-thread"}}
        result = graph.invoke({"messages": [HumanMessage(content="7 times 6")]}, config=config)
        self.assertEqual(result["messages"][-1].content, "42")
        self.assertTrue(any(isinstance(m, ToolMessage) and "42" in m.content for m in result["messages"]))
        self.assertEqual(graph.get_state(config).values["messages"][-1].content, "42")


if __name__ == "__main__":
    unittest.main()
