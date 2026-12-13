"""Exercise Streamlit interactions with external services mocked."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from streamlit.testing.v1 import AppTest

from meow.chat import load_conversation
from meow.config import ConfigurationError

APP = Path(__file__).resolve().parents[1] / "app.py"


class AppTests(unittest.TestCase):
    def test_startup_missing_config(self):
        with patch("meow.agent.get_chatbot", side_effect=ConfigurationError("Add GROQ_API_KEY")):
            app = AppTest.from_file(str(APP)).run()
        self.assertFalse(app.exception)
        self.assertIn("GROQ_API_KEY", app.error[0].value)

    def test_prompt_new_chat_and_reopen(self):
        history = [
            {"role": "user", "content": "What is 18% of 245?"},
            {"role": "assistant", "content": "44.1"},
        ]
        with (
            patch("meow.agent.get_chatbot"),
            patch("meow.chat.stream_reply", return_value=iter([AIMessage(content="44.1")])) as stream,
            patch("meow.chat.generate_chat_title", return_value="Percentage calculation"),
            patch("meow.chat.load_conversation", return_value=history) as load,
        ):
            app = AppTest.from_file(str(APP)).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.get("file_uploader")), 1)
            thread = app.session_state["thread_id"]
            app.button(key="starter_calculate").click().run()
            self.assertFalse(app.exception)
            stream.assert_called_once_with(history[0]["content"], thread)
            self.assertEqual(app.session_state["message_history"], history)
            app.button(key="new_chat").click().run()
            self.assertNotEqual(app.session_state["thread_id"], thread)
            self.assertEqual(app.session_state["message_history"], [])
            app.button(key="side-thread-" + thread).click().run()
            load.assert_called_once_with(thread)
            self.assertEqual(app.session_state["message_history"], history)

    def test_service_failure_displays_recoverable_message(self):
        with (
            patch("meow.agent.get_chatbot"),
            patch("meow.chat.stream_reply", side_effect=RuntimeError("private provider details")),
            patch("meow.chat.generate_chat_title") as title,
        ):
            app = AppTest.from_file(str(APP)).run()
            app.chat_input[0].set_value("Hello").run()
            self.assertFalse(app.exception)
            answer = app.session_state["message_history"][-1]["content"]
            self.assertIn("could not complete", answer)
            self.assertNotIn("private", answer)
            title.assert_not_called()

    def test_history_filters_internal_messages(self):
        graph = Mock()
        graph.get_state.return_value = SimpleNamespace(values={"messages": [
            SystemMessage(content="rules"),
            HumanMessage(content="question"),
            AIMessage(content=""),
            ToolMessage(content="tool output", tool_call_id="call-1"),
            AIMessage(content="answer"),
        ]})
        with patch("meow.chat.get_chatbot", return_value=graph):
            self.assertEqual(load_conversation("existing-thread"), [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "answer"},
            ])


if __name__ == "__main__":
    unittest.main()
