# Meow

Meow is a Streamlit assistant for questions, web searches, basic calculations, stock quotes, and questions about uploaded PDFs. Its interface uses a black-and-white theme with conversation history and document uploads in the sidebar.

## Run locally

Python 3.12 is the tested runtime. Run the following commands from the repository root in PowerShell.

```powershell
python -m venv AI_Chatbot
.\AI_Chatbot\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Fill in your settings in `.env`, then start the app.

```powershell
.\AI_Chatbot\Scripts\python.exe -m streamlit run app.py
```

## Service configuration

| Setting | Purpose | Required |
| --- | --- | --- |
| `GROQ_API_KEY` | Chat responses, tool selection, and conversation titles | At startup |
| `HUGGINGFACE_API_KEY` | Hosted embeddings for document passages and questions | At startup |
| `POSTGRES_URI` | PostgreSQL connection string for conversation checkpoints | At startup |
| `PINECONE_API_KEY` | Vector storage and PDF search | For PDF features |
| `PINECONE_INDEX_NAME` | Existing vector index, defaults to `multi-agent` | For PDF features |
| `ALPHA_VANTAGE_API_KEY` | Stock quotes | For stock queries |

Use a running local or cloud PostgreSQL database. Its database user must be able to create the checkpoint tables. The app runs the checkpoint schema setup when its agent is first initialized. Copy the connection string and connection options from your database provider.

For PDF search, create a Pinecone dense vector index with 384 dimensions and cosine similarity. The configured embedding model is `BAAI/bge-small-en-v1.5`. Hugging Face account needs inference access to this model.

The chat model is `openai/gpt-oss-120b`, hosted by Groq. Model names and request timeout defaults are centralized in `meow/config.py`. Environment variables already set in the process take precedence over values from `.env`.

The repository includes `.env.example` with empty credential fields. Local credentials belong in `.env`, which Git ignores.

## Using Meow

- Type a question or select a suggested prompt to begin a conversation.
- Upload a text-based PDF from the sidebar, then ask about its contents.
- Use **New conversation** to start a separate conversation with its own document namespace.
- Select a conversation in the sidebar to load its saved messages.

## Project structure

```text
app.py                       Streamlit layout, widgets, and session state
meow/
  __init__.py                Application package
  config.py                  Environment loading and settings validation
  models.py                  Groq and Hugging Face clients
  agent.py                   LangGraph message state and tool routing
  tools.py                   Web, stock, calculator, and PDF tool interfaces
  documents.py               PDF extraction, vector indexing, and retrieval
  database.py                PostgreSQL pool and checkpoint lifecycle
  chat.py                    Message streaming, history, and chat titles
assets/
  meow.css                   Interface styles
  meow.png                   Logo and chat avatar
.streamlit/config.toml       Streamlit theme
tests/
  test_tools.py              Tool, graph, configuration, and document tests
  test_app.py                Interface interactions and history tests
.env.example                Settings template
requirements.txt            Pinned direct dependencies
```

## Request flow

1. Streamlit sends the user's message and conversation ID to the chat service.
2. LangGraph supplies the message history and routing instructions to the Groq model.
3. The model answers directly or calls a registered tool. Tool results return to the model so it can compose a response.
4. Streamlit displays the response as it arrives. PostgreSQL stores graph checkpoints under the conversation ID.

PDF uploads follow a separate path. The document service extracts text, splits it into passages of up to 1,000 characters with a 200-character overlap, and stores their embeddings in the conversation's Pinecone namespace. PDF queries retrieve up to four relevant passages. Stable chunk IDs allow retries to overwrite chunks from the same uploaded content.

## Tests

The test suite uses Python's built-in `unittest` runner and mocked external services. It covers tool routing, error handling, document retry behavior, conversation switching, and startup validation.

```powershell
.\AI_Chatbot\Scripts\python.exe -m unittest discover -s tests -v
.\AI_Chatbot\Scripts\python.exe -m pip check
```

Direct dependencies are pinned to the versions used for local verification. Transitive dependencies are resolved by pip during installation.

## Current behavior and troubleshooting

- PostgreSQL persists message checkpoints. Sidebar conversation IDs, titles, and uploaded-file listings live in Streamlit session state. A new browser session starts a fresh sidebar.
- Documents are scoped by conversation ID. There is currently no account login or cross-session conversation browser.
- PDF extraction expects embedded text. Scanned documents need OCR before upload.
- A startup configuration error names missing settings. A database startup failure requires checking the connection string, network access, and table creation permissions.
- PDF indexing failures can come from an unreadable PDF, unavailable embedding service, or mismatched Pinecone index configuration.
- Groq and stock HTTP requests have configured timeouts. Provider availability, access limits, and usage quotas can still interrupt a response.
