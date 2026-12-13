"""PDF extraction, indexing, and retrieval within conversation namespaces."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_community.document_loaders import PyPDFLoader
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from meow.config import ConfigurationError, get_settings
from meow.models import get_embeddings


def get_vector_store(thread_id: str):
    settings = get_settings()
    missing = [
        name for name, value in (
            ("PINECONE_API_KEY", settings.pinecone_api_key),
            ("GEMINI_API_KEY", settings.gemini_api_key),
        ) if not value
    ]
    if missing:
        raise ConfigurationError("Add " + ", ".join(missing) + " to use PDF search.")
    return PineconeVectorStore(
        index_name=settings.pinecone_index_name,
        embedding=get_embeddings(),
        pinecone_api_key=settings.pinecone_api_key,
        namespace=f"{thread_id}-gemini2",
    )


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: str | None = None) -> dict:
    if not file_bytes:
        raise ValueError("The uploaded PDF is empty.")
    if not thread_id:
        raise ValueError("A conversation is required to index a PDF.")
    with TemporaryDirectory(prefix="meow-") as directory:
        path = Path(directory) / "document.pdf"
        path.write_bytes(file_bytes)
        docs = PyPDFLoader(str(path)).load()
        for doc in docs:
            doc.metadata["source"] = filename or "document.pdf"
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        ).split_documents(docs)
        if not chunks:
            raise ValueError("This PDF has no extractable text. Try a text-based PDF.")
        # Stable IDs let a retry overwrite any chunks already uploaded.
        digest = hashlib.sha256(file_bytes).hexdigest()
        ids = [f"{digest}-{index}" for index in range(len(chunks))]
        get_vector_store(thread_id).add_documents(chunks, ids=ids)
    return {
        "filename": filename or "document.pdf",
        "documents": len(docs),
        "chunks": len(chunks),
    }


def retrieve_documents(query: str, thread_id: str) -> dict:
    docs = get_vector_store(thread_id).similarity_search(query, k=4)
    if not docs:
        return {"error": "No documents found. Ask the user to upload a PDF."}
    return {
        "query": query,
        "context": [doc.page_content for doc in docs],
        "metadata": [doc.metadata for doc in docs],
    }
