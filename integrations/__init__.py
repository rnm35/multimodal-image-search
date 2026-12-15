"""Framework adapters: the image search API as a LangChain retriever
(`integrations.langchain_retriever`) and a LlamaIndex retriever
(`integrations.llamaindex_retriever`). Both are thin wrappers over `SearchClient`, which
calls the HTTP API, so they need no model weights and work against the deployed service.
Install with `uv sync --group integrations`."""
