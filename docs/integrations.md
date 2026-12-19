# Integrations: LangChain, LlamaIndex and MCP

Using the search from other frameworks and AI clients. Part of the
[project documentation](../README.md#documentation).

## LangChain and LlamaIndex retrievers

[`integrations/`](../integrations) publishes the search API as a LangChain retriever and a
LlamaIndex retriever, so the index can be dropped into either framework's chains or query
engines. Both are thin wrappers over a small HTTP client for `/api/v1/search/text`. They
need no model weights and work against the deployed service (`uv sync --group
integrations`):

```python
from integrations.langchain_retriever import ImageSearchRetriever

retriever = ImageSearchRetriever(base_url="https://imagesearch.manrajsandhu.dev", k=5, colour="red")
docs = retriever.invoke("a red bus in London")
docs[0].page_content  # "Bicycle, Bus, Bus driver, Double-decker bus, ..."
docs[0].metadata["thumbnail_url"]  # "https://<cloudfront>/thumbs/654761.webp"
```

```python
from integrations.llamaindex_retriever import ImageSearchRetriever

nodes = ImageSearchRetriever("https://imagesearch.manrajsandhu.dev", k=5).retrieve(
    "a red bus in London"
)
nodes[0].score, nodes[0].node.image_url  # an ImageNode, for multimodal query engines
```

Each result is one photo:

- **Text** is its caption, else its labels, which is what a text-only chain can read.
- **The thumbnail URL** is made absolute, for a multimodal model or a page.
- **Metadata** carries the id, score, labels, categories, colours and licence.
- **Options:** filters, hybrid search and query understanding pass through; API errors are
  raised with their code.

The tests run both retrievers against the real API app and check they return the same photos,
in the same order, as the search service.

**Why the rest of the project calls the Anthropic SDK directly** instead of going through
either framework: the agent and the Q&A each run a handful of calls in one request, and what
matters there is control. That means:

- checking the spend cap before every call;
- prompt caching on the system prompt;
- strict tool schemas and structured outputs;
- a plain fallback on any failure;
- exact token and cost accounting per call.

Each of those is a line or two against the SDK and a layer to work around in a framework. The
retrievers are the other direction: they let a framework user call this search engine without
knowing its API.

## MCP server

[`integrations/mcp_server.py`](../integrations/mcp_server.py) exposes the search to MCP clients
such as Claude Desktop and Claude Code. Like the retrievers, it is a thin adapter over the
public HTTP API: it holds no data, model or API key, and every tool is marked read-only.

| Scope | Tools | Why it is separate |
|---|---|---|
| `search` | `search_photos`, `get_photo` | Free to run |
| `ask` | `ask_collection` | Makes the API call Claude, within the site's daily spend cap |

```bash
uv sync --group integrations
uv run python -m integrations.mcp_server stdio --scopes search,ask      # a local client
uv run python -m integrations.mcp_server new-token --client laptop --scopes search
uv run python -m integrations.mcp_server http --tokens tokens.json      # bearer tokens
```

- **Over stdio** a local client starts the server, and the scopes are fixed when it starts.
- **Over HTTP** every request needs a bearer token, and each call is checked against its
  token's scopes. Tokens are stored only as SHA-256 hashes, and requests naming another host
  are refused (DNS rebinding protection).
- **Results** carry each photo's labels, an absolute thumbnail URL and its credit, and
  `ask_collection` returns the claims with the photo ids each one cites.

The tests connect through the SDK's in-memory client to the real API app. They check the tools
listed for each scope, results matching the search service, errors returned as tool errors,
token checks, and the HTTP transport's refusals. Run as a subprocess over stdio, as Claude
Desktop runs it, it searched the live site, and against a local server with Claude on it
answered a question with three cited claims.
