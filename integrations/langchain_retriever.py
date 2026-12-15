"""The image search API as a LangChain retriever.

    from integrations.langchain_retriever import ImageSearchRetriever

    retriever = ImageSearchRetriever(base_url="https://<function-url>", k=5)
    docs = retriever.invoke("a dog on a beach at sunset")
    docs[0].page_content              # "Dog, Beach, Sky, ..." (caption, else labels)
    docs[0].metadata["thumbnail_url"]  # the photo, for a multimodal model or a page

Each Document is one photo: its text is what a text-only chain can read, and its metadata
carries the id, score, thumbnail URL, labels, categories, colours and licence.
"""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field, PrivateAttr

from .client import SearchClient


class ImageSearchRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    base_url: str
    k: int = Field(default=10, ge=1, le=100)
    colour: str | None = None
    category: str | None = None
    hybrid: bool = False
    understand: bool = False  # let the API rewrite the query with Claude, where enabled
    http_client: Any = None  # an httpx.Client to reuse (or a test client)
    _search: SearchClient = PrivateAttr()

    def model_post_init(self, context: Any, /) -> None:
        self._search = SearchClient(self.base_url, client=self.http_client)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        photos = self._search.search(
            query,
            k=self.k,
            colour=self.colour,
            category=self.category,
            hybrid=self.hybrid,
            understand=self.understand,
        )
        return [Document(id=str(p.id), page_content=p.text, metadata=p.metadata) for p in photos]
