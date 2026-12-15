"""The image search API as a LlamaIndex retriever.

    from integrations.llamaindex_retriever import ImageSearchRetriever

    retriever = ImageSearchRetriever(base_url="https://<function-url>", k=5)
    nodes = retriever.retrieve("a dog on a beach at sunset")
    nodes[0].score, nodes[0].node.image_url

Each result is an ImageNode (text: caption, else labels; image_url: the thumbnail) with the
search score, so it plugs into LlamaIndex query engines and multimodal LLMs.
"""

from __future__ import annotations

from typing import Any

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import ImageNode, NodeWithScore, QueryBundle

from .client import HttpGetter, SearchClient


class ImageSearchRetriever(BaseRetriever):
    def __init__(
        self,
        base_url: str,
        k: int = 10,
        colour: str | None = None,
        category: str | None = None,
        hybrid: bool = False,
        understand: bool = False,
        http_client: HttpGetter | None = None,
        **kwargs: Any,
    ) -> None:
        if not 1 <= k <= 100:
            raise ValueError("k must be 1 to 100")
        self._search = SearchClient(base_url, client=http_client)
        self._options: dict[str, Any] = {
            "k": k,
            "colour": colour,
            "category": category,
            "hybrid": hybrid,
            "understand": understand,
        }
        super().__init__(**kwargs)  # pyright: ignore[reportUnknownMemberType]

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        photos = self._search.search(query_bundle.query_str, **self._options)
        return [
            NodeWithScore(
                node=ImageNode(
                    id_=str(p.id),
                    text=p.text,
                    image_url=p.thumbnail_url,
                    image_mimetype="image/webp",
                    metadata=p.metadata,
                ),
                score=p.score,
            )
            for p in photos
        ]
