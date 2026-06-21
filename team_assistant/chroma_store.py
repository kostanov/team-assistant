from typing import Any

import chromadb
from haystack_integrations.document_stores.chroma import ChromaDocumentStore

from team_assistant.config import (
    CHROMA_API_KEY,
    CHROMA_COLLECTION,
    CHROMA_DATABASE,
    CHROMA_HOST,
    CHROMA_PERSIST_DIRECTORY,
    CHROMA_PORT,
    CHROMA_SSL,
    CHROMA_TENANT,
)


class CloudChromaDocumentStore(ChromaDocumentStore):
    """ChromaDocumentStore с подключением к Chroma Cloud."""

    def __init__(
        self,
        *,
        tenant: str,
        database: str,
        api_key: str,
        **kwargs: Any,
    ) -> None:
        self._cloud_tenant = tenant
        self._cloud_database = database
        self._cloud_api_key = api_key
        super().__init__(**kwargs)

    def _ensure_initialized(self) -> None:
        if self._collection:
            return

        client = chromadb.CloudClient(
            tenant=self._cloud_tenant,
            database=self._cloud_database,
            api_key=self._cloud_api_key,
        )
        self._client = client
        self._metadata = self._metadata or {}
        if "hnsw:space" not in self._metadata:
            self._metadata["hnsw:space"] = self._distance_function

        existing_collection_names = [
            collection.name for collection in client.list_collections()
        ]
        if self._collection_name in existing_collection_names:
            self._collection = client.get_collection(
                self._collection_name,
                embedding_function=self._embedding_func,
            )
            if self._metadata != self._collection.metadata:
                pass
        else:
            self._collection = client.create_collection(
                name=self._collection_name,
                metadata=self._metadata,
                embedding_function=self._embedding_func,
            )


def create_document_store() -> ChromaDocumentStore:
    common_kwargs: dict[str, Any] = {
        "collection_name": CHROMA_COLLECTION,
        "distance_function": "cosine",
    }

    if CHROMA_API_KEY and CHROMA_TENANT:
        return CloudChromaDocumentStore(
            tenant=CHROMA_TENANT,
            database=CHROMA_DATABASE,
            api_key=CHROMA_API_KEY,
            **common_kwargs,
        )

    if CHROMA_HOST and CHROMA_PORT is not None:
        client_settings = {"chroma_http_ssl": CHROMA_SSL} if CHROMA_SSL else None
        return ChromaDocumentStore(
            host=CHROMA_HOST,
            port=CHROMA_PORT,
            client_settings=client_settings,
            **common_kwargs,
        )

    return ChromaDocumentStore(
        persist_path=CHROMA_PERSIST_DIRECTORY,
        **common_kwargs,
    )
