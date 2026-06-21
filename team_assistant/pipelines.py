from haystack import Document, Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.components.writers import DocumentWriter
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret
from haystack_integrations.components.retrievers.chroma import ChromaEmbeddingRetriever
from haystack_integrations.document_stores.chroma import ChromaDocumentStore

from team_assistant.config import (
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_CHAT_MODEL,
    OPENAI_EMBEDDING_MODEL,
)
from team_assistant.models import ChatMessageRecord


class AssistantPipelines:
    def __init__(self, document_store: ChromaDocumentStore) -> None:
        self.document_store = document_store
        self._indexing_pipeline = self._build_indexing_pipeline()
        self._qa_pipeline = self._build_qa_pipeline()
        self._summary_generator = OpenAIChatGenerator(
            api_key=Secret.from_token(OPENAI_API_KEY),
            api_base_url=OPENAI_BASE_URL,
            model=OPENAI_CHAT_MODEL,
        )

    def _document_embedder(self) -> OpenAIDocumentEmbedder:
        return OpenAIDocumentEmbedder(
            api_key=Secret.from_token(OPENAI_API_KEY),
            api_base_url=OPENAI_BASE_URL,
            model=OPENAI_EMBEDDING_MODEL,
        )

    def _text_embedder(self) -> OpenAITextEmbedder:
        return OpenAITextEmbedder(
            api_key=Secret.from_token(OPENAI_API_KEY),
            api_base_url=OPENAI_BASE_URL,
            model=OPENAI_EMBEDDING_MODEL,
        )

    def _build_indexing_pipeline(self) -> Pipeline:
        pipeline = Pipeline()
        pipeline.add_component("embedder", self._document_embedder())
        pipeline.add_component(
            "writer",
            DocumentWriter(document_store=self.document_store),
        )
        pipeline.connect("embedder.documents", "writer.documents")
        return pipeline

    def _build_qa_pipeline(self) -> Pipeline:
        template = [
            ChatMessage.from_user(
                """
Ты — помощник команды. Ответь на вопрос, опираясь только на контекст ниже.
Если в контексте есть спорные моменты, укажи позиции участников и свою рекомендацию.
Если в контексте есть принятое решение, кратко сформулируй итог.
Обязательно ссылайся на автора и время, когда это возможно.

Контекст:
{% for document in documents %}
- {{ document.content }}
{% endfor %}

Вопрос: {{ question }}
Ответ:
"""
            )
        ]

        pipeline = Pipeline()
        pipeline.add_component("embedder", self._text_embedder())
        pipeline.add_component(
            "retriever",
            ChromaEmbeddingRetriever(document_store=self.document_store, top_k=8),
        )
        pipeline.add_component(
            "prompt_builder",
            ChatPromptBuilder(template=template, required_variables=["question"]),
        )
        pipeline.add_component(
            "llm",
            OpenAIChatGenerator(
                api_key=Secret.from_token(OPENAI_API_KEY),
                api_base_url=OPENAI_BASE_URL,
                model=OPENAI_CHAT_MODEL,
            ),
        )

        pipeline.connect("embedder.embedding", "retriever.query_embedding")
        pipeline.connect("retriever", "prompt_builder")
        pipeline.connect("prompt_builder.prompt", "llm.messages")
        return pipeline

    def index_messages(
        self,
        messages: list[ChatMessageRecord],
        session_id: str,
        *,
        doc_type: str = "message",
    ) -> None:
        if not messages:
            return

        documents = [
            Document(
                content=message.to_document_content(),
                meta=message.to_metadata(session_id, doc_type=doc_type),
            )
            for message in messages
        ]
        self._indexing_pipeline.run({"embedder": {"documents": documents}})

    def index_summary(
        self,
        chat_id: int,
        session_id: str,
        transcript: str,
        summary: str,
    ) -> None:
        content = (
            f"Сессия {session_id}\n\n"
            f"Полный диалог:\n{transcript}\n\n"
            f"Итоговое резюме:\n{summary}"
        )
        document = Document(
            content=content,
            meta={
                "chat_id": str(chat_id),
                "session_id": session_id,
                "doc_type": "session_summary",
                "user_name": "assistant",
            },
        )
        self._indexing_pipeline.run({"embedder": {"documents": [document]}})

    def ask(self, chat_id: int, question: str) -> str:
        filters = {"field": "chat_id", "operator": "==", "value": str(chat_id)}
        result = self._qa_pipeline.run(
            {
                "embedder": {"text": question},
                "prompt_builder": {"question": question},
                "retriever": {"filters": filters, "top_k": 8},
            }
        )
        return result["llm"]["replies"][0].text

    def summarize_session(self, transcript: str) -> str:
        messages = [
            ChatMessage.from_system(
                "Ты — помощник команды. Проанализируй обсуждение и подведи итог."
            ),
            ChatMessage.from_user(
                f"""
Проанализируй следующий диалог команды.

Если это был спор — кратко опиши позиции участников и дай своё мнение с аргументами.
Если это было обсуждение решения — сформулируй принятое решение и следующие шаги.
Если обсуждение смешанное — выдели и спорные моменты, и решения отдельно.

Диалог:
{transcript}
"""
            ),
        ]
        result = self._summary_generator.run(messages=messages)
        return result["replies"][0].text
