from datasets import load_dataset
from haystack import Document, Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.components.writers import DocumentWriter
from haystack.dataclasses import ChatMessage
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.utils import Secret

from beginner.config import (
    HF_API_TOKEN,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_CHAT_MODEL,
    OPENAI_EMBEDDING_MODEL,
)

QUERY = "Who was Pliny the Elder?"


def _document_embedder() -> OpenAIDocumentEmbedder:
    # Эмбеддер документов через OpenAI API
    return OpenAIDocumentEmbedder(
        api_key=Secret.from_token(OPENAI_API_KEY),
        api_base_url=OPENAI_BASE_URL,
        model=OPENAI_EMBEDDING_MODEL,
    )


def _text_embedder() -> OpenAITextEmbedder:
    # Эмбеддер запросов через OpenAI API
    return OpenAITextEmbedder(
        api_key=Secret.from_token(OPENAI_API_KEY),
        api_base_url=OPENAI_BASE_URL,
        model=OPENAI_EMBEDDING_MODEL,
    )


def run() -> None:
    # Загрузка датасета о семи чудесах света с Hugging Face Hub
    dataset = load_dataset(
        "bilgeyucel/seven-wonders",
        split="train",
        token=HF_API_TOKEN,
    )
    documents = [Document(content=doc["content"], meta=doc["meta"]) for doc in dataset]

    # Хранилище с косинусной метрикой — подходит для OpenAI-эмбеддингов
    document_store = InMemoryDocumentStore(embedding_similarity_function="cosine")

    # Индексирующий пайплайн: документы → эмбеддинги → store
    indexing_pipeline = Pipeline()
    indexing_pipeline.add_component(instance=_document_embedder(), name="embedder")
    indexing_pipeline.add_component(
        instance=DocumentWriter(document_store=document_store),
        name="writer",
    )
    indexing_pipeline.connect("embedder.documents", "writer.documents")
    indexing_pipeline.run({"embedder": {"documents": documents}})

    # Шаблон промпта: контекст из найденных документов + вопрос
    template = [
        ChatMessage.from_user(
            """
Answer the question based on the context below. Be concise.

Context:
{% for document in documents %}
    {{ document.content }}
{% endfor %}

Question: {{ question }}
Answer:
"""
        )
    ]

    # QA-пайплайн: запрос → поиск → промпт → ответ LLM (вместо extractive reader)
    qa_pipeline = Pipeline()
    qa_pipeline.add_component("embedder", _text_embedder())
    qa_pipeline.add_component(
        "retriever",
        InMemoryEmbeddingRetriever(document_store=document_store, top_k=3),
    )
    qa_pipeline.add_component(
        "prompt_builder",
        ChatPromptBuilder(template=template, required_variables=["question"]),
    )
    qa_pipeline.add_component(
        "llm",
        OpenAIChatGenerator(
            api_key=Secret.from_token(OPENAI_API_KEY),
            api_base_url=OPENAI_BASE_URL,
            model=OPENAI_CHAT_MODEL,
        ),
    )

    # Связи между компонентами
    qa_pipeline.connect("embedder.embedding", "retriever.query_embedding")
    qa_pipeline.connect("retriever", "prompt_builder")
    qa_pipeline.connect("prompt_builder.prompt", "llm.messages")

    result = qa_pipeline.run(
        data={
            "embedder": {"text": QUERY},
            "prompt_builder": {"question": QUERY},
        }
    )

    print(f"Query: {QUERY}\n")
    print(f"Answer: {result['llm']['replies'][0].text}")
