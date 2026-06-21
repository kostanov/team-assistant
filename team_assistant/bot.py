import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from aiogram import BaseMiddleware, Bot, Dispatcher, F, Router
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer
from aiogram.filters import Command, CommandObject
from aiogram.types import Message, TelegramObject

from team_assistant.chroma_store import create_document_store
from team_assistant.config import BOT_BASE_FILE_URL, BOT_BASE_URL, BOT_TOKEN
from team_assistant.models import ChatMessageRecord, ListeningSession
from team_assistant.pipelines import AssistantPipelines

logger = logging.getLogger(__name__)

router = Router()
listening_sessions: dict[int, ListeningSession] = {}


class PipelinesMiddleware(BaseMiddleware):
    def __init__(self, pipelines: AssistantPipelines) -> None:
        self.pipelines = pipelines

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        data["pipelines"] = self.pipelines
        return await handler(event, data)


def _build_bot() -> Bot:
    if BOT_BASE_URL:
        if BOT_BASE_FILE_URL and BOT_BASE_FILE_URL != BOT_BASE_URL:
            api = TelegramAPIServer(
                base=f"{BOT_BASE_URL.rstrip('/')}/bot{{token}}/{{method}}",
                file=BOT_BASE_FILE_URL.rstrip("/"),
                is_local=True,
            )
        else:
            api = TelegramAPIServer.from_base(BOT_BASE_URL, is_local=True)
        session = AiohttpSession(api=api)
        return Bot(token=BOT_TOKEN, session=session)
    return Bot(token=BOT_TOKEN)


def _extract_message_record(message: Message) -> ChatMessageRecord | None:
    text = message.text or message.caption
    if not text or not message.from_user:
        return None

    user = message.from_user
    user_name = user.full_name or user.username or str(user.id)
    message_date = message.date or datetime.now(tz=UTC)

    return ChatMessageRecord(
        message_id=message.message_id,
        user_id=user.id,
        user_name=user_name,
        text=text.strip(),
        date=message_date,
        chat_id=message.chat.id,
    )


@router.message(Command("audi"))
async def start_listening(message: Message) -> None:
    chat_id = message.chat.id
    if chat_id in listening_sessions:
        await message.answer("Запись уже идёт. Отправьте /surdus, чтобы остановить.")
        return

    session_id = uuid4().hex
    listening_sessions[chat_id] = ListeningSession(
        chat_id=chat_id,
        session_id=session_id,
        started_at=datetime.now(tz=UTC),
        messages=[],
    )
    await message.answer(
        "Начал слушать чат. Все следующие сообщения будут записываться до /surdus."
    )


@router.message(Command("surdus"))
async def stop_listening(message: Message, pipelines: AssistantPipelines) -> None:
    chat_id = message.chat.id
    session = listening_sessions.pop(chat_id, None)
    if session is None:
        await message.answer("Запись не активна. Сначала отправьте /audi.")
        return

    if not session.messages:
        await message.answer("За сессию не было сообщений.")
        return

    await message.answer("Останавливаю запись, сохраняю контекст и готовлю резюме...")

    transcript = session.transcript()
    summary = pipelines.summarize_session(transcript)
    pipelines.index_summary(chat_id, session.session_id, transcript, summary)

    await message.answer(f"Итог обсуждения:\n\n{summary}")


@router.message(Command("adiutor"))
async def ask_assistant(
    message: Message,
    command: CommandObject,
    pipelines: AssistantPipelines,
) -> None:
    question = (command.args or "").strip()
    if not question:
        await message.answer("Использование: /adiutor <вопрос>")
        return

    await message.answer("Ищу ответ в контексте команды...")
    answer = pipelines.ask(message.chat.id, question)
    await message.answer(answer)


@router.message(F.text | F.caption)
async def capture_message(message: Message, pipelines: AssistantPipelines) -> None:
    if message.text and message.text.startswith("/"):
        return

    record = _extract_message_record(message)
    if record is None:
        return

    session = listening_sessions.get(message.chat.id)
    if session is None:
        return

    session.append(record)
    pipelines.index_messages([record], session.session_id)
    logger.info(
        "Recorded message from %s in chat %s",
        record.user_name,
        record.chat_id,
    )


async def run_bot() -> None:
    logging.basicConfig(level=logging.INFO)

    document_store = create_document_store()
    pipelines = AssistantPipelines(document_store)

    bot = _build_bot()
    dispatcher = Dispatcher()
    dispatcher.update.middleware(PipelinesMiddleware(pipelines))
    dispatcher.include_router(router)

    logger.info("Bot started")
    await dispatcher.start_polling(bot)
