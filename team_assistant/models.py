from dataclasses import dataclass
from datetime import datetime


@dataclass(slots=True)
class ChatMessageRecord:
    message_id: int
    user_id: int
    user_name: str
    text: str
    date: datetime
    chat_id: int

    def to_document_content(self) -> str:
        timestamp = self.date.strftime("%Y-%m-%d %H:%M:%S")
        return f"[{timestamp}] {self.user_name}: {self.text}"

    def to_metadata(
        self,
        session_id: str,
        *,
        doc_type: str = "message",
    ) -> dict[str, str | int]:
        return {
            "chat_id": str(self.chat_id),
            "session_id": session_id,
            "message_id": self.message_id,
            "user_id": self.user_id,
            "user_name": self.user_name,
            "timestamp": self.date.isoformat(),
            "doc_type": doc_type,
        }


@dataclass(slots=True)
class ListeningSession:
    chat_id: int
    session_id: str
    started_at: datetime
    messages: list[ChatMessageRecord]

    def append(self, message: ChatMessageRecord) -> None:
        self.messages.append(message)

    def transcript(self) -> str:
        return "\n".join(message.to_document_content() for message in self.messages)
