# Team Assistant

Telegram-бот для командных чатов: записывает обсуждения, сохраняет контекст в векторную базу Chroma через Haystack-пайплайны и помогает находить ответы в истории переписки с помощью OpenAI.

## Что сделано

- Telegram-бот на **aiogram 3** для групповых чатов
- Запись сообщений с метаданными автора (имя, id, время, chat_id, session_id)
- Индексация контекста в **ChromaDB** через **Haystack**-пайплайны
- Эмбеддинги и генерация текста через **OpenAI API** с поддержкой proxy (`OPENAI_BASE_URL`)
- Команды управления записью и RAG-запросы по накопленному контексту
- Автоматическое резюме сессии: позиции участников, мнение бота, принятые решения
- Поддержка локального Chroma, удалённого сервера и Chroma Cloud
- Опциональная работа через эмулятор Telegram Bot API

## Команды бота

| Команда | Описание |
|---------|----------|
| `/audi` | Начать запись сообщений в чате |
| `/surdus` | Остановить запись, сохранить контекст и выдать итоговое резюме |
| `/adiutor <вопрос>` | Найти ответ в истории чата с указанием, кто и когда что говорил |

## Стек

- Python 3.14+, [uv](https://docs.astral.sh/uv/)
- [aiogram](https://docs.aiogram.dev/) — Telegram Bot API
- [Haystack](https://haystack.deepset.ai/) — пайплайны индексации и RAG
- [chroma-haystack](https://docs.haystack.deepset.ai/docs/chromadocumentstore) — интеграция с ChromaDB
- [OpenAI API](https://platform.openai.com/) — эмбеддинги и LLM (через proxyapi.ru)

## Структура проекта

```
team-assistant/
├── main.py                  # Точка входа
├── team_assistant/
│   ├── bot.py               # aiogram-бот, команды и middleware
│   ├── config.py            # Загрузка настроек из .env
│   ├── chroma_store.py      # Фабрика ChromaDocumentStore (local / remote / cloud)
│   ├── pipelines.py         # Haystack-пайплайны: индексация, RAG, резюме
│   └── models.py            # Модели сообщений и сессий записи
├── examples/                # Примеры Haystack-пайплайнов
├── screenshots/             # Скриншоты работы бота
├── .env.example             # Шаблон переменных окружения
├── justfile                 # Команды run / lint / fix / format
└── pyproject.toml
```

## Особенности

### Haystack-пайплайны

- **Индексация** — `OpenAIDocumentEmbedder` → `DocumentWriter` → Chroma
- **RAG** — `OpenAITextEmbedder` → `ChromaEmbeddingRetriever` → `ChatPromptBuilder` → `OpenAIChatGenerator`
- **Резюме сессии** — отдельный вызов LLM с анализом споров и решений

Каждое сообщение сохраняется с метаданными: автор, время, chat_id, session_id. При остановке записи в Chroma дополнительно индексируется документ с полным транскриптом и итоговым резюме.

### ChromaDB

Режим подключения выбирается автоматически по переменным окружения:

| Режим | Условие |
|-------|---------|
| Локальный | по умолчанию, данные в `CHROMA_PERSIST_DIRECTORY` |
| Удалённый сервер | заданы `CHROMA_HOST` и `CHROMA_PORT` |
| Chroma Cloud | заданы `CHROMA_API_KEY` и `CHROMA_TENANT` |

### Эмулятор Telegram

Если задан `BOT_BASE_URL`, бот подключается к локальному Bot API вместо `api.telegram.org`. При необходимости можно указать отдельный `BOT_BASE_FILE_URL` для загрузки файлов.

## Скриншоты

### Запуск записи (`/audi`)

![Запуск записи](screenshots/01.png)

Пользователь отправляет `/audi`, бот начинает записывать все последующие сообщения до команды `/surdus`.

### Остановка и резюме (`/surdus`)

![Остановка записи](screenshots/02.png)

После `/surdus` бот сохраняет контекст и формирует краткое резюме обсуждения.

### Анализ спора и решения

![Анализ спора](screenshots/03.png)

Резюме включает позиции участников, мнение бота и принятое решение с планом следующих шагов.

### Вопрос к ассистенту (`/adiutor`)

![Команда adiutor](screenshots/04.png)

![Ответ adiutor](screenshots/05.png)

Команда `/adiutor` ищет ответ в накопленном контексте чата и ссылается на конкретных участников и их высказывания.

## Установка

Требуется [uv](https://docs.astral.sh/uv/getting-started/installation/) и Python 3.14+.

```bash
git clone <repo-url>
cd team-assistant
uv sync
```

## Настройка

Скопируйте шаблон и заполните значения:

```bash
cp .env.example .env
```

### Обязательные переменные

| Переменная | Описание |
|------------|----------|
| `OPENAI_API_KEY` | API-ключ OpenAI |
| `OPENAI_BASE_URL` | Base URL API (например, `https://api.proxyapi.ru/openai/v1`) |
| `BOT_TOKEN` | Токен Telegram-бота от [@BotFather](https://t.me/BotFather) |

### OpenAI

| Переменная | По умолчанию | Описание |
|------------|--------------|----------|
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Модель для генерации и резюме |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Модель для эмбеддингов |

### ChromaDB

| Переменная | По умолчанию | Описание |
|------------|--------------|----------|
| `CHROMA_COLLECTION` | `team_assistant` | Имя коллекции |
| `CHROMA_PERSIST_DIRECTORY` | `./data/chroma` | Путь для локального хранения |
| `CHROMA_HOST` | — | Хост удалённого Chroma |
| `CHROMA_PORT` | — | Порт удалённого Chroma |
| `CHROMA_SSL` | `false` | SSL для удалённого Chroma |
| `CHROMA_API_KEY` | — | API-ключ Chroma Cloud |
| `CHROMA_TENANT` | — | Tenant Chroma Cloud |
| `CHROMA_DATABASE` | `default_database` | База Chroma Cloud |

### Telegram emulator (опционально)

| Переменная | Описание |
|------------|----------|
| `BOT_BASE_URL` | URL локального Bot API |
| `BOT_BASE_FILE_URL` | URL для файлов (если отличается от `BOT_BASE_URL`) |

## Запуск

```bash
just run
```

Или напрямую:

```bash
uv run python main.py
```

Бота нужно добавить в групповой чат и выдать права на чтение сообщений.

## Разработка

```bash
just          # список команд
just lint     # проверка ruff
just fix      # автоисправление
just format   # форматирование
```
