# voice-notes

Скрипт берёт записанные разговоры с преподавателем (аудиофайлы в текущей директории), соединяет их, распознаёт речь через **Groq API** и формирует:

- `transcript.md` — слитная расшифровка всего диалога;
- `summary.md` — краткая суммаризация;
- `topics.md` — разбивка диалога по темам.

Суммаризация и разбиение на темы делаются моделью **Gemini** через OpenAI-совместимый endpoint Google.

## Архитектура

```
voice_notes/
├── cli.py                  # CLI и сборка зависимостей
├── config.py               # Загрузка конфигурации из .env / окружения
├── models.py               # Доменные модели (Topic, Summary)
├── interfaces.py           # Абстрактные интерфейсы (SOLID)
├── application.py          # Сервисы-приложения (use cases)
├── utils.py                # Утилиты
├── audio/                  # Обработка аудио
│   └── ffmpeg_processor.py
├── transcription/          # Распознавание речи
│   └── groq_transcriber.py
├── summarization/          # Суммаризация и раскрытие тем
│   ├── gemini_summarizer.py
│   └── topic_expander.py
└── persistence/            # Работа с Markdown-файлами
    └── markdown_repository.py
```

## Установка

```bash
uv sync
```

Требуется `ffmpeg` (для объединения и нарезки аудио):

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg
```

## Настройка

Задайте ключи через файл `.env` в корне проекта:

```bash
cp .env.example .env
# отредактируйте .env
```

Пример `.env`:

```bash
GROQ_API_KEY=gsk_...
GOOGLE_API_KEY=AIza...
# GROQ_MODEL=whisper-large-v3
# GEMINI_MODEL=gemini-2.0-flash
```

## Запуск

```bash
uv run python -m voice_notes
```

Или через установленный скрипт:

```bash
uv run voice-notes
```

Результат появится в текущей директории: `transcript.md`, `summary.md`, `topics.md`.

### Полезные флаги

```bash
# Указать другую папку с аудио и папку для результатов
uv run python -m voice_notes -i ./recordings -o ./notes

# Только транскрибировать аудио в transcript.md (не требуется GOOGLE_API_KEY)
uv run python -m voice_notes --transcribe-only

# Только суммаризировать существующий transcript.md (не требуется GROQ_API_KEY)
uv run python -m voice_notes --summarize-only

# Список тем из уже созданного topics.md
uv run python -m voice_notes --list-topics

# Подробный отчёт по конкретной теме (берёт transcript.md)
uv run python -m voice_notes --expand-topic "Свобода воли"

# Можно передавать тему с номером из --list-topics
uv run python -m voice_notes --expand-topic "3. Подготовка к курсу философии"

# Язык аудио (по умолчанию ru)
uv run python -m voice_notes --language ru
```

## Поддерживаемые форматы

`.ogg`, `.mp3`, `.wav`, `.m4a`, `.flac`, `.webm`, `.mp4`, `.mpeg`, `.mpga`, `.oga`
