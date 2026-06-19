# voice-notes

Скрипт берёт записанные разговоры с преподавателем (аудиофайлы в текущей директории), соединяет их, распознаёт речь через **Groq API** и формирует:

- `transcript.md` — слитная расшифровка всего диалога;
- `summary.md` — краткая суммаризация;
- `topics.md` — разбивка диалога по темам.

Суммаризация и разбиение на темы делаются моделью **Gemini** через OpenAI-совместимый endpoint Google.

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

Задайте ключи через переменные окружения или файл `.env` в корне проекта:

```bash
export GROQ_API_KEY="gsk_..."
export GOOGLE_API_KEY="AI..."
```

Или скопируйте пример и подставьте реальные ключи:

```bash
cp .env.example .env
# отредактируйте .env
```

При желании можно переопределить модели:

```bash
export GROQ_MODEL="whisper-large-v3"      # или whisper-large-v3-turbo
export GEMINI_MODEL="gemini-2.0-flash"    # или gemini-2.5-flash
```

## Запуск

```bash
uv run python main.py
```

Результат появится в текущей директории: `transcript.md`, `summary.md`, `topics.md`.

### Полезные флаги

```bash
# Указать другую папку с аудио и папку для результатов
uv run python main.py -i ./recordings -o ./notes

# Только транскрибировать аудио в transcript.md (не требуется GOOGLE_API_KEY)
uv run python main.py --transcribe-only

# Только суммаризировать существующий transcript.md (не требуется GROQ_API_KEY)
uv run python main.py --summarize-only

# Список тем из уже созданного topics.md
uv run python main.py --list-topics

# Подробный отчёт по конкретной теме (берёт transcript.md)
uv run python main.py --expand-topic "Свобода воли"

# Язык аудио (по умолчанию ru)
uv run python main.py --language ru
```

## Поддерживаемые форматы

`.ogg`, `.mp3`, `.wav`, `.m4a`, `.flac`, `.webm`, `.mp4`, `.mpeg`, `.mpga`, `.oga`
