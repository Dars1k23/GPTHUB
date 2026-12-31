# Сервер GPTHUB

Рабочая директория для команд Python — `backend/`. Пакет приложения называется `gpthub`.
Сборка контейнера копирует только пакет и файл зависимостей.

## Как устроен запрос

```mermaid
flowchart TD
    W["Open WebUI · аккаунт, профиль, вложения"] --> A["api/app.py · HTTP и жизненный цикл"]
    A --> I["api/auth.py · личность пользователя"]
    I --> C["chat/messages.py · разбор истории"]
    C --> D{"Подтверждение записи?"}
    D -->|Да| S["api/responses.py · ответ или SSE"]
    D -->|Нет| U["chat/user_indexes.py · индекс аккаунта"]
    U --> P["chat/retrieval_policy.py · нужен ли поиск"]
    P -->|Да| R["rag/engine.py · поиск и фрагменты"]
    P -->|Нет| H["chat/context_pipeline.py"]
    R --> F["chat/context_adapter.py"]
    F --> H
    C -->|История и данные| H
    H --> K["chat/context_assembler.py · бюджет и отбор"]
    K --> O["llm/ollama.py · готовые сообщения"]
    O --> S
```

Схема показывает роли модулей. Сейчас `api/app.py` управляет ходом, вызывает Ollama по HTTP и передаёт поток клиенту. `llm/ollama.py` собирает запрос модели. В консоли этот же модуль выполняет и генерацию.

## Карта кода

| Внутри gpthub | Что менять здесь |
|---|---|
| [api](gpthub/api/) | HTTP, проверка JWT, ответы OpenAI и SSE. Новая точка входа для Uvicorn — `gpthub.api.app:app` |
| [chat](gpthub/chat/) | История, решение о поиске, индексы аккаунтов, регулятор контекста и общий бюджет |
| [rag/engine.py](gpthub/rag/engine.py) | `index_file`, `retrieve`, `search`, публикация и удаление версий |
| [rag/factory.py](gpthub/rag/factory.py) | Сборка движка и его параметры для сервера и консоли |
| [rag/ingestion](gpthub/rag/ingestion/) | Загрузка, чанкинг и добавление названия или раздела в представление для поиска |
| [rag/retrieval](gpthub/rag/retrieval/) | Dense или BM25, токенизация, объединение выдачи, опциональный реранкер и тип результата |
| [rag/storage](gpthub/rag/storage/) | Qdrant, SQLite-каталог, словарь BM25 и очистка старых файлов |
| [rag/context_builder.py](gpthub/rag/context_builder.py) | Слияние фрагментов, раскрытие родителей, лимит документов и ссылки S1… |
| [embeddings](gpthub/embeddings/) | Модель векторизации и кеш. Повторно использовать для долгосрочной памяти |
| [llm](gpthub/llm/) | Запросы к генеративной модели |
| [observability](gpthub/observability/) | Журнал `RequestLog`. События JSON связаны через request_id |
| [memory](gpthub/memory/) | Движок памяти с версиями, отдельными источниками, поиском и подтверждением конфликтов |
| [tools](gpthub/tools/), [agents](gpthub/agents/) | Зарезервированные пакеты. Реализация предстоит |
| [cli.py](gpthub/cli.py) | Локальный чат с каталогом документов |

Параметр GPTHUB_MEMORY_BACKEND в корневом .env должен совпадать у rag и open-webui. По умолчанию используется legacy. Режим session предназначен для проверки в одном процессе. Явные записи сохраняются только до перезапуска, команды «Покажи память» и «Забудь ID» относятся к этому процессу. Режим off отключает профиль GPTHUB. Перенос старых записей не выполняется.

В режиме legacy профиль хранится в Open WebUI. Его адаптеры находятся в [integrations/openwebui/gpthub](../integrations/openwebui/gpthub/). Внутри контейнера это пакет `open_webui.gpthub`. В нём `identity.py` обрабатывает пользователя и вложения, `profile_memory.py` читает и сохраняет факты, `profile_facts.py` содержит правила извлечения.

## Локальная работа

Используйте окружение с установленными зависимостями из [requirements.txt](requirements.txt). Для новой установки сверяйтесь с [Dockerfile](Dockerfile), в нём задана отдельная CPU-сборка PyTorch для Linux. Существующее окружение исследовательского проекта подходит для приведённых ниже автоматических тестов. Для работы серверной части дополнительно нужны PyJWT, psycopg, параметры подключения и секреты Compose.

```bash
python -m unittest discover -s tests -t .
python -m unittest tests.chat.test_chat_context
python -m gpthub.cli --help
```

Для локального поиска передайте свой каталог документов через `python -m gpthub.cli --data /path/to/documents`. По умолчанию CLI читает `backend/corpus/`. Для генерации нужна доступная Ollama. Для изолированного эксперимента оставьте серверные переменные подключения к Qdrant незаданными.

- [tests](tests/) содержит автоматические тесты. Две проверки размеченного корпуса пропускаются при отсутствии данных.
- [checks](checks/) содержит прежние ручные сценарии. Например, `python -m checks.bm25`. Часть сценариев ожидает локальные файлы в `data/` или загружает модели.
- [benchmarks](benchmarks/) содержит код измерений. По умолчанию данные ищутся в `benchmarks/data/`. Переменная `GPTHUB_BENCHMARK_DIR` указывает на каталог с `corpus/`, `queries.json`, `contrastive_queries.json` и `router_exact_queries.json`. Для проверки существующего набора можно указать внешний каталог только на время команды.

```bash
GPTHUB_BENCHMARK_DIR="$HOME/rag-engine/obsidian_benchmark_v4" python -m unittest discover -s tests -t .
```

## Перенос с rag-engine-v1.1

| Раньше | Сейчас |
|---|---|
| serve.py | gpthub/api/app.py, auth.py, responses.py |
| chat.py | gpthub/cli.py |
| src/chat_context.py, chat_messages.py, user_indexes.py | gpthub/chat/retrieval_policy.py, messages.py, user_indexes.py |
| src/rag_engine.py, runtime.py | gpthub/rag/engine.py, factory.py |
| src/contextual_indexing.py | gpthub/rag/ingestion/representation.py |
| src/query_router.py, retrieval_fusion.py | gpthub/rag/retrieval/router.py, fusion.py |
| src/vector_store.py, index_state.py | gpthub/rag/storage/qdrant.py, catalog.py |
| src/embeddings.py, embedding_cache.py | gpthub/embeddings/model.py, cache.py |
| src/generator.py, request_log.py | gpthub/llm/ollama.py, observability/request_log.py |
| openwebui/ и init-db.sql | ../integrations/openwebui/ и ../infra/postgres/init-rag.sql |

Имя сервиса `rag`, профиль Compose `rag`, модель `gpthub-rag`, идентификаторы БД и индексов сохранены. Действующая переменная `RAG_CORPUS` или старый путь по умолчанию продолжают указывать на прежние документы. Новая установка может явно задать `RAG_CORPUS=./storage/corpus` в корневом `.env`. Перед сменой каталога на работающем сервере проверьте наличие данных. Образы backend и Open WebUI потребуется пересобрать вместе из корня репозитория.

Очередь следующего этапа описана в [плане правок](../docs/before-memory.md).
