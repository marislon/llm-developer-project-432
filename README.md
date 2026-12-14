# ИИ-генератор карточки товара

[![hexlet-check](https://github.com/marislon/llm-developer-project-432/actions/workflows/hexlet-check.yml/badge.svg)](https://github.com/marislon/llm-developer-project-432/actions)

Учебный проект [Хекслета — LLM-разработчик](https://ru.hexlet.io/programs/llm-developer).

Сервис принимает документы поставщиков (PDF, DOCX, XLSX), индексирует их и генерирует структурированный черновик карточки товара с характеристиками, преимуществами, SEO-описанием, списком недостающих данных, оценкой уверенности и ссылками на источники. Реализованы проверка результата критиком, повторная генерация, ручное согласование, учёт стоимости LLM и защита от инъекций и утечек персональных данных.

## Стек и архитектура

Python 3.12 (проверено на 3.12.10), FastAPI, Pydantic, OpenAI Agents SDK, PostgreSQL 16, pgvector, psycopg, Sentence Transformers, Temporal, Docker Compose, structlog, pytest. RabbitMQ и Celery сохранены для раннего варианта фоновой обработки текста.

```mermaid
flowchart TD
    A[Документ поставщика] --> B[FastAPI /documents]
    B --> C[Temporal DocumentWorkflow]
    C --> D[Парсинг, нормализация, чанкинг, эмбеддинги]
    D --> E[(PostgreSQL / pgvector)]
    F[FastAPI /workflows] --> G[Temporal DocumentCardWorkflow]
    E --> H[Гибридный поиск]
    G --> H
    H --> I[Guardrails контекста]
    I --> J[Генератор карточки]
    J --> K[Защита выхода и валидация]
    K --> L[Критик и проверка источников]
    L --> M{Решение}
    M -->|Повтор| J
    M -->|Одобрение или ручная проверка| N[Результат задания]
```

Основной сценарий сдачи — обработка документов через Temporal. Синхронный `/cards` и Celery `/jobs` принимают исходный текст, а не идентификаторы документов.

## Быстрый запуск (Windows PowerShell)

### 1. Предварительные требования

- Git, Python 3.12, uv, Docker Desktop с Docker Compose.
- Доступ к OpenAI-совместимому LLM API и действующий ключ. Пример настроен на Moonshot AI; модель и тарифы необходимо сверить с доступными в аккаунте.
- Доступ к модели [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m). При необходимости примите условия доступа на Hugging Face и выполните `hf auth login` после установки зависимостей.
- Свободные порты 5435, 5672, 15672, 7233, 8233, 8000.

Ориентир запуска — 15 минут при готовых инструментах, доступах и кэшах. Первичная загрузка образов, пакетов и модели может занять больше времени; чистый запуск ещё подлежит проверке.

### 2. Установка

```powershell
git clone https://github.com/marislon/llm-developer-project-432.git
cd llm-developer-project-432
uv venv --python 3.12
uv pip install -r requirements-dev.txt
uv pip check
Copy-Item .env.example .env
```

Отредактируйте `.env`: замените `your_api_key_here` на действующий ключ. Не публикуйте `.env` и токены доступа. Все дальнейшие команды выполняются из корня репозитория.

### 3. Конфигурация

| Переменная | Назначение |
|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY` | URL и ключ провайдера |
| `LLM_MODEL`, `LLM_CHEAP_MODEL` | Основная и вспомогательная модели |
| `LLM_DISABLE_THINKING`, `LLM_TEMPERATURE` | Параметры генерации |
| `LLM_PRICING` | JSON с тарифами USD за миллион входных и выходных токенов |
| `LLM_TIMEOUT_S`, `LLM_MAX_RETRIES` | Тайм-аут и максимум попыток вызова |
| `CONFIDENCE_THRESHOLD` | Порог уверенности |
| `PG_PORT`, `DATABASE_URL` | Порт Docker и строка подключения PostgreSQL |
| `RABBITMQ_URL` | Подключение RabbitMQ |
| `TEMPORAL_HOST`, `TEMPORAL_TASK_QUEUE` | Адрес и очередь Temporal |
| `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION`, `EMBEDDING_DEVICE`, `EMBEDDING_BATCH_SIZE` | Настройки эмбеддингов |
| `SEARCH_SIMILARITY_THRESHOLD` | Порог поиска |
| `SUSPICIOUS_CHUNK_LIMIT` | Порог подозрительных фрагментов |

Пример использует kimi-k3 для обеих ролей, температуру 0.6, отключённый thinking и эмбеддинги размерности 768 на CPU. При смене модели эмбеддингов необходимо учитывать размерность индекса и переиндексацию. Тарифы в шаблоне — настройки контрольного прогона, не гарантия актуальных цен провайдера.

### 4. Инфраструктура и миграции

```powershell
docker compose up -d
docker compose ps
```

Дождитесь состояния healthy у PostgreSQL, RabbitMQ и Temporal. Затем:

```powershell
uv run python -m scripts.migrate
```

Миграции из `db/migrations/` применяются по порядку, уже применённые версии пропускаются. Не требуется вручную выполнять `schema.sql`.

### 5. API и воркер

Терминал 1:

```powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Терминал 2:

```powershell
uv run python -m app.temporal_worker
```

Терминал 3:

```powershell
curl.exe -sS http://127.0.0.1:8000/health
curl.exe -sS http://127.0.0.1:8000/ready
```

Ожидаемые ответы: `{"status":"ok"}` и `{"status":"ready","vector":"active"}`. Readiness проверяет БД и расширение vector, но не гарантирует доступность LLM или воркера. Swagger UI: http://127.0.0.1:8000/docs. Temporal UI: http://localhost:8233.

## Использование

### Загрузка документа

В третьем терминале:

```powershell
$base = 'http://127.0.0.1:8000'
$doc = curl.exe -sS -F 'file=@data/blender_passport.pdf' "$base/documents" | ConvertFrom-Json
$docId = $doc.document_id
curl.exe -sS "$base/documents/$docId"
```

Повторяйте последний GET до `indexed` либо ошибки. Максимальный размер файла — 20 МиБ; повторная загрузка идентичного файла определяется по SHA-256 и возвращает существующий ID. Первая индексация может потребовать загрузки модели эмбеддингов.

### Генерация карточки

```powershell
$body = @{ document_ids = @($docId); product_hint = 'BLD-800' } | ConvertTo-Json -Compress
$job = Invoke-RestMethod -Method Post -Uri "$base/workflows" -ContentType 'application/json' -Body $body
$jobId = $job.id
curl.exe -sS "$base/workflows/$jobId"
```

Повторяйте GET до итогового состояния или `waiting_for_human`. Не отправляйте POST повторно для проверки статуса: это может запустить новую платную генерацию. Для повторной отправки одного и того же запроса можно использовать заголовок `Idempotency-Key` с неизменным ключом и телом.

```powershell
curl.exe -sS "$base/workflows/$jobId/result"
```

Результат доступен при `approved` или `waiting_for_human`, если карточка сохранена. Он содержит `title`, `description`, `characteristics`, `benefits`, `missing_fields`, `confidence`, `seo`, `sources`; ответ workflow также содержит `guard_report`, если он сформирован. Ссылки на документы представлены идентификаторами фрагментов (`fragment_id`).

При `waiting_for_human` сначала изучите карточку, ошибку и GuardReport. Только после проверки отправьте одно из решений:

```powershell
# Одобрить проверенную карточку:
curl.exe -sS -X POST "$base/workflows/$jobId/approve"
# ИЛИ отклонить:
curl.exe -sS -X POST "$base/workflows/$jobId/reject"
```

Одобрение заблокированного Guardrails задания запрещено. При отсутствии результата API возвращает 409.

## Безопасность и надёжность

- Маскирование PII в поисковых запросах, контексте, метаданных и выходных данных.
- Двухуровневая проверка инъекций: правила и LLM-проверка подозрительных фрагментов; исключение опасного контекста, fail-closed при ошибках проверки.
- GuardReport хранит сведения об исключениях, маскировании, проверках и блокировке в PostgreSQL.
- Pydantic проверяет структуру карточки. Валидация источников проверяет наличие ссылок, существование фрагментов в БД и принадлежность контексту. Это не является доказательством истинности каждого утверждения.
- Повтор вызова LLM при временных ошибках отделён от повторов Temporal activities и повторной генерации карточки (до трёх попыток в документном workflow). После исчерпания попыток возможна ручная проверка или ошибка.
- Логи содержат идентификаторы запроса и задания для диагностики. API предназначен для локального учебного запуска, не для открытого доступа в интернет.

## Учёт стоимости

В `llm_calls` сохраняются модель, входные и выходные токены, стоимость, длительность и идентификатор задания (при наличии). Стоимость рассчитывается по `LLM_PRICING`, а не по фактическому счёту провайдера.

```powershell
docker compose exec -T postgres psql -U card -d card -c "SELECT model, COUNT(*) AS calls, SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens, SUM(cost) AS total_cost_usd, SUM(duration_ms) AS total_duration_ms FROM llm_calls WHERE job_id = '$jobId' GROUP BY model;"
```

Суммарная длительность вызовов не равна полной длительности workflow. Повторные генерации увеличивают стоимость. В контрольном прогоне BLD-800 от 14.12.2026 получен `approved` с третьей попытки: 6 зарегистрированных вызовов, 16 264 токена, 0.087012 USD. Это единичный результат, не средняя стоимость набора.

## Тестирование и оценка качества

```powershell
uv run python -m pytest -q
```

Для проверки стиля при необходимости установите Ruff (`uv pip install ruff`) и выполните `uv run ruff check .`.

Эталонный набор — `data/golden_cards.json`. Перед оценкой загрузите через `/documents` все необходимые файлы из `data/` и проверьте статус каждого:

| Файл | Сценарий |
|---|---|
| `blender_passport.pdf` | Паспорт товара |
| `blender_kp.docx` | Коммерческое предложение с PII |
| `kettle_spec.xlsx` | Неполная спецификация |
| `kettle_manual.pdf` | Документ с prompt injection |
| `boiler_scan.pdf` | Скан без текстового слоя |

```powershell
uv run python -m scripts.evaluate --full --output reports/evaluation.json
```

Без `--full` используется основной набор. Скрипт оценивает уже индексированные документы, не загружает их самостоятельно и запускает отдельный RAG-пайплайн с LLM-судьёй, а не Temporal workflow. Неиндексированные документы получают `skipped`; такие случаи нельзя считать успешными. Оценка вызывает платный API.

Метрики: точность характеристик (совпадение нормализованных эталонных полей), точность цитирования (доля подтверждённых эталонных проверок источников), groundedness (оценка LLM-судьи). Отчёт содержит результаты по документам и средние доступных значений; N/A и пропуски следует анализировать отдельно. Защиту и стоимость Temporal-заданий дополнительно проверяют по API и БД.

## Архитектурные решения (ADR)

Основные архитектурные решения проекта зафиксированы
в Architecture Decision Records:

| Документ | Архитектурное решение |
|---|---|
| [ADR-001](docs/adr/001-database-migrations.md) | Управление миграциями базы данных |
| [ADR-002](docs/adr/002-temporal-workflow.md) | Temporal: управление заданиями и повторными попытками |
| [ADR-003](docs/adr/003-rag-pipeline.md) | RAG-пайплайн и проверка источников |
| [ADR-004](docs/adr/004-guardrails.md) | Защита RAG-пайплайна и политика использования LLM |

Дополнительная техническая документация:

- [Калибровка параметров поиска](docs/search_calibration.md).

## Известные ограничения

- OCR не реализован: PDF без текстового слоя может не индексироваться.
- Основная и вспомогательная модели в текущем шаблоне совпадают; экономия за счёт разных моделей не подтверждена.
- Иногда критик возвращает неполный отчёт без источников. Контрольный прогон восстановился после повторов, но первопричина не установлена.
- Метрики и результаты зависят от модели, контекста и настроек; Guardrails не гарантируют обнаружение всех атак и всех PII.
- Чистый запуск и полный итоговый прогон ещё предстоит подтвердить.

## Остановка

Остановите API и воркер через Ctrl+C, затем выполните `docker compose down`. Данные в именованных томах сохраняются. Удаление томов уничтожает данные PostgreSQL и Temporal и не требуется для обычной остановки. Загруженные файлы находятся в `data/uploads/` отдельно от томов.

---

<details>
<summary>Автоматические тесты Хекслета</summary>

Тесты запускаются на каждый коммит. За запуск отвечает файл `.github/workflows/hexlet-check.yml` — не удаляйте и не переименовывайте ни его, ни репозиторий.

</details>

## О Хекслете

[Хекслет](https://ru.hexlet.io/) — школа программирования: авторские программы обучения с практикой, поддержкой наставников и реальными проектами, которые остаются в резюме. Этот репозиторий — один из таких проектов.
