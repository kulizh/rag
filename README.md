# ai-rag — RAG-поиск по сайтам

## Быстрый старт

```bash
./up.sh                     # .env, образы, веса по model.lock, qdrant+api, /healthz
./up.sh --index             # первый индекс
./up.sh --mcp               # поднять mcp
./search.sh -p example -q 'условия доставки'
curl "http://127.0.0.1:8000/v1/example/search?q=доставка&limit=3"
```
- `./up.sh` идемпотентен: создаст `.env`, соберёт образы, докачает недостающие веса, поднимет Qdrant и api


## Что это?

Инструмент позволяет осуществлять семантический (смысловой) поиск по страницам сайтов. На входе получает вопрос на русском, на выходе — фрагменты страниц, где найдена информация (со ссылками и оценкой близости).

Есть:

- Реестр проектов (`projects/<project>.yaml`), у каждого своя коллекция Qdrant и своё состояние индексации
- индексатор `indexator.py` — обходит sitemap, качает страницы, режет на чанки, вычисляет векторы, пишет в Qdrant; умеет работать как с одним проектом (--project <PROJECT>), так и со всеми сразу
- гибридный поиск: векторы `bge-m3` + лексический BM25 (`fastembed`, `Qdrant/bm25`)
- doc2query: генерация вопросов к каждому куску через ИИ (сейчас DeepSeek) — страница находится по формулировке вопроса
- выжимка ответа: 1–2 предложения из лучших фрагментов в CLI, API и MCP
- CLI-поиск `search_cli.py` — точка входа для поиска, выводит текст или JSON
- HTTP API `src/api.py` — API с методами `/v1/{project}/search`, `/v1/{project}/healthz`
- MCP-сервер `src/mcp_server.py` — тот же поиск как инструмент для языковых моделей (`search`)
- локальная модель эмбеддинга `BAAI/bge-m3`
- локальная векторная база Qdrant, данные — в `data/qdrant/*`
- тесты и линтер (ruff)

Нет:

- квот на запросы и рейтлимитера

## Архитектура

```mermaid
flowchart LR
    R[projects/*.yaml<br/>реестр проектов] --> IDX[indexator.py<br/>Indexer]
    R --> API[api<br/>FastAPI]
    S[sitemap проекта] --> IDX
    W[сайт] -->|GET страниц| IDX
    M[(data/model/bge-m3<br/>2.1 ГБ, одна на процесс)] -->|dense-векторы| IDX
    SP[fastembed<br/>Qdrant/bm25] -->|sparse-векторы| IDX
    DS[DeepSeek API<br/>опционально] -->|вопросы к кускам| IDX
    IDX -->|delete+upsert| Q[(Qdrant<br/>site_example<br/>site_other ...<br/>dense + bm25<br/>type=page/question)]
    IDX -->|sha256, final url, вопросы| ST[(data/state/<br/>example.db ...)]

    U[клиент] -->|GET /v1/PROJECT/search| API
    CLI[search_cli.py --project] --> SEARCH[Searcher]
    MCP[mcp_server.py] --> SEARCH
    API --> SEARCH
    SEARCH --> M
    SEARCH --> SP
    SEARCH -->|dense + bm25, RRF| Q
    SEARCH --> ANS[answers.py<br/>выжимка ответа]
    ANS --> API
    ANS --> CLI
    API -->|/healthz| Q
```

Выполнимы два независимых процесса:

1. **Индексация** (пишет): sitemap проекта → страницы → текст → чанки → dense + BM25 векторы → (опционально) вопросы к кускам через ИИ (опционально) → коллекция проекта; запускается вручную
2. **Поиск** (читает): вопрос → dense + BM25 → коллекция проекта → отбор → выжимка. Три точки входа: CLI (`--project`), HTTP (`/v1/{project}/search`), MCP.

Модель загружается один раз, при индексации происходит блокировка проекта.

### Структура проекта

```
projects/                 реестр проектов: <key>.yaml, пример — example.yaml
model.lock                блокировка весов модели и sha256 файлов
indexator.py              индексатор
index.sh                  обёртка над индексатором, имеет флаги --dry-run и --sitemap URL (создаёт проект или запускает переиндексацию)
search_cli.py             поиск из терминала (CLI)
search.sh                 обёртка над поиском в контейнере — --query, интерактивный режим
up.sh                     подъём проекта: .env, образы, веса, qdrant+api, проверка
src/
  __init__.py
  api.py                  FastAPI: /v1/{project}/search, /healthz, create_app()
  mcp_server.py           MCP: инструмент search
  runtime.py              сборка: реестр проектов → клиент Qdrant → пул моделей → поиск
  model_lock.py           model.lock: ревизия модели и проверка sha256
  config.py               Settings: настройки инструмента
  projects.py             ProjectSpec, Registry: чтение реестра и вывод настроек
  locks.py                FileLock — блокиратор индексации проекта
  domain.py               Chunk, ScoredChunk, FetchedPage, Problem, IndexReport, PAGE_TYPE, QUESTION_TYPE
  errors.py               Ошибки (исключения)
  logging_setup.py        формат логгирования
  text.py                 нарезка на чанки, сниппеты, предложения, оценка предложения запросом
  urls.py                 работа с ответами url
  ranking.py              pick_per_url: отбор результатов по страницам
  sitemap.py              SitemapReader: обход sitemap
  sparse.py               SparseEmbedder: BM25 для гибридного поиска (fastembed)
  doc2query.py            QuestionGenerator: вопросы к кускам через ИИ
  answers.py              make_answer: выжимка из лучших фрагментов
  pages.py                build_session, PageFetcher, extract_content (trafilatura)
  embeddings.py           Embedder: обёртка над SentenceTransformer, EmbedderPool
  store.py                VectorStore: обёртка над Qdrant (dense + sparse = гибридный поиск)
  state.py                PageState: SQLite с отпечатками страниц
  indexing.py             Indexer: сценарий индексации
  search.py               Searcher, SearchBackend, answer()
tests/                    Тесты
```

### Проекты

Проект = сайт, описывается в файлах `projects/<key>.yaml`.

Пример:

```yaml
# projects/example.yaml
name: Example (example.com) # имя для логов
sitemap: https://example.com/sitemap.xml # URL или путь к файлу
collection: example # название коллекции, необязательно, по умолчанию site_<key>
skip_patterns: # что пропускаем (glob), необязательно
  - /private/*
add_pages: # что добавляем (не обязательно)
  - https://example.com/about/
url_rewrite_from: '' # подмена хоста в адресах, необязательно
url_rewrite_to: ''
model_name: null # переопределяет MODEL_NAME (не обязательно)
chunk_chars: null # переопределяет CHUNK_CHARS (не обязательно)
chunk_overlap: null
enabled: true # выключить индексацию проекта
```

**Правила:**

- ключ проекта — имя файла без расширения. Он попадает в URL (`/v1/<key>/search`) и в имя коллекции
- если в файле указан `key` и он не совпадает с именем файла, бросаем ошибку
- `sitemap` обязателен; остальное — переопределения глобального `.env`

Коллекции изолированны, так что сквозного поиска не может быть.

**Как добавить проект:**

1. `./index.sh --sitemap='<URL>'` — запросит название проекта и создаст `projects/<key>.yaml`
   (или возьмёт готовый `projects/<key>.yaml`, если сайт уже есть в реестре);
2. `docker compose run --rm app indexator.py --project <key>` — создаст коллекцию
   `site_<key>` и `data/state/<key>.db` (или через `index.sh`);
3. `docker compose restart api` API не подхватывает новые файлы автоматически, так что нужно рестартить

**Как удалить проект:**

1. Удалить yaml
2. Удалить коллекцию в Qdrant (`DELETE /collections/site_<key>`)
3. Удалить файл `data/state/<key>.db`

## О модели

Используем `BAAI/bge-m3` — открытая мультиязычная модель эмбеддингов (Beijing Academy of AI).

- Размерность вектора — 1024 (задаём свой в .env)
- Максимальный контекст модели — 8192 токена (ограничиваем в .env)
- 2,2 ГБ на диске, работает на CPU
- Память при работе — 2–4 ГБ с учётом `torch`
- Загрузка модели в память — 12 с, поэтому грузим один раз
  — Первый энкод после старта — 6 с, дальше — в пределах 0,6 с на макбуке

В коде — (`src/embeddings.py`):

```python
Embedder("data/model/bge-m3", device="cpu", max_seq_length=512, batch_size=16)
```

Если `MODEL_NAME` существует в проекте, то идём в локальную модель, если нет — идёт в `huggingface_hub`.

Локальная версия модели лежит в `data/model/bge-m3/`:

```
data/model/bge-m3/
  pytorch_model.bin          2.27 ГБ   веса
  config.json                          конфиг трансформера
  sentence_bert_config.json            max_seq_length по умолчанию
  config_sentence_transformers.json    метаданные sentence-transformers
  modules.json                         порядок слоёв: трансформер -> пулинг
  1_Pooling/config.json                конфиг пулинга (cls для bge-m3)
  tokenizer.json / tokenizer_config.json / special_tokens_map.json
  sentencepiece.bpe.model              BPE-словарь XLM-R
```

## Ручное обновление модели

Стандартная загрузка снепшота может плохо работать — ВПН, сеть, плохой канал и проч. Поэтому написана тулза параллельной загрузки:

```bash
python3 tools/parallel_download.py
```

Скрипт сверяет хеши у каждлго файла из `model.lock` и качает только недостающие. Есть медленный путь — через `huggingface_hub` с перезагрузкой:

```bash
./tools/fetch_model.sh
MODEL_ALLOW_PATTERNS="*.json,*.model,pytorch_model.bin" python3 tools/fetch_model.py
```

**Проверить версию модели:**

```bash
python3 tools/verify_model.py
docker compose run --rm app tools/verify_model.py
```

**Работа с версиями:**

- `tools/update_model.py` спрашивает HF, какая ревизия сейчас, и показывает разницу файлов, ничего не пишет по умолчанию (`--apply` — меняет `model.lock`)
- `tools/parallel_download.py`, `tools/fetch_model.sh` качают веса той ревизии, что в lock
- `tools/verify_model.py` сверяет байты на диске с lock
- `indexator.py --force` пересчитывает векторы новыми весами

Порядок обновления: `update_model.py --apply` → `parallel_download.py` → `verify_model.py` → `indexator.py --force`. Переиндексация обязательна

## Как устроена индексация

### Нарезка текста на чанки

Файл: `src/text.py`: `chunk_text(text, max_chars=1200, overlap=150)`:

1. `trafilatura.extract(..., include_tables=True)` вытаскивает основной контент страницы без меню, футера и скриптов.
2. Текст режется по переводам строк на абзацы. Абзац длиннее 1200 символов режется `hard_split`: по концу предложения (`. `), если не вышло — по пробелу или по счётчику. Точка остаётся в конце предыдущего куска.
3. Абзацы склеиваются в куски до 1200 символов. При переходе на новый кусок к нему добавляется хвост предыдущего — до 150 символов, но так, чтобы кусок не вышел за 1200 (бюджет перекрытия = `max_chars - len(unit) - 1`).
4. Заголовок страницы берётся из `<title>` (`extract_title`), а не из метаданных: `trafilatura.extract_metadata().title`

### Храним состояние индексатора

В SQLite, одна таблица:

```sql
CREATE TABLE pages(url TEXT PRIMARY KEY, final TEXT, h TEXT);
```

- `url` — адрес из sitemap;
- `final` — адрес после редиректов;
- `h` — sha256 извлечённого текста.

Для инкрементальных прогонов. Так один и тот же текст обеспечивает быстрый прогон страницы. У каждого проекта свой файл: `data/state/<key>.db`.

Вторая таблица — кеш вопросов (`questions`): ключ — sha256 текста куска плюс параметры нарезки, значение — готовые вопросы. Повторный прогон с `--force` не тратит токены если не меняется хэш.

### Вопросы к кускам (doc2query)

Файл: `src/doc2query.py`. Идея в том, что у куска текста есть вопрос, на который отвечает этот фрагмент («дают ли рассрочку?»).

Выключено по умолчанию: работает только при `DEEPSEEK_API_KEY` и `DOC2QUERY_PER_CHUNK > 0`

### Индексатор

Флаги:

```
indexator.py                        # все включённые проекты, инкрементально
indexator.py --project PROJECT   # только один (можно несколько --project)
indexator.py --force                # пересчитать всё (после смены модели, нарезки, парсера)
indexator.py --limit 20             # первые 20 страниц каждого проекта
indexator.py --dry-run              # только список страниц, без записи
```

или `index.sh` — обёртка над `indexator.py` с регистрацией проекта по сайтмепу:

```
./index.sh --dry-run                # страницы всех проектов
./index.sh --dry-run --sitemap=URL  # страницы сайта; проект можно не создавать
./index.sh --sitemap=URL            # существующий проект: переиндексация (y/N), новый — вопросы про ключ и создание yaml (Y/n)
```

## Поиск

Флаги:

```
search_cli.py "вопрос"                      # единственный проект из реестра
search_cli.py -p PROJECT "вопрос"           # явно указанный проект
search_cli.py -p PROJECT -q "вопрос"        # то же через --query
search_cli.py -k 10 -u 1 -c 300 "вопрос"
search_cli.py --json "вопрос"
search_cli.py                               # интерактивный режим, Ctrl+D — выход
```

или `search.sh` — обёртка над `search_cli.py` в контейнере:

```
./search.sh -p PROJECT -q 'вопрос'       # запрос
./search.sh -p PROJECT                   # интерактив
./search.sh -p PROJECT -q 'вопрос' -k 10 -u 1
```

- `-p/--project` — ключ проекта, обязателен, если в реестре больше одного включённого
- `-q/--query` — запрос одной строкой, можно вместо него передать позиционные слова;
- `-k/--limit` — сколько фрагментов (по умолчанию 5);
- `-u/--per-url` — максимум с одной страницы (0 — без ограничения);
- `-c/--chars` — длина печатаемого текста (400);
- `--json` — `{"project", "query", "took_ms", "answer": {text, url, score}, "results": [{score, title, url, text, snippet}]}`;
- `--min-score` — порог отсечения (0.40): фрагменты ниже не печатаются, а при пустой выдаче печатается «нет ответа»; при лучшем score < 0.55 — предупреждение «слабые»; в JSON то же приходит полем `hint`.

Возвращаются метрики попадания (0..1):

- `0.70+` — прямое попадание;
- `0.55–0.70` — по теме;
- `< 0.5` — «что-то похожее», обычно мусор;
- если у всех результатов ~0.6 — вопрос составной, ни один кусок ему целиком не отвечает.

## Переменные окружения

| Переменная               | Значение сейчас                                     | Зачем                                                  |
| ------------------------ | --------------------------------------------------- | ------------------------------------------------------ |
| `PROJECTS_DIR`           | `projects` (`/app/projects` в compose)              | каталог с yaml-описаниями проектов                     |
| `STATE_DIR`              | `/data/state` (compose)                             | каталог состояния: `<key>.db` и `<key>.lock`           |
| `COLLECTION_PREFIX`      | `site`                                              | имя коллекции проекта = `<prefix>_<key>`               |
| `QDRANT_URL`             | `http://qdrant:6333` (compose)                      | адрес базы; по умолчанию `http://127.0.0.1:6333`       |
| `MODEL_NAME`             | `data/model/bge-m3`                                 | локальная папка или HF-имя                             |
| `SPARSE_MODEL`           | `Qdrant/bm25`                                       | BM25 для гибридного поиска (fastembed)                 |
| `VECTOR_SIZE`            | `1024`                                              | размерность; должна совпадать с моделью                |
| `MAX_SEQ_LENGTH`         | `512`                                               | сколько токенов видит модель в куске                   |
| `DEVICE`                 | `cpu`                                               | `cuda` возможен, но образ собран под CPU               |
| `TORCH_THREADS`          | `0`                                                 | потоки torch; 0 — не ограничивать. Для API разумно 2–4 |
| `CHUNK_CHARS`            | `1200`                                              | размер куска                                           |
| `CHUNK_OVERLAP`          | `150`                                               | перекрытие между кусками                               |
| `BATCH_SIZE`             | `16`                                                | кусков за один `encode`                                |
| `REQUEST_TIMEOUT`        | `30`                                                | таймаут запроса к сайту, с                             |
| `SLEEP_BETWEEN_REQUESTS` | `0.2`                                               | пауза между запросами к сайту, с                       |
| `USER_AGENT`             | `Mozilla/5.0 (compatible; site-search-indexer/1.0)` | представление индексатора                              |
| `MAX_PAGES`              | `0`                                                 | ограничение числа страниц на проект, 0 — все           |
| `LOG_LEVEL`              | `INFO`                                              | DEBUG / INFO / WARNING                                 |
| `DEEPSEEK_API_KEY`       | пусто                                               | ключ для doc2query; пусто — генерация выключена        |
| `DEEPSEEK_MODEL`         | `deepseek-flash`                                    | модель, которая придумывает вопросы                     |
| `DEEPSEEK_BASE_URL`      | `https://api.deepseek.com`                          | адрес API (совместим с OpenAI), для прокси             |
| `DOC2QUERY_PER_CHUNK`    | `0`                                                 | вопросов на кусок; 0 — не генерировать                 |
| `ANSWER_SENTENCES`       | `2`                                                 | предложений в выжимке ответа; 0 — не собирать          |
