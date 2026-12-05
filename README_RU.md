# HDT Context Memory Lab

Java 17+ · Spring Boot 4.2 · Spring AI 2.1 · Ollama · Qwen3.5 · LongMemEval-S

Локальный исследовательский стенд для оценки способов сохранения и извлечения сведений из длинной истории диалога. Все генеративные операции выполняются локально через Ollama; платный API для запуска приложения не требуется.

> Область исследования: **conversational/contextual memory** — сохранение и извлечение информации из истории взаимодействия. Это не то же самое, что catastrophic forgetting весов нейросети при continual learning (EWC, LwF, GEM, Experience Replay). Результаты LongMemEval и UCI HAR нельзя объединять в одну сравнительную таблицу.

## 1. Что сравнивается

Все стратегии получают один и тот же вопрос, историю соответствующего примера и один и тот же checkpoint Qwen.

| ID | Метод | Операция |
|---|---|---|
| `recent-window` | Recent / rolling window | Оставляет последние сессии в пределах бюджета контекста |
| `bm25-rag` | BM25 retrieval | Лексический поиск сессий по терминам вопроса |
| `dense-rag` | Dense retrieval | Векторный поиск через `nomic-embed-text` |
| `hybrid-temporal-rag` | Hybrid temporal retrieval | Объединяет dense similarity, BM25, позиционную давность и совпадение месяца; дополнительно сохраняет две последние сессии |
| `hierarchical-summary` | Hierarchical summarization | Сжимает старые блоки сессий через Qwen, последние три сессии передаёт без сжатия |

`hybrid-temporal-rag` — проверяемая комбинация известных компонентов, а не доказанная новая архитектура. Её преимущество можно утверждать только после полного benchmark и абляционных экспериментов.

## 2. Модель и локальный inference

По умолчанию используется `qwen3.5:0.8b` через Ollama для ответов и суммаризации. `nomic-embed-text` используется для dense retrieval.

В выбранном Qwen3.5 GQA и RoPE уже присутствуют в архитектуре. KV-cache является временным inference-кэшем, а не долговременной памятью пользователя. `recent-window` — политика приложения, а не внутреннее Sliding Window Attention. Не следует писать, что проект самостоятельно включает sparse attention, GQA или RoPE scaling.

Официальные карточки:

- Qwen: https://huggingface.co/Qwen/Qwen3.5-0.8B
- Ollama: https://ollama.com/library/qwen3.5
- Embeddings: https://ollama.com/library/nomic-embed-text

## 3. Датасет и его обработка

Используется очищенный LongMemEval-S: `longmemeval_s_cleaned.json` из https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned.

Набор содержит 500 вопросов, шесть типов вопросов и 30 abstention-вопросов. В метаданных каждого вопроса используются:

- `question_id`, `question_type`, `question`, `answer`, `question_date`;
- `haystack_sessions`, `haystack_session_ids`, `haystack_dates`;
- `answer_session_ids` — разметка evidence на уровне сессий;
- `has_answer=true` на отдельных репликах — разметка evidence на уровне ходов диалога.

`LongMemEvalLoader` читает JSON **потоково, по одному вопросу**, а не строит в памяти полное 277 MB JSON-дерево. До benchmark выполняется проход проверки: уникальность `question_id`, допустимые категории, равенство длины массивов сессий/ID/дат и наличие evidence ID среди ID истории.

Метки `has_answer` и `answer_session_ids` используются только при вычислении метрик. Они не добавляются в текст, который получает Qwen.

## 4. Метрики

Для каждого вопроса и каждой стратегии записываются:

- `exact_match_local` — строгое совпадение после нормализации;
- `token_f1_local` — token-level F1;
- `source_session_recall` — доля `answer_session_ids`, источники которых представлены выбранными сессиями или summary;
- `evidence_turn_token_coverage` — лексическое покрытие текста помеченных `has_answer` реплик в выбранном контексте; если выбрана сессия целиком, покрытие равно 1, если используется summary — считается перекрытие содержательных токенов;
- `abstention_refusal_detected` — простая эвристика наличия фразы отказа; это не полноценная оценка качества отказа;
- prompt tokens, generated tokens, prompt-evaluation/generation time, retrieval/preparation time, answer wall time и tokens/sec.

**Важно об интерпретации:** `source_session_recall` для summary показывает, что evidence-сессия попала в источник сводки. Сам по себе этот показатель не доказывает, что факт пережил сжатие. Для этого добавлена отдельная `evidence_turn_token_coverage`. Лексическое покрытие может недооценивать корректный пересказ другими словами; спорные случаи следует проверять вручную или отдельной оценочной моделью.

Для 30 abstention-вопросов retrieval recall не рассчитывается — это соответствует рекомендациям LongMemEval для retrieval evaluation. В сводке отдельно выводятся heuristic abstention accuracy и false-abstention rate; они не являются официальной LLM-judge оценкой.

Локальные EM/F1 не эквивалентны официальной оценке LongMemEval. Официальный скрипт использует GPT-4o через OpenAI API; его запуск требует API-ключа и может быть платным. Проект сохраняет поле `hypothesis` и предоставляет экспорт в официальный формат, но локальные результаты нельзя выдавать за официальный leaderboard score.

## 5. Требования

- macOS или Linux;
- Java 17+ (у тебя ранее был Java 26.0.1 — он удовлетворяет минимальному требованию, если Maven зависимости совместимы);
- Maven 3.9+;
- Ollama;
- место для модели и датасета;
- для `dense-rag` и `hybrid-temporal-rag` — `nomic-embed-text`.

Платная подписка не нужна. Но локальная модель использует Unified Memory/оперативную память и вычислительные ресурсы компьютера.

## 6. Установка на macOS

### 6.1 Инструменты

```bash
brew install maven ollama
java -version
mvn -version
ollama --version
```

### 6.2 Модели

Запусти Ollama один раз. Если Ollama уже работает как menu-bar application, повторно `ollama serve` запускать не нужно.

```bash
ollama pull qwen3.5:0.8b
ollama pull nomic-embed-text
ollama list
```

Проверь API:

```bash
curl -s http://localhost:11434/api/version
```

### 6.3 Датасет

Из корня проекта:

```bash
chmod +x run.sh download_dataset.sh check_environment.sh scripts/*.sh scripts/*.py
./download_dataset.sh
ls -lh data/longmemeval_s_cleaned.json
```

### 6.4 Проверка и запуск

```bash
./check_environment.sh
mvn clean test
./run.sh
```

По умолчанию `run.sh` ограничивает heap приложения 2 GiB и heap самого Maven 512 MiB. При необходимости можно задать `HDT_APP_JVM_ARGS` вручную.

Открой:

- Dashboard: http://localhost:8080/
- Health: http://localhost:8080/api/health
- Strategies: http://localhost:8080/api/strategies
- Benchmark status: http://localhost:8080/api/benchmark/status

### 6.5 Безопасная работа на MacBook Air

Пилотный процесс использовал Qwen около 1.45 GB runtime memory и embedding-модель около 0.34 GB. Полный процесс дополнительно использует JVM, датасет и embedding cache. Точный риск зависит от общего объёма Unified Memory — проверь его:

```bash
system_profiler SPHardwareDataType | grep -E 'Chip|Memory'
sysctl -n hw.memsize
memory_pressure
```

Для продолжительного запуска подключи питание, поставь Mac на твёрдую поверхность, закрой тяжёлые приложения и следи за Memory Pressure в Activity Monitor. macOS может снижать частоты при нагреве; это не означает, что компьютер должен физически повредиться. При жёлтом/красном Memory Pressure, активном swap или сообщениях о нехватке памяти останови запуск и уменьши heap/context.

Чтобы Mac не перешёл в сон во время benchmark, запускай приложение так:

```bash
caffeinate -dimsu ./run.sh
```

Не запускай второй Ollama server на занятом порту. Если используешь отдельные A/B порты, передавай `OLLAMA_BASE_URL` приложению.

## 7. Эксперимент

### 7.1 Smoke test

```bash
curl -X POST 'http://localhost:8080/api/benchmark/run?limit=5'
```

Первые пять вопросов не являются репрезентативной выборкой: они могут принадлежать одной категории. Это только проверка соединения, генерации и записи файлов.

### 7.2 Полный LongMemEval-S

```bash
curl -X POST 'http://localhost:8080/api/benchmark/run?limit=500'
```

Пять методов дают 2 500 пар `question/strategy`. По пилоту от 5 декабря 2026 г. 25 пар выполнялись 12 мин 59 сек. Линейная экстраполяция на 500 вопросов и пять стратегий — около 21,7 часа. Это ориентир, не гарантия: длительность зависит от длины истории, количества summary-блоков, температуры и фоновых задач.

Большая часть времени приходится на `hierarchical-summary`: в пилоте подготовка summary занимала в среднем около 127 секунд на один вопрос. Четыре другие стратегии по тому же пилоту суммарно соответствовали примерно 3,4 часа на 500 вопросов. Для научного сравнения всех пяти стратегий нужен полный запуск; для предварительного прогона можно исключить `hierarchical-summary`, но такой запуск не заменяет полное сравнение.

Запуск четырёх методов без summary:

```bash
curl -X POST 'http://localhost:8080/api/benchmark/run?limit=500&strategies=recent-window&strategies=bm25-rag&strategies=dense-rag&strategies=hybrid-temporal-rag'
```

Статус:

```bash
curl -s http://localhost:8080/api/benchmark/status | python3 -m json.tool
```

В статусе есть `processedPairs`, `totalPairs`, `progressPercent`, `currentQuestionId`, `currentStrategy` и `lastError`.

Результаты записываются инкрементально; detail/prediction/audit файлы сбрасываются на диск каждые 5 пар, а частичные сводки обновляются каждые 25 пар. В `run-metadata` `runComplete=false` означает, что запуск остановился до завершения. После завершения должно быть `runComplete=true`.

## 8. Файлы результатов

В `results/` создаются:

- `benchmark-summary-*.csv` — сводные средние и разброс по стратегиям;
- `benchmark-by-type-*.csv` — результаты отдельно по шести категориям;
- `benchmark-details-*.csv` — одна запись на вопрос и стратегию;
- `predictions-*.jsonl` — ответ, поле `hypothesis` для LongMemEval evaluator, эталон и метрики;
- `retrieval-audit-*.jsonl` — фактически выбранные сессии/summary и текст контекста, отправленный в Qwen;
- `run-metadata-*.json` — SHA-256 датасета, конфигурация, устройство, версии Java/Ollama, счётчики и состояние завершения.

`retrieval-audit` может занимать много места, так как сохраняет контекст, переданный модели. Если его не нужно собирать, установи `HDT_SAVE_CONTEXT_AUDIT=false`.

После полного запуска проверь файлы:

```bash
python3 scripts/validate_benchmark_results.py \
  --details results/benchmark-details-<timestamp>.csv \
  --predictions results/predictions-<timestamp>.jsonl \
  --metadata results/run-metadata-<timestamp>.json \
  --expected-questions 500
```

Экспорт одной стратегии в формат LongMemEval `question_id` + `hypothesis`:

```bash
python3 scripts/export_longmemeval_hypotheses.py \
  --input results/predictions-<timestamp>.jsonl \
  --strategy hybrid-temporal-rag \
  --output results/hypotheses-hybrid-temporal-rag.jsonl
```

## 9. Inference optimization A/B

В Qwen3.5 GQA и RoPE уже встроены; проект их повторно не «включает». Проверка runtime выполняется отдельно от сравнения memory strategies.

- Reference: F16 KV cache, FlashAttention off.
- Optimized: Q8_0 KV cache, FlashAttention on — только если backend Ollama поддерживает параметры.

Изолированные серверы по умолчанию используют порты 11435 и 11436:

```bash
# Terminal A
./scripts/ollama_baseline.sh

# Terminal B
OLLAMA_BASE_URL=http://127.0.0.1:11435 HDT_OUTPUT=results/f16 HDT_RUNTIME_LABEL=baseline-f16 ./run.sh
```

После остановки baseline запусти оптимизированный сервер:

```bash
# Terminal A
./scripts/ollama_optimized.sh

# Terminal B
OLLAMA_BASE_URL=http://127.0.0.1:11436 HDT_OUTPUT=results/flash-q8 HDT_RUNTIME_LABEL=flashattention-q8 ./run.sh
```

Сравнивай один checkpoint, одинаковые вопросы, память, `num_ctx`, `num_predict`, стратегию и параметры генерации. Если Ollama/backend не поддерживает режим, пометь его как unsupported, а не выдавай значения reference за optimized.

## 10. Настройки

```bash
# Контекст Ollama
HDT_NUM_CTX=8192 ./run.sh

# Меньше текста в retrieval-контексте
HDT_MAX_CONTEXT_CHARS=24000 ./run.sh

# Изменить количество сессий в top-k
HDT_TOP_K=5 ./run.sh

# Не сохранять большие context audit JSONL
HDT_SAVE_CONTEXT_AUDIT=false ./run.sh

# Изменить endpoint Ollama
OLLAMA_BASE_URL=http://127.0.0.1:11435 ./run.sh
```

`HDT_MAX_CONTEXT_CHARS` — ограничение на уровне приложения; число символов не равно числу токенов. `HDT_NUM_CTX` задаёт контекстное окно Ollama.

## 11. Научная интерпретация

1. Сначала сравнить стратегии памяти на одном checkpoint и одном runtime.
2. Проанализировать качество отдельно по категориям и abstention-вопросам.
3. Проверить `source_session_recall` вместе с `evidence_turn_token_coverage`: первая метрика показывает попадание исходной evidence-сессии, вторая — насколько текст помеченной доказательной реплики сохранился в поданном контексте.
4. Проверить реальные контексты и ответы по `retrieval-audit` и `predictions`.
5. После выбора стратегии выполнить отдельный A/B тест F16 против Q8 KV + FlashAttention.
6. Повторить запуск с холодными кэшами и зафиксировать каждый run metadata.

KV-cache уменьшает повторные вычисления во время autoregressive generation. Он не заменяет долговременную память пользователя. Сохранение фактов обеспечивается механизмом хранения, поиска и подготовки контекста на уровне приложения.

## 12. Ограничения

- Qwen не дообучается, её веса не меняются.
- `recent-window` — политика приложения, а не внутренняя Sliding Window Attention.
- Внутренний sparse attention не включён отдельным runtime-флагом.
- Локальные EM/F1 не заменяют официальный LongMemEval judge.
- `evidence_turn_token_coverage` является лексической метрикой покрытия и может недооценивать корректный парафраз.
- Benchmark не доказывает качество полного Human Digital Twin и не измеряет forgetting весов нейросети.
- Публичный benchmark не требует реальных пользовательских чатов. Не загружайте частную историю без согласия и обезличивания.

## Научные источники

- LongMemEval paper and code: https://github.com/xiaowu0162/LongMemEval
- Cleaned dataset: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
- Qwen model card: https://huggingface.co/Qwen/Qwen3.5-0.8B
- Ollama: https://ollama.com/library/qwen3.5

Структура классов описана в `ARCHITECTURE_RU.md`, обзор литературы — в `RESEARCH_REVIEW_RU.md`, контроль экспериментальных факторов — в `EXPERIMENT_PROTOCOL_RU.md`.

## Быстрая проверка за 5–10 минут (рекомендуемый старт)

Полный end-to-end запуск 500 вопросов через локальную LLM за 5–10 минут нереалистичен: пилот показал, что генерация и особенно Hierarchical Summary занимают значительную часть времени. Вместо этого предусмотрена двухэтапная проверка:

1. **Полный retrieval-only аудит всех 500 вопросов** для Recent Window и BM25. Он не вызывает Qwen и не использует embeddings; измеряет recall доказательных сессий и turn-level evidence.
2. **Stratified end-to-end проверка Qwen**: по 2 вопроса из каждой из 6 категорий (12 вопросов; дополнительно может быть включён один abstention-вопрос), 4 быстрые стратегии — Recent Window, BM25, Dense RAG и Hybrid Temporal RAG. Hierarchical Summary исключён из этого короткого профиля из-за высокой стоимости подготовки сводок в пилоте.

Это покрывает все категории и весь датасет на retrieval-уровне, но не заменяет полный LLM benchmark на 500 вопросах.

### Запуск на macOS

Терминал 1 — убедиться, что Ollama уже работает. Не запускайте второй `ollama serve`, если порт 11434 занят:

```bash
curl -fsS http://localhost:11434/api/version
ollama ps
```

Если Ollama не запущена, откройте приложение Ollama или выполните `ollama serve` один раз.

Терминал 1 — запустить Spring Boot с умеренным контекстом и ограничением heap:

```bash
cd ~/Documents/Development/hdt-context-memory-java
./check_environment.sh
mvn test
HDT_NUM_CTX=8192 HDT_APP_JVM_ARGS='-Xms256m -Xmx1536m -XX:+UseG1GC' ./run.sh
```

Терминал 2 — выполнить обе проверки последовательно:

```bash
cd ~/Documents/Development/hdt-context-memory-java
./scripts/run_5to10_min_check.sh
```

Скрипт сначала завершает retrieval-аудит 500 вопросов, затем запускает стратифицированную выборку. Он сам ждёт завершения задач и печатает пути к CSV/JSONL/metadata. Для изменения размера выборки можно использовать `HDT_QUICK_PER_TYPE=1` или `2`; значение `2` рекомендуется для первого исследования.

### Проверка статуса вручную

```bash
curl -s http://localhost:8080/api/benchmark/status | python3 -m json.tool
```

### Выходные файлы

- `retrieval-audit-full-*.csv` — 1000 строк: 500 вопросов × 2 retrieval-стратегии.
- `retrieval-audit-summary-*.csv` — retrieval recall по категориям.
- `benchmark-summary-*.csv` — сводка LLM-проверки.
- `benchmark-by-type-*.csv` — результаты по шести категориям.
- `benchmark-details-*.csv` — отдельные строки для каждой пары вопрос/стратегия.
- `predictions-*.jsonl` — ответы модели и метаданные.
- `retrieval-audit-*.jsonl` — фактически переданный Qwen контекст.
- `run-metadata-*.json` — SHA-256 датасета, модель, настройки и сведения о runtime.

**Важно:** 5–10 минут — ориентир для двухэтапной короткой проверки, а не гарантированное время на любом Mac. Полный end-to-end прогон всех 500 вопросов, особенно с Hierarchical Summary, может занять часы.

### Методологическая поправка для Dense / Hybrid latency

Dense RAG и Hybrid Temporal RAG теперь используют раздельные ограниченные LRU embedding caches. Это важно: в исходном порядке пилота Dense запускался раньше Hybrid и прогревал общий кэш, искусственно уменьшая измеренное время Hybrid. Поэтому прежнюю latency Hybrid из пилота нельзя использовать как сопоставимый результат. Новый запуск обеспечивает раздельное заполнение кэша и сохраняет настройки в metadata.

В веб-интерфейсе доступны две кнопки: полный retrieval-аудит 500 вопросов и быстрый stratified LLM-тест. Ручной full LLM benchmark вынесен в раскрываемый блок и подписан как длительный запуск.

В benchmark `question_type` используется только для стратификации и группировки результатов. Эта категория не добавляется в retrieval query и не передаётся Qwen, чтобы исключить утечку benchmark-метки. `answer`, `answer_session_ids` и `has_answer` используются только после retrieval для вычисления метрик.
