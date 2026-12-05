# Экспериментальный протокол (заполняется реальными измерениями)

## Эксперимент A — выбор стратегии долговременной памяти

| Фактор | Зафиксированное значение |
|---|---|
| Dataset | LongMemEval-S cleaned, полный официальный набор |
| LLM checkpoint | Qwen3.5-0.8B через Ollama |
| Embeddings | nomic-embed-text через Ollama |
| num_ctx | 32768 (или другое значение, которое будет зафиксировано в отчёте) |
| Temperature | 0.0 |
| num_predict | 192 |
| Memory methods | recent-window, BM25, dense RAG, hybrid temporal RAG, hierarchical summary |
| Основные метрики качества | normalized EM, token F1, evidence-session recall |
| Ресурсные метрики | prompt tokens, generated tokens, retrieval/preparation/answer latency, tokens/s, контекстные символы |
| Повторы | минимум 3 отдельных запуска полного набора; предпочтительно 5 |

Не использовать пять первых строк как результат исследования: это только smoke test. Для финальной таблицы запускать полный датасет, сохранить CSV и зафиксировать дату, версию Ollama, модель и параметры.

## Эксперимент B — inference optimization A/B

| Параметр | Reference | Optimized |
|---|---|---|
| Checkpoint | Qwen3.5-0.8B | тот же Qwen3.5-0.8B |
| Weight quantization | та же версия модели | та же версия модели |
| KV cache | F16 | Q8_0 |
| FlashAttention | выключен | включён |
| num_ctx | одинаковый | одинаковый |
| num_predict / temperature | одинаковые | одинаковые |
| Runtime label in metadata | `baseline-f16` | `flashattention-q8` |
| Dataset / prompts | одинаковые | одинаковые |
| Memory strategy | выбранная стратегия | та же стратегия |

Не менять KV quantization, FlashAttention, checkpoint и memory strategy в одном сравнении одновременно. Этот A/B блок сравнивает связку FlashAttention+Q8 KV против F16 reference; если backend не поддерживает один из режимов, эксперимент следует обозначить как unsupported, а не подменять его результатами.

Собирать не менее трёх повторов, чередовать порядок A/B запусков или повторять A-B-A, чтобы уменьшить эффект нагрева/фоновых процессов. Перед каждым benchmark выполнить один одинаковый warm-up вопрос, который не входит в оценку. Сохранять каждый отдельный output directory.

## Эксперимент C — модельный размер (отдельно от B)

Если доступная память позволяет, провести отдельный тест Qwen3.5-0.8B против Qwen3.5-2B. Здесь нельзя приписывать разницу GQA/RoPE или KV cache: одновременно меняется сам checkpoint/число параметров. Для честного сравнения сохранить одинаковыми память, вопросы, prompt, `num_ctx` и runtime режим.

## Правила интерпретации

- Quality: EM, token F1, evidence recall.
- Latency: answer wall-time p50/p95, prompt evaluation, generation, retrieval, summarization.
- Throughput: generated tokens per second.
- Memory: Ollama `/api/ps` size and size_vram when supported; additionally inspect macOS Activity Monitor. KV-cache size may not be directly exposed for every backend.
- Speed-up = baseline latency / optimized latency. Positive speed-up alone is not enough: quality must remain within the pre-declared tolerance.
- Q8 KV quantization can reduce cache memory but may have a quality/throughput trade-off; measure it on the actual Mac backend.
- KV cache is not persistent conversational memory. It lasts only while the inference backend retains the active sequence/prefix.

## Пустая таблица для фактических результатов

| Model | Memory strategy | KV mode | FlashAttention | EM | Token F1 | Evidence recall | p95 latency (ms) | tokens/s | Model RAM / VRAM |
|---|---|---|---|---|---|---|---:|---:|---|
| Qwen3.5-0.8B | to be measured | F16 | off | — | — | — | — | — | — |
| Qwen3.5-0.8B | to be measured | Q8_0 | on | — | — | — | — | — | — |

Не заполнять таблицу предполагаемыми/синтетическими цифрами.

## Быстрый двухэтапный контрольный запуск

Для проверки в пределах примерно 5–10 минут используется не полный LLM benchmark, а два независимых уровня:

1. Retrieval-only аудит на всех 500 вопросах для Recent Window и BM25. Он проверяет попадание эталонных evidence-session и `has_answer` turn в выбранные сессии; Qwen и embedding-модель на этом этапе не вызываются.
2. End-to-end проверка локальной Qwen на стратифицированной выборке: по два вопроса из каждой из шести категорий (обычно 12, иногда 13 при добавлении abstention-вопроса) для Recent Window, BM25, Dense RAG и Hybrid Temporal RAG. Hierarchical Summary в короткий профиль не включён из-за высокой стоимости генерации промежуточных сводок.

Такой режим охватывает весь набор на уровне лексического retrieval и все категории на уровне генерации, но не заменяет полный ответный benchmark на 500 вопросах.

## Предотвращение утечки меток

`question_type` используется только для формирования стратифицированной выборки и группировки результатов. Он не передаётся в запрос BM25/Dense/Hybrid и не добавляется в prompt Qwen. `question_date` доступна как временной контекст вопроса. `answer`, `answer_session_ids` и `has_answer` используются только после выбора контекста для оценки; они не участвуют в retrieval и не включаются в prompt.

## Честное измерение Dense / Hybrid latency

Dense RAG и Hybrid Temporal RAG используют раздельные embedding cache namespaces с ограниченным LRU-кэшем. В первоначальной версии общий кэш прогревался Dense RAG до запуска Hybrid Temporal RAG, поэтому задержка Hybrid была искусственно занижена. Старые пилотные latency для этих двух стратегий следует считать несопоставимыми; для таблиц времени нужен повторный запуск после исправления.
