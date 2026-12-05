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
