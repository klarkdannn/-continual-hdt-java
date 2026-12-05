# HDT Context Memory Lab (Java 17+, Spring Boot 4.2, Spring AI 2.1)

Локальный исследовательский стенд для проверки **долговременной контекстной памяти** цифрового двойника человека. Проект использует открытый LongMemEval-S и локальную модель Qwen3.5 через Ollama. Платные API не нужны.

> Важно: этот проект исследует сохранение и извлечение информации из истории диалога. Это не то же самое, что catastrophic forgetting весов нейросети при continual learning. Для weight-level continual learning (EWC, LwF, GEM, Experience Replay и т. д.) требуется отдельный экспериментальный контур, например на HAR.

## 1. Что сравнивается

Все методы получают одну и ту же историю диалога, один и тот же вопрос и один и тот же локальный LLM:

| ID | Метод | Что делает |
|---|---|---|
| `recent-window` | Recent / rolling window | Передаёт последние сессии; старые сессии отбрасываются по бюджету контекста |
| `bm25-rag` | Sparse lexical retrieval | Ищет сессии по совпадению терминов с BM25 |
| `dense-rag` | Dense vector retrieval | Ищет семантически близкие сессии через `nomic-embed-text` |
| `hybrid-temporal-rag` | Hybrid temporal retrieval | Объединяет dense similarity, BM25, recency и совпадение месяца; сохраняет последние две сессии |
| `hierarchical-summary` | Hierarchical summarization | Суммирует старые блоки сессий, а последние три передаёт без сжатия |

`hybrid-temporal-rag` — исследовательская комбинация известных компонентов retrieval, а не заявка на доказанную новую архитектуру. Её преимущество должно быть подтверждено результатами LongMemEval.

## 2. Модель

По умолчанию используется `qwen3.5:0.8b` через Ollama. Это бесплатная локальная модель с лицензией Apache 2.0 на опубликованном checkpoint. По model card Qwen3.5-0.8B содержит 24 слоя и гибридную архитектуру: блоки Gated DeltaNet чередуются с блоками Gated Attention; attention-блоки уже используют Grouped-Query Attention (8 query heads / 2 KV heads) и RoPE. Заявленный native context — 262,144 токена.

Официальная карточка: https://huggingface.co/Qwen/Qwen3.5-0.8B. Ollama model: https://ollama.com/library/qwen3.5.

Это означает:

- **GQA уже есть в checkpoint.** Нельзя включить GQA ещё раз как runtime-флаг; для другой конфигурации GQA нужен другой checkpoint или обучение/конвертация модели.
- **RoPE уже есть.** RoPE scaling нужен, когда требуется выходить за обученный/native context или использовать специальный scaling. Для первого эксперимента он выключен.
- **Gated DeltaNet — часть архитектуры Qwen3.5.** Это не то же самое, что произвольно включить sparse attention.
- **KV cache — временный inference cache**, который уменьшает повторные вычисления при генерации. Он не является долговременной пользовательской памятью и не устраняет forgetting сам по себе.
- **FlashAttention и квантование KV cache** проверяются отдельно через Ollama, если используемая сборка и backend устройства их поддерживают.
- `recent-window` — политика отбора истории на уровне приложения. Это не внутренняя Sliding Window Attention Transformer.
- В этом проекте нет переключателя внутреннего sparse attention. Не заявляйте, что он включён.

Для MacBook Air начните с `qwen3.5:0.8b`. Если хватает RAM и скорость приемлема, отдельно протестируйте `qwen3.5:2b`. Не сравнивайте разные модели в одном тесте оптимизаций: сначала фиксируйте checkpoint, quantization, параметры и вопросы.

## 3. Что измеряется

Для каждого вопроса и стратегии записываются:

- normalized Exact Match (строгое совпадение нормализованного ответа);
- token-level F1;
- retrieval evidence-session recall по `answer_session_ids` из LongMemEval;
- размер переданного контекста в символах и число prompt tokens;
- число generated tokens;
- prompt-evaluation time, generation time и wall-clock answer latency;
- retrieval/preparation time;
- generation tokens/sec;
- p95 answer latency по группе вопросов.

В CSV сохраняются mean, sample standard deviation и приближённый 95% CI для EM/F1. Exact Match и token-F1 — локальные автоматические proxy-метрики. Они **не эквивалентны официальной LLM-judge оценке LongMemEval** и не должны напрямую сравниваться с опубликованными leaderboard scores.

## 4. Требования

- macOS или Linux;
- Java 17 или новее (Java 21 тоже подходит);
- Maven 3.9+;
- Ollama;
- свободное место для модели и датасета;
- для dense/hybrid retrieval — embedding model `nomic-embed-text`.

Никакой платной ChatGPT/OpenAI/Anthropic подписки не требуется. Локальная модель потребляет RAM/CPU/GPU/Unified Memory Mac.

## 5. Установка на macOS

### 5.1 Установить инструменты

```bash
brew install maven ollama
java -version
mvn -version
ollama --version
```

После установки можно проверить готовность окружения: `./check_environment.sh`.

### 5.2 Получить бесплатные модели

В одном Terminal:

```bash
ollama serve
```

Во втором Terminal:

```bash
ollama pull qwen3.5:0.8b
ollama pull nomic-embed-text
ollama list
```

`qwen3.5:0.8b` используется для генерации ответов и суммаризации. `nomic-embed-text` используется только для векторного поиска.

### 5.3 Скачать LongMemEval-S

Из корня проекта (источник dataset: https://github.com/xiaowu0162/LongMemEval):

```bash
chmod +x download_dataset.sh run.sh scripts/*.sh
./download_dataset.sh
ls -lh data/
```

Загружается публичный cleaned dataset из репозитория LongMemEval на Hugging Face. Для основного эксперимента используется `longmemeval_s_cleaned.json`; `longmemeval_oracle.json` скачивается для последующего анализа oracle retrieval, но не подменяет основной сценарий.

### 5.4 Запустить приложение

Из корня проекта:

```bash
./run.sh
```

Или напрямую через Maven:

```bash
mvn clean test
mvn spring-boot:run
```

Откройте:

- Dashboard: http://localhost:8080/
- Состояние Ollama и runtime: http://localhost:8080/api/health
- Список memory strategies: http://localhost:8080/api/strategies

На странице можно вручную вставить текст памяти, задать вопрос и увидеть фактический ответ Qwen. Длинный benchmark запускается в фоновом worker; dashboard опрашивает `/api/benchmark/status` каждые 3 секунды и показывает прогресс.

## 6. Первый smoke test и основной запуск

Сначала выполните небольшой smoke test, чтобы проверить, что модель отвечает, датасет читается и CSV создаются:

```bash
curl -X POST 'http://localhost:8080/api/benchmark/run?limit=5'
```

Пять первых вопросов — только проверка соединения и формата. Это не достаточная выборка для научных выводов.

Затем выполните полный LongMemEval-S (обычно 500 вопросов; время зависит от Mac и числа стратегий):

```bash
curl -X POST 'http://localhost:8080/api/benchmark/run?limit=500'
```

Можно вызвать только отдельные стратегии, например:

```bash
curl -X POST 'http://localhost:8080/api/benchmark/run?limit=500&strategies=recent-window&strategies=bm25-rag&strategies=dense-rag&strategies=hybrid-temporal-rag'
```

Для научного отчёта используйте полный набор, зафиксируйте точную версию модели, Ollama, настройки и дату запуска. Не делайте выводы по первым пяти примерам.

Файлы результата сохраняются в `results/`:

- `benchmark-summary-*.csv` — итог по стратегиям;
- `benchmark-by-type-*.csv` — метрики по типам вопросов;
- `benchmark-details-*.csv` — одна строка на question/strategy;
- `predictions-*.jsonl` — ответы модели, эталонные ответы, evidence IDs и выбранные сессии;
- `run-metadata-*.json` — SHA-256 датасета, модель, параметры контекста, runtime label, версии Java/Ollama, installed model digest/size, сведения о JVM и состояние runtime.

## 7. Сравнение F16 KV cache и оптимизированного режима

В Qwen3.5 GQA и RoPE уже встроены. Проект не пытается переписать checkpoint и не приписывает ему новые механизмы. Проверяется то, что реально можно включить в runtime Ollama: FlashAttention и 8-bit KV cache (если поддерживается установленной версией/backend).

### Режим A: reference F16 KV cache

1. Остановите Ollama menu-bar application, если оно уже запущено как сервис (иначе будет конфликт порта).
2. В отдельном Terminal запустите:

```bash
./scripts/ollama_baseline.sh
```

3. В другом Terminal запустите приложение с отдельной папкой результатов:

```bash
HDT_OUTPUT=results/f16 HDT_RUNTIME_LABEL=baseline-f16 ./run.sh
```

4. Запустите benchmark на полном наборе или одинаковом заранее зафиксированном подмножестве.

### Режим B: FlashAttention + Q8 KV cache

1. Остановите baseline Ollama (`Ctrl+C`) и приложение.
2. Запустите:

```bash
./scripts/ollama_optimized.sh
```

3. Запустите приложение:

```bash
HDT_OUTPUT=results/flash-q8 HDT_RUNTIME_LABEL=flashattention-q8 ./run.sh
```

4. Запустите **те же самые** вопросы, стратегии, модель, num_ctx и num_predict.

Сравните EM, token-F1, retrieval recall, prompt-eval/generation time, tokens/sec, wall latency и `size_vram` из `/api/health`. Если backend не поддерживает FlashAttention/Q8 KV cache, это должно быть видно из логов Ollama; в таком случае не называйте режим оптимизированным и не включайте его показатели как Q8.

Сравнение A/B должно менять только KV-cache/FlashAttention. Не меняйте одновременно размер модели, её квантование, контекст, prompt или набор вопросов.

## 8. Настройки и варианты модели

```bash
# другая модель (потребует ollama pull qwen3.5:2b)
HDT_LLM_MODEL=qwen3.5:2b ./run.sh

# меньший контекст для Mac с ограниченной памятью
HDT_NUM_CTX=8192 ./run.sh

# изменить число символов retrieval-контекста
HDT_MAX_CONTEXT_CHARS=24000 ./run.sh

# изменить число извлекаемых сессий
HDT_TOP_K=5 ./run.sh
```

Число токенов — не то же самое, что число символов. Параметр max-context-chars является прикладным ограничением предварительной упаковки, а `HDT_NUM_CTX` задаёт context window в Ollama.

## 9. Как трактовать научные результаты

1. Выберите одну модель Qwen3.5 и один режим runtime.
2. Сначала сравните стратегии памяти на одном и том же LongMemEval-S.
3. Выберите лучший метод по качеству (EM/F1/evidence recall), но учитывайте latency и контекстный бюджет.
4. Зафиксируйте лучшую стратегию и уже на ней сравните F16 KV cache против FlashAttention + Q8 KV cache.
5. Отдельно проверьте, что качество не ухудшилось за счёт ускорения/экономии памяти.
6. Повторите полный эксперимент минимум трижды после перезапуска приложения, а лучше 5 раз; сохраняйте каждый CSV и конфигурацию.

KV-cache ускоряет повторное использование ключей/значений во время autoregressive generation. Это не долговременная память пользователя. Долговременное сохранение фактов обеспечивается retrieval/summarization storage на уровне приложения.

## 10. Endpoints

- `GET /api/health` — Ollama availability, installed models, loaded model sizes / VRAM where exposed;
- `GET /api/strategies` — список стратегий;
- `POST /api/benchmark/run?limit=5` — запуск benchmark;
- `GET /api/benchmark/status` — статус;
- `POST /api/chat` — интерактивный запрос к Qwen с переданным memory context.

## 11. Протокол научного сравнения

Подробный пошаговый контроль факторов, режимов F16/Q8, повторов и пустая таблица результатов находятся в `EXPERIMENT_PROTOCOL_RU.md`. Обзор статей и терминов — в `RESEARCH_REVIEW_RU.md`.

## 12. Ограничения и честность отчёта

- Проект не обучает Qwen3.5 заново и не изменяет его веса.
- `recent-window` — приложение отбирает последние сессии; это не архитектурная Sliding Window Attention.
- Внутренний sparse attention не включён отдельным флагом в этом проекте.
- RoPE scaling не применяется: модель уже заявляет native context 262K; искусственно растягивать его в первом эксперименте не требуется.
- GQA уже присутствует в выбранной архитектуре.
- Локальные EM/F1 не заменяют официальную LongMemEval LLM-judge процедуру.
- Benchmark не доказывает эффективность полной Human Digital Twin системы и не измеряет catastrophic forgetting весов. Это эксперимент по retrieval/long-term conversational memory.
- Не загружайте реальные персональные чаты без согласия и обезличивания. Публичный benchmark не требует таких данных.

## Научные источники

Фактическая схема компонентов находится в `ARCHITECTURE_RU.md`. Полный разбор с классификацией методов и библиографией находится в `RESEARCH_REVIEW_RU.md`.
