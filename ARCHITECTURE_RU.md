# Архитектура реализованного HDT Context Memory Lab

Схема отражает фактические компоненты проекта и повторяет три стадии LongMemEval: **indexing / preparation → retrieval → reading**. Она не означает, что в проекте уже реализованы полноценный registry внешних нейросетей, маршрутизатор HDT или online fine-tuning весов.

```mermaid
flowchart TD
    A[LongMemEval-S JSON\n500 public examples] --> B[LongMemEvalLoader\nparse question, dates, sessions, evidence IDs]
    B --> C[MemoryChunk sessions]
    C --> D{Memory strategy}
    D --> E[Recent window]
    D --> F[BM25 lexical retrieval]
    D --> G[Dense retrieval\nnomic-embed-text]
    D --> H[Hybrid temporal retrieval\ndense + BM25 + recency + date]
    D --> I[Hierarchical summary\nQwen summary of older sessions]
    E --> J[Context packer]
    F --> J
    G --> J
    H --> J
    I --> J
    J --> K[Question + selected memory]
    K --> L[Qwen3.5-0.8B via Ollama]
    L --> M[Answer]
    M --> N[Local evaluator\nEM / token F1 / evidence recall]
    N --> O[CSV + JSONL results]
    P[Spring Boot dashboard / REST API] --> B
    P --> D
    P --> L
    Q[Ollama runtime settings\nF16 KV / FlashAttention + Q8 KV] -. A/B runtime comparison .-> L
```

## Components

| Component | Java class / location | Actual responsibility |
|---|---|---|
| Web dashboard | `src/main/resources/static/index.html` | Health check, selecting strategies, starting a benchmark, displaying progress, manual prompt test |
| REST API | `BenchmarkController` | Exposes health, strategy list, benchmark start and status |
| Background job | `BenchmarkJobService` | Runs a long benchmark outside the request thread and tracks job state |
| Dataset parser | `LongMemEvalLoader` | Reads question/session/evidence fields from official JSON |
| Memory unit | `MemoryChunk` | One historical session: ID, date, order, text |
| Memory selector | `MemoryStrategies` | Implements five app-level context selection methods |
| Lexical ranker | `TextRanker` | BM25 token scoring and cosine similarity helper |
| LLM gateway | `OllamaGateway` | Calls local Ollama chat/embed endpoints and captures timing/token/runtime information |
| Spring AI integration | `InteractiveController` | Provides a Spring AI `ChatClient` path for interactive model inspection |
| Evaluation | `BenchmarkRunner` | Calls the same LLM for each method, scores answers, writes CSV/JSONL |

## Boundary of the implemented system

Implemented now:
- local LLM call through Ollama;
- Spring AI ChatClient endpoint;
- open conversation-history benchmark loader;
- five selectable context-memory strategies;
- embedding and summary caches within one application process;
- background benchmark execution;
- per-question answer output and metrics;
- runtime F16 vs FlashAttention/Q8 KV cache scripts.

Not implemented yet:
- training or fine-tuning Qwen3.5 weights;
- EWC, LwF, GEM, A-GEM, DER, PACL+ in the Qwen conversational-memory benchmark;
- a production vector database (dense embeddings are cached in process memory during a run);
- a persistent HDT profile/fact store with user consent, audit and deletion controls;
- native sparse/sliding attention switches inside Qwen3.5;
- RoPE scaling or checkpoint conversion.

These exclusions are deliberate: they prevent the experiment from claiming functionality that is not in the code.
