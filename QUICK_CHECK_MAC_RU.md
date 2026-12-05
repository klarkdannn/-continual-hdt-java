# Быстрый запуск HDT Context Memory Lab на Mac

## Перед запуском

В первом терминале проверьте, что Ollama уже доступна:

```bash
curl -fsS http://localhost:11434/api/version
ollama ps
```

Не запускайте `ollama serve` повторно, если API отвечает.

## Терминал 1 — приложение

```bash
cd ~/Documents/Development/hdt-context-memory-java
./check_environment.sh
mvn test
HDT_NUM_CTX=8192 HDT_APP_JVM_ARGS='-Xms256m -Xmx1536m -XX:+UseG1GC' ./run.sh
```

Оставьте приложение работающим.

## Терминал 2 — две проверки подряд

```bash
cd ~/Documents/Development/hdt-context-memory-java
./scripts/run_5to10_min_check.sh
```

Что выполняется:

1. Все 500 вопросов: retrieval-only Recent Window и BM25, без генерации Qwen.
2. 2 вопроса из каждой категории: Qwen end-to-end для Recent Window, BM25, Dense RAG и Hybrid Temporal RAG.
3. Hierarchical Summary намеренно пропущен в коротком тесте: в пилоте подготовка его сводок занимала в среднем около 127 секунд на вопрос.

## Контроль процесса

```bash
curl -s http://localhost:8080/api/benchmark/status | python3 -m json.tool
```

## Где результаты

```bash
ls -lt results | head -30
```

Полный LLM benchmark на 500 вопросах не рассчитан на 5–10 минут. Короткий профиль — это полный retrieval-аудит датасета плюс end-to-end проверка сбалансированной выборки.
