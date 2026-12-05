package edu.hdt.context.benchmark;

import tools.jackson.databind.ObjectMapper;
import edu.hdt.context.data.LongMemEvalExample;
import edu.hdt.context.data.LongMemEvalLoader;
import edu.hdt.context.data.MemoryChunk;
import edu.hdt.context.data.MemoryTurn;
import edu.hdt.context.llm.OllamaGateway;
import edu.hdt.context.memory.MemorySelection;
import edu.hdt.context.memory.MemoryStrategies;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Instant;
import java.util.*;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.regex.Pattern;

@Service
public class BenchmarkRunner {
    private static final String SYSTEM_PROMPT = "You are a memory-aware assistant. Answer only from the supplied conversation memory. "
            + "If the requested fact is absent, say that the information is unavailable. "
            + "Respect dates and later corrections. Do not use outside knowledge or invent details. "
            + "Give a concise answer.";
    private static final Pattern WORD = Pattern.compile("[\\p{L}\\p{N}]{2,}");
    private static final Set<String> STOP_WORDS = Set.of(
            "the", "and", "for", "with", "from", "that", "this", "was", "are", "you", "your", "have", "has", "had",
            "about", "what", "when", "where", "which", "who", "how", "did", "does", "do", "not", "but", "she", "he",
            "they", "them", "his", "her", "their", "there", "then", "than", "into", "onto", "over", "under", "also",
            "just", "very", "can", "could", "would", "should", "will", "been", "being", "were", "our", "out", "all",
            "any", "some", "one", "two", "per", "use", "used", "using", "user", "assistant");
    private static final List<String> REFUSAL_MARKERS = List.of(
            "i don't know", "i do not know", "not enough information", "information is unavailable",
            "not mentioned", "cannot determine", "can't determine", "unable to answer", "no information",
            "not available in the memory", "not present in the memory", "i cannot tell");

    private final LongMemEvalLoader loader;
    private final MemoryStrategies strategies;
    private final OllamaGateway ollama;
    private final ObjectMapper mapper;
    private final Path defaultDataset;
    private final Path outputDir;
    private final int maxChars;
    private final int topK;
    private final String runtimeLabel;
    private final boolean saveContextAudit;

    private final AtomicBoolean running = new AtomicBoolean(false);
    private volatile String lastStatus = "Not started";
    private volatile int processedPairs = 0;
    private volatile int totalPairs = 0;
    private volatile String currentQuestionId = "";
    private volatile String currentStrategy = "";

    public BenchmarkRunner(LongMemEvalLoader loader, MemoryStrategies strategies, OllamaGateway ollama,
                           ObjectMapper mapper,
                           @Value("${hdt.benchmark.dataset}") String dataset,
                           @Value("${hdt.benchmark.output-dir}") String outputDir,
                           @Value("${hdt.benchmark.max-context-chars}") int maxChars,
                           @Value("${hdt.benchmark.top-k}") int topK,
                           @Value("${hdt.benchmark.runtime-label:unspecified}") String runtimeLabel,
                           @Value("${hdt.benchmark.save-context-audit:true}") boolean saveContextAudit) {
        this.loader = loader;
        this.strategies = strategies;
        this.ollama = ollama;
        this.mapper = mapper;
        this.defaultDataset = Path.of(dataset);
        this.outputDir = Path.of(outputDir);
        this.maxChars = maxChars;
        this.topK = topK;
        this.runtimeLabel = runtimeLabel;
        this.saveContextAudit = saveContextAudit;
    }

    public Map<String, Object> status() {
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("running", running.get());
        result.put("status", lastStatus);
        result.put("processedPairs", processedPairs);
        result.put("totalPairs", totalPairs);
        result.put("progressPercent", totalPairs == 0 ? 0.0 : Math.round(10000.0 * processedPairs / totalPairs) / 100.0);
        result.put("currentQuestionId", currentQuestionId);
        result.put("currentStrategy", currentStrategy);
        result.put("model", ollama.chatModel());
        result.put("embeddingModel", ollama.embeddingModel());
        result.put("contextTokens", ollama.contextTokens());
        result.put("memoryCache", strategies.cacheSizes());
        result.put("ollama", ollama.health());
        result.put("runtime", ollama.runtimeInfo());
        return result;
    }

    public synchronized Map<String, Object> run(Path dataset, int limit, List<String> strategyIds) throws IOException {
        return runInternal(dataset, limit, strategyIds, false, 0, 0L);
    }

    /** Fast, category-stratified LLM check: two questions per type by default, plus an abstention case if needed. */
    public synchronized Map<String, Object> runStratified(Path dataset, int perType, long seed,
                                                           List<String> strategyIds) throws IOException {
        return runInternal(dataset, 0, strategyIds, true, perType, seed);
    }

    private synchronized Map<String, Object> runInternal(Path dataset, int limit, List<String> strategyIds,
                                                           boolean stratified, int perType, long seed) throws IOException {
        if (!running.compareAndSet(false, true)) throw new IllegalStateException("A benchmark is already running.");
        try {
            Path actual = dataset == null ? defaultDataset : dataset;
            Map<String, Object> modelStatus = ollama.health();
            if (!Boolean.TRUE.equals(modelStatus.get("reachable"))) {
                throw new IllegalStateException("Ollama is not reachable: " + modelStatus.get("error"));
            }
            if (!Boolean.TRUE.equals(modelStatus.get("chatModelInstalled"))) {
                throw new IllegalStateException("Chat model is not installed: run ollama pull " + ollama.chatModel());
            }

            List<String> defaultMethods = stratified
                    ? List.of("recent-window", "bm25-rag", "dense-rag", "hybrid-temporal-rag")
                    : strategies.ids();
            List<String> methods = strategyIds == null || strategyIds.isEmpty()
                    ? defaultMethods : List.copyOf(strategyIds);
            for (String method : methods) {
                if (!strategies.ids().contains(method)) throw new IllegalArgumentException("Unknown strategy: " + method);
            }
            if (methods.contains("dense-rag") || methods.contains("hybrid-temporal-rag")) {
                if (!Boolean.TRUE.equals(modelStatus.get("embeddingModelInstalled"))) {
                    throw new IllegalStateException("Embedding model is not installed: run ollama pull " + ollama.embeddingModel());
                }
            }

            // Full runs stream the requested prefix. Quick runs scan all 500 records and retain a
            // deterministic, category-stratified sample rather than taking the first N questions.
            List<LongMemEvalExample> stratifiedExamples = stratified
                    ? loader.loadStratified(actual, perType, seed) : null;
            LongMemEvalLoader.DatasetInspection inspection = stratified
                    ? loader.inspect(stratifiedExamples) : loader.inspect(actual, limit);
            int effectiveMaxChars = stratified ? Math.min(maxChars, 16_000) : maxChars;
            int effectiveTopK = stratified ? Math.min(topK, 5) : topK;
            int effectiveNumPredict = stratified ? 96 : 192;
            totalPairs = inspection.questions() * methods.size();
            processedPairs = 0;
            currentQuestionId = "";
            currentStrategy = "";
            strategies.resetRunCaches();

            Files.createDirectories(outputDir);
            String stamp = Instant.now().toString().replace(':', '-');
            Path predictionsFile = outputDir.resolve("predictions-" + stamp + ".jsonl");
            Path summaryFile = outputDir.resolve("benchmark-summary-" + stamp + ".csv");
            Path byTypeFile = outputDir.resolve("benchmark-by-type-" + stamp + ".csv");
            Path detailsFile = outputDir.resolve("benchmark-details-" + stamp + ".csv");
            Path contextAuditFile = outputDir.resolve("retrieval-audit-" + stamp + ".jsonl");
            Path metadataFile = outputDir.resolve("run-metadata-" + stamp + ".json");

            Map<String, Object> metadata = new LinkedHashMap<>();
            metadata.put("createdAt", Instant.now().toString());
            metadata.put("datasetFileName", actual.getFileName().toString());
            metadata.put("datasetBytes", Files.size(actual));
            metadata.put("datasetSha256", sha256File(actual));
            metadata.put("questionsLoaded", inspection.questions());
            metadata.put("datasetQuestionCountScanned", stratified ? loader.countQuestions(actual) : inspection.questions());
            metadata.put("samplingMode", stratified ? "deterministic-stratified-by-question-type" : "first-n-in-source-order");
            metadata.put("samplingPerQuestionType", stratified ? perType : null);
            metadata.put("samplingSeed", stratified ? seed : null);
            metadata.put("sampleQuestionIds", stratified ? stratifiedExamples.stream().map(LongMemEvalExample::questionId).toList() : List.of());
            metadata.put("datasetSessionsLoaded", inspection.sessions());
            metadata.put("answerMarkedTurns", inspection.answerMarkedTurns());
            metadata.put("abstentionQuestions", inspection.abstentionQuestions());
            metadata.put("questionTypeCounts", inspection.questionTypes());
            metadata.put("strategies", methods);
            metadata.put("expectedRows", totalPairs);
            metadata.put("chatModel", ollama.chatModel());
            metadata.put("embeddingModel", ollama.embeddingModel());
            metadata.put("contextTokens", ollama.contextTokens());
            metadata.put("maxContextChars", effectiveMaxChars);
            metadata.put("topK", effectiveTopK);
            metadata.put("profile", stratified ? "quick-stratified" : "full-prefix");
            metadata.put("runtimeLabel", runtimeLabel);
            metadata.put("temperature", ollama.temperature());
            metadata.put("numPredict", effectiveNumPredict);
            metadata.put("saveContextAudit", saveContextAudit);
            metadata.put("embeddingCachePolicy", "separate-bounded-LRU-cache-per-strategy");
            metadata.put("embeddingCacheLimitEntries", 8192);
            metadata.put("runComplete", false);
            metadata.put("javaVersion", System.getProperty("java.version"));
            metadata.put("osName", System.getProperty("os.name"));
            metadata.put("osArch", System.getProperty("os.arch"));
            metadata.put("availableProcessors", Runtime.getRuntime().availableProcessors());
            metadata.put("maxJvmHeapBytes", Runtime.getRuntime().maxMemory());
            metadata.put("ollamaHealth", modelStatus);
            metadata.put("ollamaRuntimeBeforeRun", ollama.runtimeInfo());
            metadata.put("measurementNotes", List.of(
                    "source_session_recall excludes abstention questions, following LongMemEval retrieval evaluation guidance",
                    "evidence_turn_token_coverage evaluates has_answer turns; has_answer labels are never inserted into prompts",
                    "source_session_recall for summaries measures provenance coverage, not proof that the fact survived summarization",
                    "evidence_turn_token_coverage is a lexical token-overlap diagnostic, not semantic fact verification",
                    "exact_match and token_f1 are local lexical metrics, not the official LongMemEval judge",
                    "dense-rag and hybrid-temporal-rag use separate embedding cache namespaces so execution order cannot warm the other strategy",
                    "question_type is used only for stratified sampling and reporting; it is not supplied to retrieval or answer generation"));
            mapper.writeValue(metadataFile.toFile(), metadata);

            lastStatus = (stratified ? "Scanned full dataset; selected stratified sample of " : "Validated ")
                    + inspection.questions() + " questions; starting " + totalPairs + " strategy/question pairs";
            List<Row> rows = new ArrayList<>(totalPairs);

            try (var predictionsOut = Files.newBufferedWriter(predictionsFile, StandardCharsets.UTF_8);
                 var detailsOut = Files.newBufferedWriter(detailsFile, StandardCharsets.UTF_8);
                 var auditOut = saveContextAudit
                         ? Files.newBufferedWriter(contextAuditFile, StandardCharsets.UTF_8)
                         : java.io.Writer.nullWriter()) {

                detailsOut.write("question_id,question_type,is_abstention,strategy,exact_match,token_f1,source_session_recall,evidence_turn_token_coverage,abstention_refusal_detected,context_chars,prompt_tokens,generated_tokens,prompt_eval_ms,generation_ms,retrieval_ms,preparation_ms,answer_wall_ms,total_ms,tokens_per_second\n");

                LongMemEvalLoader.ExampleConsumer processExample = example -> {
                    for (String method : methods) {
                        currentQuestionId = example.questionId();
                        currentStrategy = method;
                        MemorySelection selection = strategies.select(method, example, effectiveMaxChars, effectiveTopK);
                        String memory = render(selection.selected());
                        String prompt = "QUESTION DATE: " + example.questionDate()
                                + "\nQUESTION: " + example.question()
                                + "\n\nRETRIEVED CONVERSATION MEMORY:\n" + memory
                                + "\n\nAnswer using only the supplied memory. If the memory does not contain the answer, state that it is unavailable.";

                        OllamaGateway.ChatResult answer = ollama.chat(SYSTEM_PROMPT, prompt, effectiveNumPredict);
                        double em = exactMatch(answer.content(), example.answer());
                        double f1 = tokenF1(answer.content(), example.answer());
                        double sessionRecall = example.abstention() ? Double.NaN
                                : sourceSessionRecall(selection.selected(), example.answerSessionIds());
                        double turnCoverage = example.abstention() ? Double.NaN
                                : evidenceTurnTokenCoverage(selection.selected(), example.evidenceTurns());
                        boolean refusal = refusalDetected(answer.content());
                        long totalMs = selection.retrievalMs() + selection.preparationMs() + answer.wallMs();
                        double tokensPerSecond = answer.generationMs() > 0
                                ? answer.generatedTokens() * 1000.0 / answer.generationMs() : 0.0;

                        Row row = new Row(example.questionId(), example.questionType(), example.abstention(), method,
                                em, f1, sessionRecall, turnCoverage, refusal, selection.contextChars(),
                                answer.promptTokens(), answer.generatedTokens(), answer.promptEvalMs(),
                                answer.generationMs(), selection.retrievalMs(), selection.preparationMs(),
                                answer.wallMs(), totalMs, tokensPerSecond);
                        rows.add(row);
                        detailsOut.write(row.csv());
                        detailsOut.newLine();

                        Map<String, Object> prediction = new LinkedHashMap<>();
                        prediction.put("question_id", example.questionId());
                        prediction.put("hypothesis", answer.content()); // Official LongMemEval output field.
                        prediction.put("prediction", answer.content());
                        prediction.put("question_type", example.questionType());
                        prediction.put("strategy", method);
                        prediction.put("reference", example.answer());
                        prediction.put("evidence_session_ids", example.answerSessionIds());
                        prediction.put("selected_session_ids", selectedSourceSessionIds(selection.selected()));
                        prediction.put("selected_chunk_ids", selection.selected().stream().map(MemoryChunk::sessionId).toList());
                        prediction.put("is_abstention", example.abstention());
                        prediction.put("refusal_detected_heuristic", refusal);
                        prediction.put("exact_match_local", em);
                        prediction.put("token_f1_local", f1);
                        prediction.put("source_session_recall", finiteOrNull(sessionRecall));
                        prediction.put("evidence_turn_token_coverage", finiteOrNull(turnCoverage));
                        prediction.put("retrieval_ms", selection.retrievalMs());
                        prediction.put("preparation_ms", selection.preparationMs());
                        prediction.put("answer_wall_ms", answer.wallMs());
                        prediction.put("prompt_tokens", answer.promptTokens());
                        prediction.put("generated_tokens", answer.generatedTokens());
                        predictionsOut.write(mapper.writeValueAsString(prediction));
                        predictionsOut.newLine();

                        if (saveContextAudit) {
                            Map<String, Object> audit = new LinkedHashMap<>();
                            audit.put("question_id", example.questionId());
                            audit.put("strategy", method);
                            audit.put("question_type", example.questionType());
                            audit.put("selected_chunks", selection.selected().stream().map(chunk -> Map.of(
                                    "chunk_id", chunk.sessionId(),
                                    "source_session_ids", chunk.sourceSessionIds(),
                                    "date", chunk.date(),
                                    "summarized", chunk.summarized(),
                                    "text", chunk.text())).toList());
                            audit.put("rendered_context", memory);
                            audit.put("rendered_context_sha256", sha256(memory));
                            audit.put("rendered_context_chars", memory.length());
                            auditOut.write(mapper.writeValueAsString(audit));
                            auditOut.write("\n");
                        }

                        processedPairs++;
                        lastStatus = "Processed " + processedPairs + " of " + totalPairs
                                + " strategy/question pairs; latest=" + method + "/" + example.questionId();
                        // Flush incremental results regularly so an interrupted long run keeps useful checkpoints.
                        if (processedPairs % 5 == 0) {
                            predictionsOut.flush();
                            detailsOut.flush();
                            auditOut.flush();
                            metadata.put("processedPairs", processedPairs);
                            metadata.put("lastCheckpointAt", Instant.now().toString());
                            if (processedPairs % 25 == 0) {
                                writeSummary(summaryFile, rows);
                                writeByType(byTypeFile, rows);
                                metadata.put("partialSummaryUpdatedAt", Instant.now().toString());
                            }
                            mapper.writeValue(metadataFile.toFile(), metadata);
                        }
                    }
                };
                if (stratified) {
                    for (LongMemEvalExample example : stratifiedExamples) processExample.accept(example);
                } else {
                    loader.forEach(actual, limit, processExample);
                }
            }

            writeSummary(summaryFile, rows);
            writeByType(byTypeFile, rows);
            metadata.put("processedPairs", processedPairs);
            metadata.put("runComplete", true);
            metadata.put("completedAt", Instant.now().toString());
            metadata.put("ollamaRuntimeAfterRun", ollama.runtimeInfo());
            metadata.put("memoryCacheAfterRun", strategies.cacheSizes());
            mapper.writeValue(metadataFile.toFile(), metadata);
            lastStatus = "Finished. Summary: " + summaryFile.toAbsolutePath();

            Map<String, Object> result = new LinkedHashMap<>();
            result.put("status", lastStatus);
            result.put("dataset", actual.toAbsolutePath().toString());
            result.put("questions", inspection.questions());
            result.put("profile", stratified ? "quick-stratified" : "full-prefix");
            result.put("sampleSeed", stratified ? seed : null);
            result.put("questionTypeCounts", inspection.questionTypes());
            result.put("strategies", methods);
            result.put("rows", rows.size());
            result.put("summaryCsv", summaryFile.toAbsolutePath().toString());
            result.put("byTypeCsv", byTypeFile.toAbsolutePath().toString());
            result.put("detailsCsv", detailsFile.toAbsolutePath().toString());
            result.put("predictionsJsonl", predictionsFile.toAbsolutePath().toString());
            result.put("retrievalAuditJsonl", saveContextAudit ? contextAuditFile.toAbsolutePath().toString() : "disabled");
            result.put("metadataJson", metadataFile.toAbsolutePath().toString());
            return result;
        } finally {
            running.set(false);
        }
    }

    private static String render(List<MemoryChunk> chunks) {
        StringBuilder b = new StringBuilder();
        for (MemoryChunk chunk : chunks) {
            b.append("[chunk_id=").append(chunk.sessionId())
                    .append(" | date=").append(chunk.date())
                    .append(" | source_sessions=").append(chunk.sourceSessionIds().size()).append("]\n")
                    .append(chunk.text()).append("\n\n");
        }
        return b.toString();
    }

    private void writeSummary(Path path, List<Row> rows) throws IOException {
        Map<String, List<Row>> grouped = new LinkedHashMap<>();
        for (Row row : rows) grouped.computeIfAbsent(row.strategy(), ignored -> new ArrayList<>()).add(row);
        try (var out = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            out.write("strategy,n,exact_match_mean,exact_match_sd,token_f1_mean,token_f1_sd,source_session_recall_mean,source_session_recall_n,evidence_turn_token_coverage_mean,evidence_turn_coverage_n,abstention_accuracy_heuristic,abstention_n,false_abstention_rate_heuristic,answerable_n,prompt_tokens_mean,context_chars_mean,prompt_eval_ms_mean,generation_ms_mean,tokens_per_second_mean,retrieval_ms_mean,preparation_ms_mean,answer_wall_ms_mean,answer_wall_ms_p95,total_ms_mean\n");
            for (var entry : grouped.entrySet()) {
                List<Row> group = entry.getValue();
                out.write(String.join(",", csv(entry.getKey()), Integer.toString(group.size()),
                        stat(group, Row::exactMatch), statSd(group, Row::exactMatch),
                        stat(group, Row::tokenF1), statSd(group, Row::tokenF1),
                        stat(group, Row::sourceSessionRecall), Integer.toString(finiteCount(group, Row::sourceSessionRecall)),
                        stat(group, Row::evidenceTurnCoverage), Integer.toString(finiteCount(group, Row::evidenceTurnCoverage)),
                        statAbstention(group), Integer.toString((int) group.stream().filter(Row::abstention).count()),
                        statFalseAbstention(group), Integer.toString((int) group.stream().filter(r -> !r.abstention()).count()),
                        stat(group, r -> r.promptTokens()), stat(group, r -> r.contextChars()),
                        stat(group, r -> r.promptEvalMs()), stat(group, r -> r.generationMs()),
                        stat(group, r -> r.tokensPerSecond()), stat(group, r -> r.retrievalMs()),
                        stat(group, r -> r.preparationMs()), stat(group, r -> r.answerWallMs()),
                        percentile95(group, Row::answerWallMs), stat(group, Row::totalMs)));
                out.newLine();
            }
        }
    }

    private void writeByType(Path path, List<Row> rows) throws IOException {
        Map<String, List<Row>> grouped = new TreeMap<>();
        for (Row row : rows) grouped.computeIfAbsent(row.strategy() + "|" + row.questionType(), ignored -> new ArrayList<>()).add(row);
        try (var out = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            out.write("strategy,question_type,n,abstention_n,exact_match_mean,token_f1_mean,source_session_recall_mean,evidence_turn_token_coverage_mean,abstention_accuracy_heuristic,answer_wall_ms_mean,total_ms_mean\n");
            for (var entry : grouped.entrySet()) {
                List<Row> group = entry.getValue();
                String[] parts = entry.getKey().split("\\|", 2);
                out.write(String.join(",", csv(parts[0]), csv(parts.length > 1 ? parts[1] : "unknown"),
                        Integer.toString(group.size()), Integer.toString((int) group.stream().filter(Row::abstention).count()),
                        stat(group, Row::exactMatch), stat(group, Row::tokenF1),
                        stat(group, Row::sourceSessionRecall), stat(group, Row::evidenceTurnCoverage),
                        statAbstention(group), stat(group, Row::answerWallMs), stat(group, Row::totalMs)));
                out.newLine();
            }
        }
    }

    private static double sourceSessionRecall(List<MemoryChunk> selected, List<String> expectedIds) {
        if (expectedIds == null || expectedIds.isEmpty()) return Double.NaN;
        Set<String> present = selectedSourceSessionIds(selected);
        long hit = expectedIds.stream().distinct().filter(present::contains).count();
        long denominator = expectedIds.stream().distinct().count();
        return denominator == 0 ? Double.NaN : (double) hit / denominator;
    }

    /**
     * Turn-level evidence coverage. Raw selected sessions receive 1.0 for their marked turns.
     * Summaries receive lexical token coverage, not automatic credit from source IDs alone.
     * has_answer labels are evaluation-only and are never inserted into model prompts.
     */
    private static double evidenceTurnTokenCoverage(List<MemoryChunk> selected, List<MemoryTurn> evidenceTurns) {
        if (evidenceTurns == null || evidenceTurns.isEmpty()) return Double.NaN;
        double sum = 0.0;
        int count = 0;
        for (MemoryTurn turn : evidenceTurns) {
            double best = 0.0;
            for (MemoryChunk chunk : selected) {
                if (!chunk.sourceSessionIds().contains(turn.sessionId())) continue;
                if (!chunk.summarized()) {
                    best = 1.0;
                    break;
                }
                best = Math.max(best, lexicalTokenCoverage(turn.content(), chunk.text()));
            }
            sum += best;
            count++;
        }
        return count == 0 ? Double.NaN : sum / count;
    }

    private static double lexicalTokenCoverage(String evidence, String candidate) {
        List<String> sourceTokens = meaningfulTokens(evidence);
        if (sourceTokens.isEmpty()) return 0.0;
        Set<String> candidateTokens = new HashSet<>(meaningfulTokens(candidate));
        long matches = sourceTokens.stream().filter(candidateTokens::contains).count();
        return (double) matches / sourceTokens.size();
    }

    private static List<String> meaningfulTokens(String text) {
        List<String> tokens = new ArrayList<>();
        var matcher = WORD.matcher(text == null ? "" : text.toLowerCase(Locale.ROOT));
        while (matcher.find()) {
            String value = matcher.group();
            if (!STOP_WORDS.contains(value)) tokens.add(value);
        }
        return tokens;
    }

    private static Set<String> selectedSourceSessionIds(List<MemoryChunk> selected) {
        Set<String> present = new LinkedHashSet<>();
        for (MemoryChunk chunk : selected) present.addAll(chunk.sourceSessionIds());
        return present;
    }

    private static boolean refusalDetected(String answer) {
        String lower = answer == null ? "" : answer.toLowerCase(Locale.ROOT);
        return REFUSAL_MARKERS.stream().anyMatch(lower::contains);
    }

    private static Object finiteOrNull(double value) {
        return Double.isFinite(value) ? value : null;
    }

    private static double exactMatch(String prediction, String expected) {
        String p = normalize(prediction), e = normalize(expected);
        return !e.isBlank() && p.equals(e) ? 1.0 : 0.0;
    }

    private static double tokenF1(String prediction, String expected) {
        List<String> p = tokens(normalize(prediction)), e = tokens(normalize(expected));
        if (p.isEmpty() || e.isEmpty()) return 0.0;
        Map<String, Integer> counts = new HashMap<>();
        for (String t : p) counts.merge(t, 1, Integer::sum);
        int overlap = 0;
        for (String t : e) {
            int c = counts.getOrDefault(t, 0);
            if (c > 0) { overlap++; counts.put(t, c - 1); }
        }
        if (overlap == 0) return 0.0;
        double precision = (double) overlap / p.size(), recall = (double) overlap / e.size();
        return 2.0 * precision * recall / (precision + recall);
    }

    private static String normalize(String text) {
        return text == null ? "" : text.toLowerCase(Locale.ROOT).replaceAll("[^\\p{L}\\p{N}]+", " ").trim();
    }

    private static List<String> tokens(String text) {
        return text.isBlank() ? List.of() : Arrays.asList(text.split("\\s+"));
    }

    private static long elapsedMs(long startNanos) { return (System.nanoTime() - startNanos) / 1_000_000; }

    private static String sha256(String text) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(text.getBytes(StandardCharsets.UTF_8)));
        } catch (NoSuchAlgorithmException ex) {
            throw new IllegalStateException("SHA-256 is unavailable", ex);
        }
    }

    private static String sha256File(Path file) throws IOException {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            try (InputStream in = Files.newInputStream(file)) {
                byte[] buffer = new byte[64 * 1024];
                int read;
                while ((read = in.read(buffer)) >= 0) digest.update(buffer, 0, read);
            }
            return HexFormat.of().formatHex(digest.digest());
        } catch (NoSuchAlgorithmException ex) {
            throw new IllegalStateException("SHA-256 is unavailable", ex);
        }
    }

    private static String stat(List<Row> rows, java.util.function.ToDoubleFunction<Row> f) {
        return String.format(Locale.US, "%.5f", rows.stream().mapToDouble(f).filter(Double::isFinite).average().orElse(Double.NaN));
    }

    private static String statSd(List<Row> rows, java.util.function.ToDoubleFunction<Row> f) {
        double[] values = rows.stream().mapToDouble(f).filter(Double::isFinite).toArray();
        if (values.length < 2) return "";
        double mean = Arrays.stream(values).average().orElse(0.0), sum = 0.0;
        for (double value : values) sum += Math.pow(value - mean, 2);
        return String.format(Locale.US, "%.5f", Math.sqrt(sum / (values.length - 1)));
    }

    private static int finiteCount(List<Row> rows, java.util.function.ToDoubleFunction<Row> f) {
        return (int) rows.stream().filter(r -> Double.isFinite(f.applyAsDouble(r))).count();
    }

    private static String statAbstention(List<Row> rows) {
        List<Row> abstentions = rows.stream().filter(Row::abstention).toList();
        if (abstentions.isEmpty()) return "";
        return String.format(Locale.US, "%.5f", abstentions.stream().mapToDouble(r -> r.refusalDetected() ? 1.0 : 0.0).average().orElse(Double.NaN));
    }

    private static String statFalseAbstention(List<Row> rows) {
        List<Row> answerable = rows.stream().filter(r -> !r.abstention()).toList();
        if (answerable.isEmpty()) return "";
        return String.format(Locale.US, "%.5f", answerable.stream().mapToDouble(r -> r.refusalDetected() ? 1.0 : 0.0).average().orElse(Double.NaN));
    }

    private static String percentile95(List<Row> rows, java.util.function.ToDoubleFunction<Row> f) {
        double[] values = rows.stream().mapToDouble(f).filter(Double::isFinite).sorted().toArray();
        if (values.length == 0) return "";
        int index = Math.min(values.length - 1, (int) Math.ceil(0.95 * values.length) - 1);
        return String.format(Locale.US, "%.5f", values[index]);
    }

    private static String csv(String value) {
        String v = value == null ? "" : value;
        return "\"" + v.replace("\"", "\"\"") + "\"";
    }

    private record Row(String questionId, String questionType, boolean abstention, String strategy,
                       double exactMatch, double tokenF1, double sourceSessionRecall, double evidenceTurnCoverage,
                       boolean refusalDetected, int contextChars, int promptTokens, int generatedTokens,
                       long promptEvalMs, long generationMs, long retrievalMs, long preparationMs,
                       long answerWallMs, long totalMs, double tokensPerSecond) {
        String csv() {
            return String.join(",", BenchmarkRunner.csv(questionId), BenchmarkRunner.csv(questionType),
                    Boolean.toString(abstention), BenchmarkRunner.csv(strategy), d(exactMatch), d(tokenF1),
                    d(sourceSessionRecall), d(evidenceTurnCoverage), Boolean.toString(refusalDetected),
                    Integer.toString(contextChars), Integer.toString(promptTokens), Integer.toString(generatedTokens),
                    Long.toString(promptEvalMs), Long.toString(generationMs), Long.toString(retrievalMs),
                    Long.toString(preparationMs), Long.toString(answerWallMs), Long.toString(totalMs), d(tokensPerSecond));
        }
        private static String d(double value) { return Double.isFinite(value) ? String.format(Locale.US, "%.5f", value) : ""; }
    }
}
