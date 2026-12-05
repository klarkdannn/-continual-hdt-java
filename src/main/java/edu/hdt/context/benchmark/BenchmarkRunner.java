package edu.hdt.context.benchmark;

import tools.jackson.databind.ObjectMapper;
import edu.hdt.context.data.LongMemEvalExample;
import edu.hdt.context.data.LongMemEvalLoader;
import edu.hdt.context.data.MemoryChunk;
import edu.hdt.context.llm.OllamaGateway;
import edu.hdt.context.memory.MemorySelection;
import edu.hdt.context.memory.MemoryStrategies;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.io.InputStream;
import java.util.*;
import java.util.concurrent.atomic.AtomicBoolean;

@Service
public class BenchmarkRunner {
    private final LongMemEvalLoader loader;
    private final MemoryStrategies strategies;
    private final OllamaGateway ollama;
    private final ObjectMapper mapper;
    private final Path defaultDataset;
    private final Path outputDir;
    private final int maxChars;
    private final int topK;
    private final String runtimeLabel;
    private final AtomicBoolean running = new AtomicBoolean(false);
    private volatile String lastStatus = "Not started";

    public BenchmarkRunner(LongMemEvalLoader loader, MemoryStrategies strategies, OllamaGateway ollama,
                           ObjectMapper mapper,
                           @Value("${hdt.benchmark.dataset}") String dataset,
                           @Value("${hdt.benchmark.output-dir}") String outputDir,
                           @Value("${hdt.benchmark.max-context-chars}") int maxChars,
                           @Value("${hdt.benchmark.top-k}") int topK,
                           @Value("${hdt.benchmark.runtime-label:unspecified}") String runtimeLabel) {
        this.loader = loader;
        this.strategies = strategies;
        this.ollama = ollama;
        this.mapper = mapper;
        this.defaultDataset = Path.of(dataset);
        this.outputDir = Path.of(outputDir);
        this.maxChars = maxChars;
        this.topK = topK;
        this.runtimeLabel = runtimeLabel;
    }

    public Map<String, Object> status() {
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("running", running.get());
        result.put("status", lastStatus);
        result.put("model", ollama.chatModel());
        result.put("embeddingModel", ollama.embeddingModel());
        result.put("contextTokens", ollama.contextTokens());
        result.put("ollama", ollama.health());
        result.put("runtime", ollama.runtimeInfo());
        return result;
    }

    public synchronized Map<String, Object> run(Path dataset, int limit, List<String> strategyIds) throws IOException {
        if (!running.compareAndSet(false, true)) throw new IllegalStateException("A benchmark is already running.");
        try {
            Path actual = dataset == null ? defaultDataset : dataset;
            Map<String, Object> modelStatus = ollama.health();
            if (!Boolean.TRUE.equals(modelStatus.get("reachable"))) {
                throw new IllegalStateException("Ollama is not reachable at " + modelStatus.get("error"));
            }
            if (!Boolean.TRUE.equals(modelStatus.get("chatModelInstalled"))) {
                throw new IllegalStateException("Chat model is not installed: run ollama pull " + ollama.chatModel());
            }
            List<LongMemEvalExample> examples = loader.load(actual, limit);
            List<String> methods = strategyIds == null || strategyIds.isEmpty() ? strategies.ids() : List.copyOf(strategyIds);
            for (String method : methods) {
                if (!strategies.ids().contains(method)) throw new IllegalArgumentException("Unknown strategy: " + method);
            }
            if (methods.contains("dense-rag") || methods.contains("hybrid-temporal-rag")) {
                if (!Boolean.TRUE.equals(modelStatus.get("embeddingModelInstalled"))) {
                    throw new IllegalStateException("Embedding model is not installed: run ollama pull " + ollama.embeddingModel());
                }
            }
            Files.createDirectories(outputDir);
            String stamp = Instant.now().toString().replace(':', '-');
            Path jsonl = outputDir.resolve("predictions-" + stamp + ".jsonl");
            Path csv = outputDir.resolve("benchmark-summary-" + stamp + ".csv");
            Path byType = outputDir.resolve("benchmark-by-type-" + stamp + ".csv");
            Path details = outputDir.resolve("benchmark-details-" + stamp + ".csv");
            Path metadata = outputDir.resolve("run-metadata-" + stamp + ".json");
            Map<String, Object> runMetadata = new LinkedHashMap<>();
            runMetadata.put("createdAt", Instant.now().toString());
            runMetadata.put("datasetFileName", actual.getFileName().toString());
            runMetadata.put("datasetBytes", Files.size(actual));
            runMetadata.put("datasetSha256", sha256File(actual));
            runMetadata.put("questionsLoaded", examples.size());
            runMetadata.put("strategies", methods);
            runMetadata.put("chatModel", ollama.chatModel());
            runMetadata.put("embeddingModel", ollama.embeddingModel());
            runMetadata.put("contextTokens", ollama.contextTokens());
            runMetadata.put("maxContextChars", maxChars);
            runMetadata.put("topK", topK);
            runMetadata.put("runtimeLabel", runtimeLabel);
            runMetadata.put("temperature", ollama.temperature());
            runMetadata.put("numPredict", 192);
            runMetadata.put("javaVersion", System.getProperty("java.version"));
            runMetadata.put("osName", System.getProperty("os.name"));
            runMetadata.put("osArch", System.getProperty("os.arch"));
            runMetadata.put("availableProcessors", Runtime.getRuntime().availableProcessors());
            runMetadata.put("maxJvmHeapBytes", Runtime.getRuntime().maxMemory());
            runMetadata.put("ollamaHealth", modelStatus);
            runMetadata.put("ollamaRuntimeBeforeRun", ollama.runtimeInfo());
            mapper.writeValue(metadata.toFile(), runMetadata);
            lastStatus = "Loaded " + examples.size() + " LongMemEval examples from " + actual.toAbsolutePath();
            List<Row> rows = new ArrayList<>();

            try (var jsonOut = Files.newBufferedWriter(jsonl, StandardCharsets.UTF_8);
                 var detailOut = Files.newBufferedWriter(details, StandardCharsets.UTF_8)) {
                detailOut.write("question_id,question_type,strategy,exact_match,token_f1,retrieval_recall,context_chars,prompt_tokens,generated_tokens,prompt_eval_ms,generation_ms,retrieval_ms,preparation_ms,answer_wall_ms,total_ms,tokens_per_second\n");
                int counter = 0;
                for (LongMemEvalExample example : examples) {
                    for (String method : methods) {
                        MemorySelection selection = strategies.select(method, example, maxChars, topK);
                        String memory = render(selection.selected());
                        String system = "You are a memory-aware assistant for a human digital twin. Use ONLY the supplied conversation memory. "
                                + "If the requested fact is absent or contradictory, explicitly say you do not know. "
                                + "Respect chronology and later corrections. Do not use outside knowledge. Answer briefly.";
                        String prompt = "QUESTION DATE: " + example.questionDate() + "\nQUESTION TYPE: " + example.questionType()
                                + "\nQUESTION: " + example.question()
                                + "\n\nRETRIEVED CONVERSATION MEMORY:\n" + memory
                                + "\n\nAnswer the question using the memory above. Do not invent details.";
                        OllamaGateway.ChatResult answer = ollama.chat(system, prompt);
                        double em = exactMatch(answer.content(), example.answer());
                        double f1 = tokenF1(answer.content(), example.answer());
                        double recall = retrievalRecall(selection.selected(), example.answerSessionIds());
                        long totalMs = selection.retrievalMs() + selection.preparationMs() + answer.wallMs();
                        double tokensPerSecond = answer.generationMs() > 0
                                ? answer.generatedTokens() * 1000.0 / answer.generationMs() : 0.0;
                        Row row = new Row(example.questionId(), example.questionType(), method, em, f1, recall,
                                selection.contextChars(), answer.promptTokens(), answer.generatedTokens(),
                                answer.promptEvalMs(), answer.generationMs(), selection.retrievalMs(),
                                selection.preparationMs(), answer.wallMs(), totalMs, tokensPerSecond);
                        rows.add(row);
                        detailOut.write(row.csv());
                        detailOut.newLine();

                        Map<String, Object> prediction = new LinkedHashMap<>();
                        prediction.put("question_id", example.questionId());
                        prediction.put("question_type", example.questionType());
                        prediction.put("strategy", method);
                        prediction.put("prediction", answer.content());
                        prediction.put("reference", example.answer());
                        prediction.put("evidence_session_ids", example.answerSessionIds());
                        prediction.put("selected_session_ids", selection.selected().stream().map(MemoryChunk::sessionId).toList());
                        prediction.put("exact_match", em);
                        prediction.put("token_f1", f1);
                        prediction.put("retrieval_recall", recall);
                        jsonOut.write(mapper.writeValueAsString(prediction));
                        jsonOut.newLine();

                        counter++;
                        lastStatus = "Processed " + counter + " of " + (examples.size() * methods.size())
                                + " strategy/question pairs; latest=" + method + "/" + example.questionId();
                    }
                }
            }
            writeSummary(csv, rows);
            writeByType(byType, rows);
            runMetadata.put("completedAt", Instant.now().toString());
            runMetadata.put("ollamaRuntimeAfterRun", ollama.runtimeInfo());
            mapper.writeValue(metadata.toFile(), runMetadata);
            lastStatus = "Finished. Summary: " + csv.toAbsolutePath();
            return Map.of("status", lastStatus, "dataset", actual.toAbsolutePath().toString(),
                    "questions", examples.size(), "strategies", methods, "rows", rows.size(),
                    "summaryCsv", csv.toAbsolutePath().toString(), "byTypeCsv", byType.toAbsolutePath().toString(),
                    "detailsCsv", details.toAbsolutePath().toString(), "predictionsJsonl", jsonl.toAbsolutePath().toString(),
                    "metadataJson", metadata.toAbsolutePath().toString());
        } finally {
            running.set(false);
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

    private static String render(List<MemoryChunk> chunks) {
        StringBuilder b = new StringBuilder();
        for (MemoryChunk chunk : chunks) {
            b.append("[session_id=").append(chunk.sessionId()).append(" | date=").append(chunk.date()).append("]\n")
                    .append(chunk.text()).append("\n\n");
        }
        return b.toString();
    }

    private void writeSummary(Path path, List<Row> rows) throws IOException {
        Map<String, List<Row>> grouped = new LinkedHashMap<>();
        for (Row row : rows) grouped.computeIfAbsent(row.strategy(), ignored -> new ArrayList<>()).add(row);
        try (var out = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            out.write("strategy,n,exact_match_mean,exact_match_sd,exact_match_ci95_low,exact_match_ci95_high,token_f1_mean,token_f1_sd,token_f1_ci95_low,token_f1_ci95_high,retrieval_recall_mean,retrieval_recall_sd,prompt_tokens_mean,context_chars_mean,prompt_eval_ms_mean,generation_ms_mean,tokens_per_second_mean,retrieval_ms_mean,preparation_ms_mean,answer_wall_ms_mean,answer_wall_ms_p95,total_ms_mean\n");
            for (var entry : grouped.entrySet()) {
                List<Row> group = entry.getValue();
                out.write(String.join(",", csv(entry.getKey()), Integer.toString(group.size()),
                        stat(group, Row::exactMatch), statSd(group, Row::exactMatch), ciLow(group, Row::exactMatch), ciHigh(group, Row::exactMatch),
                        stat(group, Row::tokenF1), statSd(group, Row::tokenF1), ciLow(group, Row::tokenF1), ciHigh(group, Row::tokenF1),
                        stat(group, Row::retrievalRecall), statSd(group, Row::retrievalRecall),
                        stat(group, r -> r.promptTokens()), stat(group, r -> r.contextChars()),
                        stat(group, r -> r.promptEvalMs()), stat(group, r -> r.generationMs()), stat(group, r -> r.tokensPerSecond()),
                        stat(group, r -> r.retrievalMs()), stat(group, r -> r.preparationMs()),
                        stat(group, r -> r.answerWallMs()), percentile95(group, Row::answerWallMs), stat(group, Row::totalMs)));
                out.newLine();
            }
        }
    }

    private void writeByType(Path path, List<Row> rows) throws IOException {
        Map<String, List<Row>> grouped = new TreeMap<>();
        for (Row row : rows) grouped.computeIfAbsent(row.strategy() + "|" + row.questionType(), ignored -> new ArrayList<>()).add(row);
        try (var out = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            out.write("strategy,question_type,n,exact_match_mean,token_f1_mean,retrieval_recall_mean,answer_wall_ms_mean,tokens_per_second_mean\n");
            for (var entry : grouped.entrySet()) {
                List<Row> group = entry.getValue();
                String[] parts = entry.getKey().split("\\|", 2);
                out.write(String.join(",", csv(parts[0]), csv(parts.length > 1 ? parts[1] : "unknown"), Integer.toString(group.size()),
                        stat(group, Row::exactMatch), stat(group, Row::tokenF1), stat(group, Row::retrievalRecall),
                        stat(group, Row::answerWallMs), stat(group, Row::tokensPerSecond)));
                out.newLine();
            }
        }
    }

    private static String stat(List<Row> rows, java.util.function.ToDoubleFunction<Row> f) {
        return String.format(Locale.US, "%.5f", rows.stream().mapToDouble(f).average().orElse(0.0));
    }
    private static String statSd(List<Row> rows, java.util.function.ToDoubleFunction<Row> f) {
        double[] values = rows.stream().mapToDouble(f).toArray();
        if (values.length < 2) return "0.00000";
        double mean = Arrays.stream(values).average().orElse(0.0), sum = 0.0;
        for (double value : values) sum += Math.pow(value - mean, 2);
        return String.format(Locale.US, "%.5f", Math.sqrt(sum / (values.length - 1)));
    }
    private static String ciLow(List<Row> rows, java.util.function.ToDoubleFunction<Row> f) {
        return String.format(Locale.US, "%.5f", clamp(ci(rows, f)[0]));
    }
    private static String ciHigh(List<Row> rows, java.util.function.ToDoubleFunction<Row> f) {
        return String.format(Locale.US, "%.5f", clamp(ci(rows, f)[1]));
    }
    private static double[] ci(List<Row> rows, java.util.function.ToDoubleFunction<Row> f) {
        double mean = rows.stream().mapToDouble(f).average().orElse(0.0);
        if (rows.size() < 2) return new double[]{mean, mean};
        double sd = Double.parseDouble(statSd(rows, f));
        double margin = 1.96 * sd / Math.sqrt(rows.size());
        return new double[]{mean - margin, mean + margin};
    }
    private static double clamp(double v) { return Math.max(0.0, Math.min(1.0, v)); }
    private static String percentile95(List<Row> rows, java.util.function.ToDoubleFunction<Row> f) {
        double[] values = rows.stream().mapToDouble(f).sorted().toArray();
        if (values.length == 0) return "0.00000";
        int index = Math.min(values.length - 1, (int) Math.ceil(0.95 * values.length) - 1);
        return String.format(Locale.US, "%.5f", values[index]);
    }
    private static String csv(String value) {
        String v = value == null ? "" : value;
        return "\"" + v.replace("\"", "\"\"") + "\"";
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

    private static double retrievalRecall(List<MemoryChunk> selected, List<String> answerIds) {
        if (answerIds.isEmpty()) return 0.0;
        Set<String> present = new HashSet<>();
        for (MemoryChunk chunk : selected) {
            String id = chunk.sessionId();
            if (id.startsWith("summary:")) {
                String payload = id.substring("summary:".length());
                present.addAll(Arrays.asList(payload.split("\\|")));
            } else present.add(id);
        }
        int hit = 0;
        for (String id : answerIds) if (present.contains(id)) hit++;
        return (double) hit / answerIds.size();
    }

    private static String normalize(String text) {
        return text == null ? "" : text.toLowerCase(Locale.ROOT).replaceAll("[^\\p{L}\\p{N}]+", " ").trim();
    }
    private static List<String> tokens(String text) { return text.isBlank() ? List.of() : Arrays.asList(text.split("\\s+")); }

    private record Row(String questionId, String questionType, String strategy, double exactMatch, double tokenF1,
                       double retrievalRecall, int contextChars, int promptTokens, int generatedTokens,
                       long promptEvalMs, long generationMs, long retrievalMs, long preparationMs,
                       long answerWallMs, long totalMs, double tokensPerSecond) {
        String csv() {
            return String.join(",", BenchmarkRunner.csv(questionId), BenchmarkRunner.csv(questionType), BenchmarkRunner.csv(strategy),
                    d(exactMatch), d(tokenF1), d(retrievalRecall), Integer.toString(contextChars),
                    Integer.toString(promptTokens), Integer.toString(generatedTokens), Long.toString(promptEvalMs),
                    Long.toString(generationMs), Long.toString(retrievalMs), Long.toString(preparationMs),
                    Long.toString(answerWallMs), Long.toString(totalMs), d(tokensPerSecond));
        }
        private static String d(double v) { return String.format(Locale.US, "%.5f", v); }
    }
}
