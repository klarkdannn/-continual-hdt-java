package edu.hdt.context.benchmark;

import edu.hdt.context.data.LongMemEvalExample;
import edu.hdt.context.data.LongMemEvalLoader;
import edu.hdt.context.data.MemoryChunk;
import edu.hdt.context.data.MemoryTurn;
import edu.hdt.context.memory.MemorySelection;
import edu.hdt.context.memory.MemoryStrategies;
import tools.jackson.databind.ObjectMapper;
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

/**
 * Full-dataset retrieval-only audit. It evaluates Recent Window and BM25 over every
 * LongMemEval-S question without invoking the LLM or embedding model.
 */
@Service
public class RetrievalAuditRunner {
    private static final List<String> METHODS = List.of("recent-window", "bm25-rag");

    private final LongMemEvalLoader loader;
    private final MemoryStrategies strategies;
    private final ObjectMapper mapper;
    private final Path defaultDataset;
    private final Path outputDir;
    private final int maxChars;
    private final int topK;

    private final AtomicBoolean running = new AtomicBoolean(false);
    private volatile int processedQuestions;
    private volatile int totalQuestions;
    private volatile String currentQuestionId = "";
    private volatile String lastStatus = "Not started";
    private volatile String lastError = "";
    private volatile long startedAtNanos;

    public RetrievalAuditRunner(LongMemEvalLoader loader,
                                MemoryStrategies strategies,
                                ObjectMapper mapper,
                                @Value("${hdt.benchmark.dataset}") String dataset,
                                @Value("${hdt.benchmark.output-dir}") String outputDir,
                                @Value("${hdt.benchmark.max-context-chars}") int maxChars,
                                @Value("${hdt.benchmark.top-k}") int topK) {
        this.loader = loader;
        this.strategies = strategies;
        this.mapper = mapper;
        this.defaultDataset = Path.of(dataset);
        this.outputDir = Path.of(outputDir);
        this.maxChars = maxChars;
        this.topK = topK;
    }

    public Map<String, Object> status() {
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("running", running.get());
        result.put("status", lastStatus);
        result.put("processedQuestions", processedQuestions);
        result.put("totalQuestions", totalQuestions);
        result.put("progressPercent", totalQuestions == 0 ? 0.0
                : Math.round(10000.0 * processedQuestions / totalQuestions) / 100.0);
        result.put("currentQuestionId", currentQuestionId);
        result.put("elapsedMs", startedAtNanos == 0L ? 0L : (System.nanoTime() - startedAtNanos) / 1_000_000L);
        result.put("lastError", lastError);
        return result;
    }

    public Map<String, Object> run(Path dataset) throws IOException {
        if (!running.compareAndSet(false, true)) {
            throw new IllegalStateException("A full retrieval audit is already running.");
        }
        try {
            return runInternal(dataset);
        } catch (IOException | RuntimeException ex) {
            lastError = ex.getMessage() == null ? ex.getClass().getSimpleName() : ex.getMessage();
            lastStatus = "Failed: " + lastError;
            throw ex;
        } finally {
            running.set(false);
        }
    }

    private Map<String, Object> runInternal(Path dataset) throws IOException {
        Path actual = dataset == null ? defaultDataset : dataset;
        if (!Files.isRegularFile(actual)) {
            throw new IOException("LongMemEval dataset not found: " + actual.toAbsolutePath());
        }

        Files.createDirectories(outputDir);
        strategies.resetRunCaches();
        processedQuestions = 0;
        totalQuestions = loader.countQuestions(actual);
        currentQuestionId = "";
        lastError = "";
        startedAtNanos = System.nanoTime();

        String stamp = Instant.now().toString().replace(':', '-');
        Path details = outputDir.resolve("retrieval-audit-full-" + stamp + ".csv");
        Path summary = outputDir.resolve("retrieval-audit-summary-" + stamp + ".csv");
        Path metadataFile = outputDir.resolve("retrieval-audit-metadata-" + stamp + ".json");

        Map<String, Integer> questionTypes = new TreeMap<>();
        Map<String, List<AuditRow>> grouped = new TreeMap<>();
        int[] totals = new int[3]; // sessions, answer-marked turns, abstentions
        long start = System.nanoTime();

        Map<String, Object> metadata = new LinkedHashMap<>();
        metadata.put("createdAt", Instant.now().toString());
        metadata.put("runComplete", false);
        metadata.put("mode", "retrieval-only-full-dataset");
        metadata.put("dataset", actual.toAbsolutePath().toString());
        metadata.put("datasetBytes", Files.size(actual));
        metadata.put("datasetSha256", sha256File(actual));
        metadata.put("questionsExpected", totalQuestions);
        metadata.put("strategies", METHODS);
        metadata.put("rowsExpected", totalQuestions * METHODS.size());
        metadata.put("note", "No LLM generation is performed. This measures evidence-session and evidence-turn retrieval over the full dataset.");
        mapper.writeValue(metadataFile.toFile(), metadata);

        lastStatus = "Starting full-dataset retrieval audit: " + totalQuestions + " questions × " + METHODS.size() + " strategies";

        try (var out = Files.newBufferedWriter(details, StandardCharsets.UTF_8)) {
            out.write("question_id,question_type,is_abstention,strategy,expected_evidence_sessions,selected_evidence_sessions,source_session_recall,expected_evidence_session_ids,selected_evidence_session_ids,matched_evidence_session_ids,evidence_turns_expected,evidence_turns_selected,evidence_turn_recall,matched_evidence_turn_ids,selected_chunks,context_chars,retrieval_ms\n");
            loader.forEach(actual, 0, example -> {
                currentQuestionId = example.questionId();
                totals[0] += example.sessions().size();
                totals[1] += example.evidenceTurns().size();
                if (example.abstention()) totals[2]++;
                questionTypes.merge(example.questionType(), 1, Integer::sum);

                for (String method : METHODS) {
                    MemorySelection selection = strategies.select(method, example, maxChars, topK);
                    Set<String> selectedSourceIds = selectedSourceIds(selection.selected());
                    Set<String> selectedTurnIds = selectedTurnIds(selection.selected());
                    double sessionRecall = example.abstention() || example.answerSessionIds().isEmpty()
                            ? Double.NaN : recall(example.answerSessionIds(), selectedSourceIds);
                    double turnRecall = example.abstention() || example.evidenceTurns().isEmpty()
                            ? Double.NaN : recallTurnIds(example.evidenceTurns(), selectedTurnIds);

                    Set<String> expectedSessionIds = new LinkedHashSet<>(example.answerSessionIds());
                    Set<String> matchedSessionIds = new LinkedHashSet<>(expectedSessionIds);
                    matchedSessionIds.retainAll(selectedSourceIds);
                    List<String> matchedTurnIds = example.evidenceTurns().stream()
                            .map(MemoryTurn::turnId).filter(selectedTurnIds::contains).toList();
                    AuditRow row = new AuditRow(example.questionId(), example.questionType(), example.abstention(),
                            method, expectedSessionIds.size(), matchedSessionIds.size(), sessionRecall,
                            String.join(";", expectedSessionIds), String.join(";", selectedSourceIds),
                            String.join(";", matchedSessionIds), example.evidenceTurns().size(), matchedTurnIds.size(),
                            turnRecall, String.join(";", matchedTurnIds), selection.selected().size(),
                            selection.contextChars(), selection.retrievalMs());
                    grouped.computeIfAbsent(method + "|" + example.questionType(), ignored -> new ArrayList<>()).add(row);
                    try {
                        out.write(row.csv());
                        out.newLine();
                    } catch (IOException io) {
                        throw new java.io.UncheckedIOException(io);
                    }
                }

                processedQuestions++;
                lastStatus = "Processed " + processedQuestions + " of " + totalQuestions
                        + " questions; latest=" + currentQuestionId;
                if (processedQuestions % 10 == 0 || processedQuestions == totalQuestions) {
                    try {
                        out.flush();
                        metadata.put("processedQuestions", processedQuestions);
                        metadata.put("lastCheckpointAt", Instant.now().toString());
                        mapper.writeValue(metadataFile.toFile(), metadata);
                    } catch (IOException io) {
                        throw new java.io.UncheckedIOException(io);
                    }
                }
            });
        } catch (java.io.UncheckedIOException ex) {
            throw ex.getCause();
        }

        try (var out = Files.newBufferedWriter(summary, StandardCharsets.UTF_8)) {
            out.write("strategy,question_type,n,source_session_recall_mean,source_session_recall_n,evidence_turn_recall_mean,evidence_turn_recall_n,retrieval_ms_mean,abstention_questions\n");
            for (var entry : grouped.entrySet()) {
                String[] key = entry.getKey().split("\\|", 2);
                List<AuditRow> rows = entry.getValue();
                out.write(String.join(",", csv(key[0]), csv(key.length > 1 ? key[1] : "unknown"),
                        Integer.toString(rows.size()), mean(rows, AuditRow::sourceSessionRecall),
                        Long.toString(rows.stream().filter(r -> Double.isFinite(r.sourceSessionRecall())).count()),
                        mean(rows, AuditRow::evidenceTurnRecall),
                        Long.toString(rows.stream().filter(r -> Double.isFinite(r.evidenceTurnRecall())).count()),
                        mean(rows, r -> r.retrievalMs()),
                        Long.toString(rows.stream().filter(AuditRow::abstention).count())));
                out.newLine();
            }
        }

        long elapsedMs = (System.nanoTime() - start) / 1_000_000;
        metadata.put("completedAt", Instant.now().toString());
        metadata.put("runComplete", true);
        metadata.put("questions", processedQuestions);
        metadata.put("sessions", totals[0]);
        metadata.put("answerMarkedTurns", totals[1]);
        metadata.put("abstentionQuestions", totals[2]);
        metadata.put("questionTypeCounts", questionTypes);
        metadata.put("rows", processedQuestions * METHODS.size());
        metadata.put("elapsedMs", elapsedMs);
        mapper.writeValue(metadataFile.toFile(), metadata);
        lastStatus = "Completed full-dataset retrieval audit: " + processedQuestions + " questions";

        return Map.of(
                "status", lastStatus,
                "questions", processedQuestions,
                "rows", processedQuestions * METHODS.size(),
                "elapsedMs", elapsedMs,
                "questionTypeCounts", questionTypes,
                "detailsCsv", details.toAbsolutePath().toString(),
                "summaryCsv", summary.toAbsolutePath().toString(),
                "metadataJson", metadataFile.toAbsolutePath().toString());
    }

    private static Set<String> selectedSourceIds(List<MemoryChunk> chunks) {
        Set<String> ids = new HashSet<>();
        for (MemoryChunk chunk : chunks) ids.addAll(chunk.sourceSessionIds());
        return ids;
    }

    private static Set<String> selectedTurnIds(List<MemoryChunk> chunks) {
        Set<String> ids = new HashSet<>();
        for (MemoryChunk chunk : chunks) {
            for (MemoryTurn turn : chunk.sourceTurns()) ids.add(turn.turnId());
        }
        return ids;
    }

    private static double recall(List<String> expected, Set<String> selected) {
        Set<String> unique = new HashSet<>(expected);
        if (unique.isEmpty()) return Double.NaN;
        long hit = unique.stream().filter(selected::contains).count();
        return (double) hit / unique.size();
    }

    private static double recallTurnIds(List<MemoryTurn> expected, Set<String> selected) {
        if (expected.isEmpty()) return Double.NaN;
        long hit = expected.stream().map(MemoryTurn::turnId).distinct().filter(selected::contains).count();
        long total = expected.stream().map(MemoryTurn::turnId).distinct().count();
        return total == 0 ? Double.NaN : (double) hit / total;
    }

    private static String mean(List<AuditRow> rows, java.util.function.ToDoubleFunction<AuditRow> fn) {
        double[] values = rows.stream().mapToDouble(fn).filter(Double::isFinite).toArray();
        if (values.length == 0) return "";
        return String.format(Locale.US, "%.6f", Arrays.stream(values).average().orElse(Double.NaN));
    }

    private static String csv(String value) {
        return "\"" + (value == null ? "" : value.replace("\"", "\"\"")) + "\"";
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

    private record AuditRow(String questionId, String questionType, boolean abstention,
                            String strategy, int expectedEvidenceSessions, int selectedEvidenceSessions,
                            double sourceSessionRecall, String expectedEvidenceSessionIds,
                            String selectedEvidenceSessionIds, String matchedEvidenceSessionIds,
                            int expectedEvidenceTurns, int selectedEvidenceTurns,
                            double evidenceTurnRecall, String matchedEvidenceTurnIds,
                            int selectedChunks, int contextChars, long retrievalMs) {
        String csv() {
            return String.join(",", RetrievalAuditRunner.csv(questionId), RetrievalAuditRunner.csv(questionType),
                    Boolean.toString(abstention), RetrievalAuditRunner.csv(strategy),
                    Integer.toString(expectedEvidenceSessions), Integer.toString(selectedEvidenceSessions), number(sourceSessionRecall),
                    RetrievalAuditRunner.csv(expectedEvidenceSessionIds), RetrievalAuditRunner.csv(selectedEvidenceSessionIds),
                    RetrievalAuditRunner.csv(matchedEvidenceSessionIds), Integer.toString(expectedEvidenceTurns),
                    Integer.toString(selectedEvidenceTurns), number(evidenceTurnRecall),
                    RetrievalAuditRunner.csv(matchedEvidenceTurnIds), Integer.toString(selectedChunks),
                    Integer.toString(contextChars), Long.toString(retrievalMs));
        }
        private static String number(double value) {
            return Double.isFinite(value) ? String.format(Locale.US, "%.6f", value) : "";
        }
    }
}
