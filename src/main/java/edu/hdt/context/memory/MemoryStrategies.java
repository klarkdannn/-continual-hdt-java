package edu.hdt.context.memory;

import edu.hdt.context.data.LongMemEvalExample;
import edu.hdt.context.data.MemoryChunk;
import edu.hdt.context.llm.OllamaGateway;
import org.springframework.stereotype.Component;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

@Component
public class MemoryStrategies {
    private final OllamaGateway ollama;
    private final Map<String, double[]> embeddingCache = new ConcurrentHashMap<>();
    private final Map<String, MemoryChunk> summaryCache = new ConcurrentHashMap<>();

    public MemoryStrategies(OllamaGateway ollama) { this.ollama = ollama; }

    public List<String> ids() {
        return List.of("recent-window", "bm25-rag", "dense-rag", "hybrid-temporal-rag", "hierarchical-summary");
    }

    public MemorySelection select(String strategy, LongMemEvalExample example, int maxChars, int topK) {
        return switch (strategy) {
            case "recent-window" -> recent(example, maxChars);
            case "bm25-rag" -> bm25(example, maxChars, topK);
            case "dense-rag" -> dense(example, maxChars, topK);
            case "hybrid-temporal-rag" -> hybrid(example, maxChars, topK);
            case "hierarchical-summary" -> summarize(example, maxChars);
            default -> throw new IllegalArgumentException("Unknown strategy: " + strategy);
        };
    }

    /** Application-level truncation of prior sessions; this is not model-level sliding-window attention. */
    private MemorySelection recent(LongMemEvalExample e, int maxChars) {
        long start = System.nanoTime();
        List<MemoryChunk> selected = new ArrayList<>();
        int chars = 0;
        List<MemoryChunk> docs = e.sessions();
        for (int i = docs.size() - 1; i >= 0; i--) {
            MemoryChunk doc = docs.get(i);
            int size = estimatedChars(doc);
            if (!selected.isEmpty() && chars + size > maxChars) break;
            if (size > maxChars && selected.isEmpty()) continue;
            selected.add(doc);
            chars += size;
        }
        Collections.reverse(selected);
        return new MemorySelection("recent-window", List.copyOf(selected), chars,
                elapsedMs(start), 0L);
    }

    private MemorySelection bm25(LongMemEvalExample e, int maxChars, int topK) {
        long start = System.nanoTime();
        Map<MemoryChunk, Double> scores = TextRanker.bm25(expandedQuery(e), e.sessions());
        List<MemoryChunk> ranked = scores.entrySet().stream()
                .sorted(Map.Entry.<MemoryChunk, Double>comparingByValue().reversed())
                .filter(x -> x.getValue() > 0.0)
                .limit(Math.max(1, topK))
                .map(Map.Entry::getKey).toList();
        List<MemoryChunk> selected = packByPriority(ranked, maxChars);
        return new MemorySelection("bm25-rag", selected, sumChars(selected), elapsedMs(start), 0L);
    }

    private MemorySelection dense(LongMemEvalExample e, int maxChars, int topK) {
        long start = System.nanoTime();
        List<MemoryChunk> docs = e.sessions();
        List<double[]> vectors = embedCached(docs.stream().map(d -> d.date() + "\n" + d.text()).toList());
        double[] queryVector = embedCached(List.of(expandedQuery(e))).get(0);
        List<Scored> ranked = new ArrayList<>();
        for (int i = 0; i < docs.size(); i++) {
            ranked.add(new Scored(docs.get(i), Math.max(0.0, TextRanker.cosine(queryVector, vectors.get(i)))));
        }
        List<MemoryChunk> selected = ranked.stream()
                .sorted(Comparator.comparingDouble(Scored::score).reversed())
                .limit(Math.max(1, topK)).map(Scored::chunk).toList();
        selected = packByPriority(selected, maxChars);
        return new MemorySelection("dense-rag", selected, sumChars(selected), elapsedMs(start), 0L);
    }

    /** Dense + lexical relevance, recency and temporal cue; includes a small recent working set. */
    private MemorySelection hybrid(LongMemEvalExample e, int maxChars, int topK) {
        long start = System.nanoTime();
        List<MemoryChunk> docs = e.sessions();
        List<String> texts = docs.stream().map(d -> d.date() + "\n" + d.text()).toList();
        List<double[]> vectors = embedCached(texts);
        double[] queryVector = embedCached(List.of(expandedQuery(e))).get(0);
        Map<MemoryChunk, Double> lexical = TextRanker.bm25(expandedQuery(e), docs);
        double maxLexical = lexical.values().stream().mapToDouble(Double::doubleValue).max().orElse(1.0);
        int newestOrder = docs.stream().mapToInt(MemoryChunk::order).max().orElse(0);
        List<Scored> combined = new ArrayList<>();
        for (int i = 0; i < docs.size(); i++) {
            MemoryChunk doc = docs.get(i);
            double dense = Math.max(0.0, TextRanker.cosine(queryVector, vectors.get(i)));
            double lex = lexical.getOrDefault(doc, 0.0) / Math.max(1.0e-9, maxLexical);
            double recency = 1.0 - ((double) (newestOrder - doc.order()) / Math.max(1, docs.size()));
            double temporal = sameMonth(e.questionDate(), doc.date()) ? 1.0 : 0.0;
            double score = 0.58 * dense + 0.24 * lex + 0.10 * recency + 0.08 * temporal;
            combined.add(new Scored(doc, score));
        }
        List<MemoryChunk> ranked = combined.stream()
                .sorted(Comparator.comparingDouble(Scored::score).reversed())
                .limit(Math.max(1, topK)).map(Scored::chunk).toList();

        LinkedHashMap<String, MemoryChunk> union = new LinkedHashMap<>();
        int recentCount = Math.min(2, docs.size());
        for (int i = docs.size() - recentCount; i < docs.size(); i++) {
            if (i >= 0) union.put(docs.get(i).sessionId(), docs.get(i));
        }
        for (MemoryChunk chunk : ranked) union.putIfAbsent(chunk.sessionId(), chunk);
        List<MemoryChunk> selected = packByPriority(new ArrayList<>(union.values()), maxChars);
        return new MemorySelection("hybrid-temporal-rag", selected, sumChars(selected), elapsedMs(start), 0L);
    }

    /**
     * Compresses older sessions into summaries and keeps the latest sessions verbatim.
     * Every summary carries the IDs of its source sessions so evidence recall remains auditable.
     */
    private MemorySelection summarize(LongMemEvalExample e, int maxChars) {
        long start = System.nanoTime();
        List<MemoryChunk> docs = e.sessions();
        int recentCount = Math.min(3, docs.size());
        List<MemoryChunk> older = docs.subList(0, docs.size() - recentCount);
        List<MemoryChunk> selected = new ArrayList<>();
        long preparationMs = 0L;
        List<MemoryChunk> batch = new ArrayList<>();
        int batchChars = 0;
        for (MemoryChunk doc : older) {
            int size = doc.text().length();
            if (!batch.isEmpty() && (batch.size() >= 6 || batchChars + size > 12_000)) {
                SummaryResult summary = summarizeBatch(batch);
                preparationMs += summary.elapsedMs();
                selected.add(summary.chunk());
                batch.clear();
                batchChars = 0;
            }
            batch.add(doc);
            batchChars += size;
        }
        if (!batch.isEmpty()) {
            SummaryResult summary = summarizeBatch(batch);
            preparationMs += summary.elapsedMs();
            selected.add(summary.chunk());
        }
        selected.addAll(docs.subList(docs.size() - recentCount, docs.size()));
        selected = new ArrayList<>(packChronological(selected, maxChars));
        long totalSelectionMs = elapsedMs(start);
        long retrievalOnlyMs = Math.max(0L, totalSelectionMs - preparationMs);
        return new MemorySelection("hierarchical-summary", List.copyOf(selected), sumChars(selected),
                retrievalOnlyMs, preparationMs);
    }

    private SummaryResult summarizeBatch(List<MemoryChunk> batch) {
        StringBuilder input = new StringBuilder();
        List<String> sourceIds = new ArrayList<>();
        for (MemoryChunk d : batch) {
            sourceIds.add(d.sessionId());
            input.append("[session=").append(d.sessionId()).append(", date=")
                    .append(d.date()).append("]\n").append(d.text()).append("\n\n");
        }
        String cacheKey = sha256(input.toString());
        MemoryChunk cached = summaryCache.get(cacheKey);
        if (cached != null) return new SummaryResult(cached, 0L);

        long start = System.nanoTime();
        OllamaGateway.ChatResult result = ollama.chat(
                "You create a factual memory summary. Preserve names, dates, preferences, commitments, values and changes over time. "
                        + "Do not infer missing facts. Keep contradictions and later corrections explicit. "
                        + "Output compact bullet points and retain source session ids. Do not answer a question.",
                "Summarize these chronological conversation sessions without losing specific facts:\n" + input);
        MemoryChunk summary = new MemoryChunk("summary:" + String.join("|", sourceIds),
                "summary", batch.get(0).order(), result.content());
        MemoryChunk previous = summaryCache.putIfAbsent(cacheKey, summary);
        return new SummaryResult(previous == null ? summary : previous, elapsedMs(start));
    }

    private List<double[]> embedCached(List<String> texts) {
        if (texts.isEmpty()) return List.of();
        List<String> keys = texts.stream().map(MemoryStrategies::sha256).toList();
        LinkedHashMap<String, String> missing = new LinkedHashMap<>();
        for (int i = 0; i < keys.size(); i++) {
            if (!embeddingCache.containsKey(keys.get(i))) missing.putIfAbsent(keys.get(i), texts.get(i));
        }
        List<Map.Entry<String, String>> entries = new ArrayList<>(missing.entrySet());
        for (int from = 0; from < entries.size(); from += 32) {
            List<Map.Entry<String, String>> batch = entries.subList(from, Math.min(entries.size(), from + 32));
            List<double[]> vectors = ollama.embed(batch.stream().map(Map.Entry::getValue).toList());
            for (int i = 0; i < batch.size(); i++) embeddingCache.putIfAbsent(batch.get(i).getKey(), vectors.get(i));
        }
        return keys.stream().map(embeddingCache::get).toList();
    }

    private static String expandedQuery(LongMemEvalExample e) {
        StringBuilder q = new StringBuilder(e.question());
        if (e.questionDate() != null && !e.questionDate().isBlank()) q.append(" reference date ").append(e.questionDate());
        if (e.questionType() != null && !e.questionType().isBlank()) q.append(" question type ").append(e.questionType());
        return q.toString();
    }

    private static boolean sameMonth(String a, String b) {
        return a != null && b != null && a.length() >= 7 && b.length() >= 7
                && a.substring(0, 7).equals(b.substring(0, 7));
    }

    private static int estimatedChars(MemoryChunk chunk) { return chunk.text().length() + 80; }
    private static int sumChars(List<MemoryChunk> chunks) { return chunks.stream().mapToInt(MemoryStrategies::estimatedChars).sum(); }
    private static long elapsedMs(long startNanos) { return (System.nanoTime() - startNanos) / 1_000_000; }

    private static String sha256(String text) {
        try {
            byte[] digest = MessageDigest.getInstance("SHA-256").digest(text.getBytes(StandardCharsets.UTF_8));
            return HexFormat.of().formatHex(digest);
        } catch (NoSuchAlgorithmException ex) {
            throw new IllegalStateException("SHA-256 is unavailable", ex);
        }
    }


    /** Selects by relevance priority first, then orders the selected evidence chronologically. */
    private static List<MemoryChunk> packByPriority(List<MemoryChunk> priorityItems, int maxChars) {
        LinkedHashMap<String, MemoryChunk> selected = new LinkedHashMap<>();
        int chars = 0;
        for (MemoryChunk chunk : priorityItems) {
            if (selected.containsKey(chunk.sessionId())) continue;
            int size = estimatedChars(chunk);
            if (size <= maxChars && chars + size <= maxChars) {
                selected.put(chunk.sessionId(), chunk);
                chars += size;
            }
        }
        List<MemoryChunk> ordered = new ArrayList<>(selected.values());
        ordered.sort(Comparator.comparingInt(MemoryChunk::order));
        return List.copyOf(ordered);
    }

    private static List<MemoryChunk> packChronological(List<MemoryChunk> items, int maxChars) {
        List<MemoryChunk> ordered = new ArrayList<>(items);
        ordered.sort(Comparator.comparingInt(MemoryChunk::order));
        List<MemoryChunk> selected = new ArrayList<>();
        int chars = 0;
        for (MemoryChunk chunk : ordered) {
            int size = estimatedChars(chunk);
            if (!selected.isEmpty() && chars + size > maxChars) continue;
            if (size > maxChars && selected.isEmpty()) continue;
            selected.add(chunk);
            chars += size;
        }
        return List.copyOf(selected);
    }

    private record Scored(MemoryChunk chunk, double score) { }
    private record SummaryResult(MemoryChunk chunk, long elapsedMs) { }
}
