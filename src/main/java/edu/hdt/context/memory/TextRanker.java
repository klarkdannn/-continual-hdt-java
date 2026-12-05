package edu.hdt.context.memory;

import edu.hdt.context.data.MemoryChunk;

import java.util.*;
import java.util.regex.Pattern;

final class TextRanker {
    private static final Pattern TOKEN = Pattern.compile("[\\p{L}\\p{N}]{2,}");
    private TextRanker() { }

    static List<String> terms(String text) {
        List<String> out = new ArrayList<>();
        var matcher = TOKEN.matcher(text.toLowerCase(Locale.ROOT));
        while (matcher.find()) {
            String token = matcher.group();
            if (!STOP.contains(token)) out.add(token);
        }
        return out;
    }

    static Map<MemoryChunk, Double> bm25(String query, List<MemoryChunk> docs) {
        List<String> q = terms(query);
        Map<MemoryChunk, Map<String, Integer>> termCounts = new HashMap<>();
        Map<String, Integer> documentFrequency = new HashMap<>();
        int totalLength = 0;
        for (MemoryChunk doc : docs) {
            List<String> tokens = terms(doc.text());
            totalLength += tokens.size();
            Map<String, Integer> counts = new HashMap<>();
            for (String token : tokens) counts.merge(token, 1, Integer::sum);
            termCounts.put(doc, counts);
            for (String token : counts.keySet()) documentFrequency.merge(token, 1, Integer::sum);
        }
        double avgLength = docs.isEmpty() ? 1.0 : (double) totalLength / docs.size();
        Map<MemoryChunk, Double> scores = new HashMap<>();
        for (MemoryChunk doc : docs) {
            Map<String, Integer> counts = termCounts.get(doc);
            int length = counts.values().stream().mapToInt(Integer::intValue).sum();
            double score = 0.0;
            for (String term : q) {
                int tf = counts.getOrDefault(term, 0);
                if (tf == 0) continue;
                int df = documentFrequency.getOrDefault(term, 0);
                double idf = Math.log(1.0 + (docs.size() - df + 0.5) / (df + 0.5));
                double k1 = 1.2, b = 0.75;
                score += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * length / avgLength));
            }
            scores.put(doc, score);
        }
        return scores;
    }

    static double cosine(double[] a, double[] b) {
        if (a.length != b.length || a.length == 0) return 0.0;
        double dot = 0.0, aa = 0.0, bb = 0.0;
        for (int i = 0; i < a.length; i++) { dot += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
        return aa == 0.0 || bb == 0.0 ? 0.0 : dot / Math.sqrt(aa * bb);
    }

    private static final Set<String> STOP = Set.of("the", "and", "for", "with", "from", "that", "this", "was", "are", "you", "your", "have", "has", "had", "about", "what", "when", "where", "which", "who", "how", "did", "does", "do", "not", "but", "she", "he", "they", "them", "his", "her", "their", "there", "then", "than", "into", "onto", "over", "under", "also", "just", "very", "can", "could", "would", "should", "will", "been", "being", "were", "our", "out", "all", "any", "some", "one", "two", "per", "use", "used", "using");
}
