package edu.hdt.context.data;

import tools.jackson.core.JsonParser;
import tools.jackson.core.JsonToken;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;
import tools.jackson.databind.ObjectReader;
import tools.jackson.databind.DeserializationFeature;
import org.springframework.stereotype.Component;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@Component
public class LongMemEvalLoader {
    private static final List<String> QUESTION_TYPES_ORDERED = List.of(
            "single-session-user", "single-session-assistant", "single-session-preference",
            "temporal-reasoning", "knowledge-update", "multi-session");
    private static final java.util.Set<String> QUESTION_TYPES = java.util.Set.copyOf(QUESTION_TYPES_ORDERED);
    private final ObjectMapper mapper;
    /**
     * Reads one element from the surrounding JSON array. Jackson 3 enables
     * FAIL_ON_TRAILING_TOKENS by default; that check is inappropriate for an
     * array element because the next array element is not trailing file data.
     * The complete top-level document is still validated by the streaming parser.
     */
    private final ObjectReader questionReader;

    public LongMemEvalLoader(ObjectMapper mapper) {
        this.mapper = mapper;
        this.questionReader = mapper.reader()
                .without(DeserializationFeature.FAIL_ON_TRAILING_TOKENS);
    }

    /** Counts top-level question objects without deserializing or retaining their contents. */
    public int countQuestions(Path file) throws IOException {
        if (!Files.isRegularFile(file)) {
            throw new IOException("LongMemEval JSON was not found: " + file.toAbsolutePath());
        }
        int count = 0;
        try (JsonParser parser = mapper.createParser(file.toFile())) {
            if (parser.nextToken() != JsonToken.START_ARRAY) {
                throw new IOException("LongMemEval file must contain a top-level JSON array.");
            }
            JsonToken token;
            while ((token = parser.nextToken()) != JsonToken.END_ARRAY) {
                if (token == null) throw new IOException("Unexpected end of file inside LongMemEval array.");
                if (token != JsonToken.START_OBJECT) {
                    throw new IOException("Expected a question object in LongMemEval array, got " + token);
                }
                parser.skipChildren();
                count++;
            }
            if (parser.nextToken() != null) {
                throw new IOException("Unexpected content after the top-level LongMemEval JSON array.");
            }
        }
        return count;
    }

    /**
     * Streaming reader: it parses one question object at a time instead of building a 277 MB JSON tree.
     * A limit <= 0 means all valid examples.
     */
    public int forEach(Path file, int limit, ExampleConsumer consumer) throws IOException {
        if (!Files.isRegularFile(file)) {
            throw new IOException("LongMemEval JSON was not found: " + file.toAbsolutePath()
                    + ". Run ./download_dataset.sh first.");
        }

        int accepted = 0;
        java.util.Set<String> seenQuestionIds = new java.util.HashSet<>();
        try (JsonParser parser = mapper.createParser(file.toFile())) {
            JsonToken first = parser.nextToken();
            if (first != JsonToken.START_ARRAY) {
                throw new IOException("LongMemEval file must contain a top-level JSON array.");
            }

            JsonToken token;
            while ((token = parser.nextToken()) != JsonToken.END_ARRAY) {
                if (token == null) {
                    throw new IOException("Unexpected end of file inside LongMemEval array.");
                }
                if (token != JsonToken.START_OBJECT) {
                    throw new IOException("Expected a question object in LongMemEval array, got " + token);
                }
                JsonNode item = questionReader.readTree(parser);
                LongMemEvalExample example = parseExample(item, accepted);
                if (example == null) continue;
                if (!seenQuestionIds.add(example.questionId())) {
                    throw new IOException("Duplicate question_id in LongMemEval: " + example.questionId());
                }
                consumer.accept(example);
                accepted++;
                if (limit > 0 && accepted >= limit) break;
            }
            if (limit <= 0 && parser.nextToken() != null) {
                throw new IOException("Unexpected content after the top-level LongMemEval JSON array.");
            }
        }
        if (accepted == 0) {
            throw new IOException("No usable LongMemEval examples were found in " + file);
        }
        return accepted;
    }

    /** Convenience method for tests and small subsets. The main benchmark uses forEach(). */
    public List<LongMemEvalExample> load(Path file, int limit) throws IOException {
        List<LongMemEvalExample> examples = new ArrayList<>();
        forEach(file, limit, examples::add);
        return List.copyOf(examples);
    }

    /**
     * Selects a deterministic, category-stratified sample while still scanning and validating
     * the complete dataset. At most perType * numberOfTypes + one abstention example is retained.
     * Sampling is performed without using answer/evidence labels for retrieval.
     */
    public List<LongMemEvalExample> loadStratified(Path file, int perType, long seed) throws IOException {
        if (perType < 1 || perType > 10) {
            throw new IllegalArgumentException("perType must be between 1 and 10");
        }
        if (!Files.isRegularFile(file)) {
            throw new IOException("LongMemEval JSON was not found: " + file.toAbsolutePath()
                    + ". Run ./download_dataset.sh first.");
        }

        Map<String, List<LongMemEvalExample>> reservoirs = new LinkedHashMap<>();
        Map<String, Integer> seenByType = new LinkedHashMap<>();
        LongMemEvalExample abstentionCandidate = null;
        int abstentionsSeen = 0;
        java.util.Random random = new java.util.Random(seed);
        java.util.Set<String> seenQuestionIds = new java.util.HashSet<>();

        try (JsonParser parser = mapper.createParser(file.toFile())) {
            if (parser.nextToken() != JsonToken.START_ARRAY) {
                throw new IOException("LongMemEval file must contain a top-level JSON array.");
            }
            JsonToken token;
            int index = 0;
            while ((token = parser.nextToken()) != JsonToken.END_ARRAY) {
                if (token == null) throw new IOException("Unexpected end of file inside LongMemEval array.");
                if (token != JsonToken.START_OBJECT) {
                    throw new IOException("Expected a question object in LongMemEval array, got " + token);
                }
                JsonNode item = questionReader.readTree(parser);
                LongMemEvalExample example = parseExample(item, index++);
                if (example == null) continue;
                if (!seenQuestionIds.add(example.questionId())) {
                    throw new IOException("Duplicate question_id in LongMemEval: " + example.questionId());
                }

                List<LongMemEvalExample> bucket = reservoirs.computeIfAbsent(
                        example.questionType(), ignored -> new ArrayList<>());
                int seen = seenByType.merge(example.questionType(), 1, Integer::sum);
                if (bucket.size() < perType) {
                    bucket.add(example);
                } else {
                    int replacement = random.nextInt(seen);
                    if (replacement < perType) bucket.set(replacement, example);
                }

                if (example.abstention()) {
                    abstentionsSeen++;
                    if (abstentionsSeen == 1 || random.nextInt(abstentionsSeen) == 0) {
                        abstentionCandidate = example;
                    }
                }
            }
            if (parser.nextToken() != null) {
                throw new IOException("Unexpected content after the top-level LongMemEval JSON array.");
            }
        }

        List<LongMemEvalExample> selected = new ArrayList<>();
        for (String type : QUESTION_TYPES_ORDERED) {
            List<LongMemEvalExample> bucket = reservoirs.get(type);
            if (bucket == null || bucket.size() < perType) {
                throw new IOException("Not enough questions for category '" + type + "': requested "
                        + perType + ", found " + (bucket == null ? 0 : bucket.size()));
            }
            selected.addAll(bucket);
        }
        if (selected.stream().noneMatch(LongMemEvalExample::abstention) && abstentionCandidate != null) {
            selected.add(abstentionCandidate);
        }
        java.util.Collections.shuffle(selected, new java.util.Random(seed ^ 0x9E3779B97F4A7C15L));
        return List.copyOf(selected);
    }

    public DatasetInspection inspect(List<LongMemEvalExample> examples) {
        Map<String, Integer> types = new LinkedHashMap<>();
        int sessions = 0;
        int markedTurns = 0;
        int abstentions = 0;
        for (LongMemEvalExample example : examples) {
            types.merge(example.questionType(), 1, Integer::sum);
            sessions += example.sessions().size();
            markedTurns += example.evidenceTurns().size();
            if (example.abstention()) abstentions++;
        }
        return new DatasetInspection(examples.size(), sessions, markedTurns, abstentions, Map.copyOf(types));
    }

    public DatasetInspection inspect(Path file, int limit) throws IOException {
        Map<String, Integer> types = new LinkedHashMap<>();
        int[] counters = new int[3]; // sessions, answer-marked turns, abstention questions
        int count = forEach(file, limit, example -> {
            types.merge(example.questionType(), 1, Integer::sum);
            counters[0] += example.sessions().size();
            counters[1] += example.evidenceTurns().size();
            if (example.abstention()) counters[2]++;
        });
        return new DatasetInspection(count, counters[0], counters[1], counters[2], Map.copyOf(types));
    }

    private LongMemEvalExample parseExample(JsonNode item, int acceptedIndex) throws IOException {
        String questionId = text(item, "question_id");
        String question = text(item, "question");
        String answer = text(item, "answer");
        String questionType = text(item, "question_type");
        if (questionId.isBlank() || question.isBlank() || answer.isBlank()) return null;
        if (!QUESTION_TYPES.contains(questionType)) {
            throw new IOException("Question " + questionId + " has unknown question_type: " + questionType);
        }

        JsonNode sessionsNode = item.path("haystack_sessions");
        JsonNode idsNode = item.path("haystack_session_ids");
        JsonNode datesNode = item.path("haystack_dates");
        if (!sessionsNode.isArray() || !idsNode.isArray() || !datesNode.isArray()) {
            throw new IOException("Question " + questionId + " has missing session/id/date arrays.");
        }
        if (sessionsNode.size() != idsNode.size() || sessionsNode.size() != datesNode.size()) {
            throw new IOException("Question " + questionId + " has mismatched haystack_sessions, ids and dates.");
        }

        List<MemoryChunk> sessions = new ArrayList<>(sessionsNode.size());
        for (int i = 0; i < sessionsNode.size(); i++) {
            JsonNode turnsNode = sessionsNode.get(i);
            if (!turnsNode.isArray()) {
                throw new IOException("Question " + questionId + ", session " + i + " is not a turn array.");
            }
            String sessionId = idsNode.get(i).asText("");
            String date = datesNode.get(i).asText("");
            if (sessionId.isBlank()) {
                throw new IOException("Question " + questionId + " has an empty session id at index " + i);
            }

            StringBuilder content = new StringBuilder();
            List<MemoryTurn> turns = new ArrayList<>(turnsNode.size());
            int turnIndex = 0;
            for (JsonNode turn : turnsNode) {
                String role = text(turn, "role");
                String turnText = text(turn, "content");
                if (!turnText.isBlank()) {
                    boolean hasAnswer = turn.path("has_answer").asBoolean(false);
                    String safeRole = role.isBlank() ? "unknown" : role;
                    turns.add(new MemoryTurn(sessionId, turnIndex, safeRole, turnText, hasAnswer));
                    content.append(safeRole).append(": ").append(turnText).append('\n');
                }
                turnIndex++;
            }
            if (!turns.isEmpty()) {
                sessions.add(new MemoryChunk(sessionId, date, i, content.toString().trim(),
                        List.of(sessionId), turns, false));
            }
        }

        List<String> evidence = new ArrayList<>();
        JsonNode evidenceNode = item.path("answer_session_ids");
        if (evidenceNode.isArray()) {
            for (JsonNode value : evidenceNode) {
                String id = value.asText("");
                if (!id.isBlank()) evidence.add(id);
            }
        }
        if (!questionId.endsWith("_abs")) {
            java.util.Set<String> availableIds = new java.util.HashSet<>(idsNodeToStrings(idsNode));
            if (!availableIds.containsAll(evidence)) {
                java.util.Set<String> missing = new java.util.HashSet<>(evidence);
                missing.removeAll(availableIds);
                throw new IOException("Question " + questionId + " references missing evidence sessions: " + missing);
            }
        }

        if (sessions.isEmpty() && !questionId.endsWith("_abs")) {
            throw new IOException("Question " + questionId + " has no usable sessions.");
        }
        return new LongMemEvalExample(questionId, questionType, question, answer,
                text(item, "question_date"), sessions, evidence);
    }

    private static List<String> idsNodeToStrings(JsonNode idsNode) {
        List<String> values = new ArrayList<>(idsNode.size());
        for (JsonNode value : idsNode) values.add(value.asText(""));
        return values;
    }

    private static String text(JsonNode node, String field) {
        JsonNode value = node.path(field);
        return value.isMissingNode() || value.isNull() ? "" : value.asText("");
    }

    @FunctionalInterface
    public interface ExampleConsumer {
        void accept(LongMemEvalExample example) throws IOException;
    }

    public record DatasetInspection(int questions, int sessions, int answerMarkedTurns,
                                     int abstentionQuestions, Map<String, Integer> questionTypes) { }
}
