package edu.hdt.context.data;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;
import org.springframework.stereotype.Component;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

@Component
public class LongMemEvalLoader {
    private final ObjectMapper mapper;

    public LongMemEvalLoader(ObjectMapper mapper) { this.mapper = mapper; }

    public List<LongMemEvalExample> load(Path file, int limit) throws IOException {
        if (!Files.isRegularFile(file)) {
            throw new IOException("LongMemEval JSON was not found: " + file.toAbsolutePath()
                    + ". Run ./download_dataset.sh first.");
        }
        JsonNode root = mapper.readTree(file.toFile());
        if (!root.isArray()) throw new IOException("LongMemEval file must contain a JSON array.");
        List<LongMemEvalExample> examples = new ArrayList<>();
        for (JsonNode item : root) {
            if (limit > 0 && examples.size() >= limit) break;
            String questionId = text(item, "question_id");
            String question = text(item, "question");
            String answer = text(item, "answer");
            if (question.isBlank() || answer.isBlank()) continue;
            JsonNode sessionsNode = item.path("haystack_sessions");
            JsonNode idsNode = item.path("haystack_session_ids");
            JsonNode datesNode = item.path("haystack_dates");
            List<MemoryChunk> sessions = new ArrayList<>();
            if (sessionsNode.isArray()) {
                for (int i = 0; i < sessionsNode.size(); i++) {
                    JsonNode turns = sessionsNode.get(i);
                    StringBuilder content = new StringBuilder();
                    if (turns.isArray()) {
                        for (JsonNode turn : turns) {
                            String role = text(turn, "role");
                            String turnText = text(turn, "content");
                            if (!turnText.isBlank()) {
                                content.append(role.isBlank() ? "unknown" : role).append(": ")
                                        .append(turnText).append('\n');
                            }
                        }
                    }
                    String sessionId = idsNode.isArray() && i < idsNode.size()
                            ? idsNode.get(i).asText("session-" + i) : "session-" + i;
                    String date = datesNode.isArray() && i < datesNode.size()
                            ? datesNode.get(i).asText("") : "";
                    if (content.length() > 0) sessions.add(new MemoryChunk(sessionId, date, i, content.toString().trim()));
                }
            }
            if (sessions.isEmpty()) continue;
            List<String> evidence = new ArrayList<>();
            JsonNode evidenceNode = item.path("answer_session_ids");
            if (evidenceNode.isArray()) for (JsonNode n : evidenceNode) evidence.add(n.asText());
            examples.add(new LongMemEvalExample(questionId, text(item, "question_type"), question, answer,
                    text(item, "question_date"), List.copyOf(sessions), List.copyOf(evidence)));
        }
        if (examples.isEmpty()) throw new IOException("No usable examples were found in " + file);
        return examples;
    }

    private static String text(JsonNode node, String field) {
        JsonNode value = node.path(field);
        return value.isMissingNode() || value.isNull() ? "" : value.asText("");
    }
}
