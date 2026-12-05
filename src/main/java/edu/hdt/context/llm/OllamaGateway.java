package edu.hdt.context.llm;

import tools.jackson.databind.JsonNode;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Component
public class OllamaGateway {
    private final RestClient rest;
    private final String chatModel;
    private final String embeddingModel;
    private final int contextTokens;
    private final double temperature;

    public OllamaGateway(
            @Value("${hdt.ollama.base-url}") String baseUrl,
            @Value("${hdt.ollama.chat-model}") String chatModel,
            @Value("${hdt.ollama.embedding-model}") String embeddingModel,
            @Value("${hdt.ollama.num-ctx}") int contextTokens,
            @Value("${hdt.ollama.temperature}") double temperature) {
        this.rest = RestClient.builder().baseUrl(baseUrl).build();
        this.chatModel = chatModel;
        this.embeddingModel = embeddingModel;
        this.contextTokens = contextTokens;
        this.temperature = temperature;
    }

    public ChatResult chat(String system, String user) {
        return chat(system, user, 192);
    }

    public ChatResult chat(String system, String user, int numPredict) {
        if (numPredict < 1 || numPredict > 4096) {
            throw new IllegalArgumentException("numPredict must be between 1 and 4096");
        }
        long start = System.nanoTime();
        Map<String, Object> body = new HashMap<>();
        body.put("model", chatModel);
        body.put("stream", false);
        body.put("think", false);
        body.put("messages", List.of(
                Map.of("role", "system", "content", system),
                Map.of("role", "user", "content", user)));
        body.put("options", Map.of("temperature", temperature, "num_ctx", contextTokens, "num_predict", numPredict));
        JsonNode response = rest.post().uri("/api/chat").contentType(MediaType.APPLICATION_JSON)
                .body(body).retrieve().body(JsonNode.class);
        long wallMs = (System.nanoTime() - start) / 1_000_000;
        if (response == null) throw new IllegalStateException("Ollama returned an empty response.");
        String content = response.path("message").path("content").asText("");
        return new ChatResult(content,
                response.path("prompt_eval_count").asInt(0),
                response.path("eval_count").asInt(0),
                response.path("total_duration").asLong(0) / 1_000_000,
                response.path("prompt_eval_duration").asLong(0) / 1_000_000,
                response.path("eval_duration").asLong(0) / 1_000_000,
                wallMs);
    }

    public List<double[]> embed(List<String> texts) {
        if (texts.isEmpty()) return List.of();
        List<double[]> result = new ArrayList<>();
        for (int start = 0; start < texts.size(); start += 32) {
            List<String> batch = texts.subList(start, Math.min(texts.size(), start + 32));
            JsonNode response = rest.post().uri("/api/embed").contentType(MediaType.APPLICATION_JSON)
                    .body(Map.of("model", embeddingModel, "input", batch))
                    .retrieve().body(JsonNode.class);
            if (response == null || !response.path("embeddings").isArray())
                throw new IllegalStateException("Embedding response is invalid. Is '" + embeddingModel + "' installed?");
            for (JsonNode vector : response.path("embeddings")) {
                double[] values = new double[vector.size()];
                for (int i = 0; i < vector.size(); i++) values[i] = vector.get(i).asDouble();
                result.add(values);
            }
        }
        return result;
    }

    public Map<String, Object> health() {
        try {
            JsonNode response = rest.get().uri("/api/tags").retrieve().body(JsonNode.class);
            List<String> installed = new ArrayList<>();
            List<Map<String, Object>> modelDetails = new ArrayList<>();
            if (response != null && response.path("models").isArray()) {
                for (JsonNode item : response.path("models")) {
                    String name = item.path("name").asText("");
                    installed.add(name);
                    modelDetails.add(Map.of("name", name,
                            "digest", item.path("digest").asText(""),
                            "sizeBytes", item.path("size").asLong(0)));
                }
            }
            String version = "unknown";
            try {
                JsonNode versionResponse = rest.get().uri("/api/version").retrieve().body(JsonNode.class);
                if (versionResponse != null) version = versionResponse.path("version").asText("unknown");
            } catch (Exception ignored) { }
            return Map.of(
                    "reachable", true,
                    "version", version,
                    "chatModel", chatModel,
                    "chatModelInstalled", isInstalled(chatModel, installed),
                    "embeddingModel", embeddingModel,
                    "embeddingModelInstalled", isInstalled(embeddingModel, installed),
                    "installedModels", installed,
                    "modelDetails", modelDetails);
        } catch (Exception ex) {
            return Map.of("reachable", false, "chatModel", chatModel,
                    "embeddingModel", embeddingModel, "error", ex.getMessage() == null ? "Ollama is unavailable" : ex.getMessage());
        }
    }

    public Map<String, Object> runtimeInfo() {
        try {
            JsonNode response = rest.get().uri("/api/ps").retrieve().body(JsonNode.class);
            List<Map<String, Object>> models = new ArrayList<>();
            if (response != null && response.path("models").isArray()) {
                for (JsonNode item : response.path("models")) {
                    Map<String, Object> row = new HashMap<>();
                    row.put("name", item.path("name").asText(""));
                    row.put("sizeBytes", item.path("size").asLong(0));
                    row.put("sizeVramBytes", item.path("size_vram").asLong(0));
                    row.put("expiresAt", item.path("expires_at").asText(""));
                    models.add(row);
                }
            }
            return Map.of("available", true, "loadedModels", models);
        } catch (Exception ex) {
            return Map.of("available", false, "error", ex.getMessage() == null ? "Runtime information unavailable" : ex.getMessage());
        }
    }

    private static boolean isInstalled(String model, List<String> installed) {
        return installed.stream().anyMatch(m -> m.equals(model) || m.startsWith(model + ":"));
    }

    public String chatModel() { return chatModel; }
    public String embeddingModel() { return embeddingModel; }
    public int contextTokens() { return contextTokens; }
    public double temperature() { return temperature; }

    public record ChatResult(String content, int promptTokens, int generatedTokens,
                             long totalMs, long promptEvalMs, long generationMs, long wallMs) { }
}
