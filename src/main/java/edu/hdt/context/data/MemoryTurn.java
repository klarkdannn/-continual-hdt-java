package edu.hdt.context.data;

/** One source turn. The hasAnswer flag is evaluator metadata and must never be rendered into a model prompt. */
public record MemoryTurn(String sessionId, int index, String role, String content, boolean hasAnswer) {
    public String turnId() {
        return sessionId + "#" + index;
    }
}
