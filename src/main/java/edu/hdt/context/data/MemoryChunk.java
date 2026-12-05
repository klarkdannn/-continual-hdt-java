package edu.hdt.context.data;

import java.util.List;

/**
 * A session or a derived summary. sourceSessionIds/sourceTurns preserve provenance for evaluation.
 * Evaluation labels are metadata only; renderers must use text(), never sourceTurns().hasAnswer().
 */
public record MemoryChunk(
        String sessionId,
        String date,
        int order,
        String text,
        List<String> sourceSessionIds,
        List<MemoryTurn> sourceTurns,
        boolean summarized) {

    public MemoryChunk {
        sourceSessionIds = sourceSessionIds == null ? List.of() : List.copyOf(sourceSessionIds);
        sourceTurns = sourceTurns == null ? List.of() : List.copyOf(sourceTurns);
    }

    /** Compatibility constructor for ordinary, non-labelled chunks and unit tests. */
    public MemoryChunk(String sessionId, String date, int order, String text) {
        this(sessionId, date, order, text,
                sessionId == null || sessionId.isBlank() ? List.of() : List.of(sessionId),
                List.of(), false);
    }
}
