package edu.hdt.context.data;

import java.util.List;

public record LongMemEvalExample(
        String questionId,
        String questionType,
        String question,
        String answer,
        String questionDate,
        List<MemoryChunk> sessions,
        List<String> answerSessionIds) {

    public LongMemEvalExample {
        sessions = List.copyOf(sessions);
        answerSessionIds = List.copyOf(answerSessionIds);
    }

    /** LongMemEval marks abstention items by the _abs suffix in question_id. */
    public boolean abstention() {
        return questionId != null && questionId.endsWith("_abs");
    }

    public List<MemoryTurn> evidenceTurns() {
        return sessions.stream()
                .flatMap(session -> session.sourceTurns().stream())
                .filter(MemoryTurn::hasAnswer)
                .toList();
    }
}
