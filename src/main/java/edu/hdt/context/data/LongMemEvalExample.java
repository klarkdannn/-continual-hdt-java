package edu.hdt.context.data;

import java.util.List;

public record LongMemEvalExample(
        String questionId,
        String questionType,
        String question,
        String answer,
        String questionDate,
        List<MemoryChunk> sessions,
        List<String> answerSessionIds) { }
