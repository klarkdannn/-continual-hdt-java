package edu.hdt.context.memory;

import edu.hdt.context.data.LongMemEvalExample;

public interface MemoryStrategy {
    String id();
    MemorySelection select(LongMemEvalExample example, int maxContextChars, int topK);
}
