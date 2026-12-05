package edu.hdt.context.memory;

import edu.hdt.context.data.MemoryChunk;

import java.util.List;

public record MemorySelection(String strategy, List<MemoryChunk> selected, int contextChars,
                              long retrievalMs, long preparationMs) { }
