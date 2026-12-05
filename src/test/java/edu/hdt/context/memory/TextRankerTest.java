package edu.hdt.context.memory;

import edu.hdt.context.data.MemoryChunk;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertTrue;

class TextRankerTest {
    @Test
    void bm25RanksTheSessionContainingTheQueryTermsHigher() {
        MemoryChunk relevant = new MemoryChunk("s1", "2025-01-01", 0,
                "The user prefers hiking in the mountains every weekend.");
        MemoryChunk unrelated = new MemoryChunk("s2", "2025-01-02", 1,
                "The user bought a new desk lamp for the home office.");

        Map<MemoryChunk, Double> scores = TextRanker.bm25("hiking mountains", List.of(relevant, unrelated));

        assertTrue(scores.get(relevant) > scores.get(unrelated));
    }
}
