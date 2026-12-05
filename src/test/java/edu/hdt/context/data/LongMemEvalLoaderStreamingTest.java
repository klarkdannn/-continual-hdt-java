package edu.hdt.context.data;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tools.jackson.databind.DeserializationFeature;
import tools.jackson.databind.json.JsonMapper;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

class LongMemEvalLoaderStreamingTest {

    @TempDir
    Path tempDir;

    @Test
    void readsMultipleObjectsInsideOneTopLevelArrayWhenTrailingTokenCheckIsEnabled() throws Exception {
        // Jackson 3 enables FAIL_ON_TRAILING_TOKENS by default. Reading an
        // individual array element must not treat the next sibling as bad data.
        var mapper = JsonMapper.builder()
                .enable(DeserializationFeature.FAIL_ON_TRAILING_TOKENS)
                .build();
        var loader = new LongMemEvalLoader(mapper);
        Path file = tempDir.resolve("two-questions.json");
        Files.writeString(file, """
                [
                  {
                    "question_id": "q1",
                    "question_type": "single-session-user",
                    "question": "Where does the user study?",
                    "answer": "ENU",
                    "question_date": "2023/05/20 (Sat) 02:21",
                    "haystack_sessions": [[{"role":"user","content":"I study at ENU.","has_answer":true}]],
                    "haystack_session_ids": ["s1"],
                    "haystack_dates": ["2023/05/19 (Fri) 02:21"],
                    "answer_session_ids": ["s1"]
                  },
                  {
                    "question_id": "q2",
                    "question_type": "multi-session",
                    "question": "What did the user study?",
                    "answer": "Computer science",
                    "question_date": "2023/05/21 (Sun) 02:21",
                    "haystack_sessions": [[{"role":"user","content":"I study computer science.","has_answer":true}]],
                    "haystack_session_ids": ["s2"],
                    "haystack_dates": ["2023/05/20 (Sat) 02:21"],
                    "answer_session_ids": ["s2"]
                  }
                ]
                """);

        assertEquals(2, loader.countQuestions(file));
        AtomicInteger consumed = new AtomicInteger();
        assertEquals(2, loader.forEach(file, 0, example -> consumed.incrementAndGet()));
        assertEquals(2, consumed.get());
        assertEquals("q1", loader.load(file, 1).get(0).questionId());
    }

    @Test
    void rejectsContentAfterTopLevelArray() throws Exception {
        var mapper = JsonMapper.builder()
                .enable(DeserializationFeature.FAIL_ON_TRAILING_TOKENS)
                .build();
        var loader = new LongMemEvalLoader(mapper);
        Path file = tempDir.resolve("trailing-content.json");
        Files.writeString(file, "[] {}\n");

        assertThrows(IOException.class, () -> loader.countQuestions(file));
    }
}
