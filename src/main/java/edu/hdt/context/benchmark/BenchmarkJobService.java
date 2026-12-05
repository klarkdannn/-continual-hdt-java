package edu.hdt.context.benchmark;

import edu.hdt.context.memory.MemoryStrategies;
import org.springframework.stereotype.Service;

import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

@Service
public class BenchmarkJobService {
    private final BenchmarkRunner runner;
    private final RetrievalAuditRunner retrievalAuditRunner;
    private final MemoryStrategies memoryStrategies;
    private final ExecutorService executor = Executors.newSingleThreadExecutor(r -> {
        Thread thread = new Thread(r, "hdt-longmemeval-benchmark");
        thread.setDaemon(true);
        return thread;
    });
    private final AtomicBoolean running = new AtomicBoolean(false);
    private volatile String jobType = "none";
    private volatile String jobStatus = "Not started";
    private volatile Map<String, Object> lastResult = Map.of();
    private volatile String lastError = "";

    public BenchmarkJobService(BenchmarkRunner runner, RetrievalAuditRunner retrievalAuditRunner,
                               MemoryStrategies memoryStrategies) {
        this.runner = runner;
        this.retrievalAuditRunner = retrievalAuditRunner;
        this.memoryStrategies = memoryStrategies;
    }

    public Map<String, Object> start(Path dataset, int limit, List<String> strategies) {
        if (limit < 1 || limit > 500) throw new IllegalArgumentException("limit must be between 1 and 500");
        List<String> methods = validateStrategies(strategies, memoryStrategies.ids());
        return submit("llm-benchmark", limit, methods, () -> runner.run(dataset, limit, methods));
    }

    /** Default quick mode: 2 questions per each of the six categories; summary is omitted due its high LLM cost. */
    public Map<String, Object> startQuick(Path dataset, int perType, long seed, List<String> strategies) {
        if (perType < 1 || perType > 5) throw new IllegalArgumentException("perType must be between 1 and 5");
        List<String> quickDefaults = List.of("recent-window", "bm25-rag", "dense-rag", "hybrid-temporal-rag");
        List<String> methods = validateStrategies(strategies, quickDefaults);
        return submit("quick-stratified-llm", perType * 6, methods,
                () -> runner.runStratified(dataset, perType, seed, methods));
    }

    /** Fast retrieval-only coverage audit over all 500 questions; does not call the LLM or embeddings model. */
    public Map<String, Object> startRetrievalAudit(Path dataset) {
        return submit("full-dataset-retrieval-audit", 500,
                List.of("recent-window", "bm25-rag"), () -> retrievalAuditRunner.run(dataset));
    }

    private List<String> validateStrategies(List<String> requested, List<String> defaults) {
        List<String> methods = requested == null || requested.isEmpty() ? defaults : List.copyOf(requested);
        for (String strategy : methods) {
            if (!memoryStrategies.ids().contains(strategy)) {
                throw new IllegalArgumentException("Unknown memory strategy: " + strategy);
            }
        }
        return methods;
    }

    private Map<String, Object> submit(String type, int questionCount, List<String> methods,
                                       Callable<Map<String, Object>> task) {
        if (!running.compareAndSet(false, true)) {
            throw new IllegalStateException("A benchmark job is already running.");
        }
        jobType = type;
        lastError = "";
        lastResult = Map.of();
        jobStatus = "Accepted; waiting for benchmark worker";
        executor.submit(() -> {
            try {
                jobStatus = "Running";
                lastResult = task.call();
                jobStatus = "Completed";
            } catch (Exception ex) {
                lastError = ex.getMessage() == null ? ex.getClass().getSimpleName() : ex.getMessage();
                jobStatus = "Failed";
            } finally {
                running.set(false);
            }
        });
        Map<String, Object> accepted = new LinkedHashMap<>();
        accepted.put("accepted", true);
        accepted.put("jobType", type);
        accepted.put("status", jobStatus);
        accepted.put("questionCountOrLimit", questionCount);
        accepted.put("strategies", methods);
        if (type.equals("quick-stratified-llm")) {
            accepted.put("note", "The dataset is scanned in full, then a deterministic stratified sample is selected. Hierarchical Summary is excluded by default to keep this check short.");
        } else if (type.equals("full-dataset-retrieval-audit")) {
            accepted.put("note", "All questions are checked with Recent Window and BM25. No LLM generation is performed.");
        }
        return accepted;
    }

    public Map<String, Object> status() {
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("running", running.get());
        result.put("jobType", jobType);
        result.put("jobStatus", jobStatus);
        result.put("lastError", lastError);
        result.put("lastResult", lastResult);
        result.put("benchmark", runner.status());
        result.put("retrievalAudit", retrievalAuditRunner.status());
        return result;
    }
}
