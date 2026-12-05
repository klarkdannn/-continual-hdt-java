package edu.hdt.context.benchmark;

import org.springframework.stereotype.Service;
import edu.hdt.context.memory.MemoryStrategies;

import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

@Service
public class BenchmarkJobService {
    private final BenchmarkRunner runner;
    private final MemoryStrategies memoryStrategies;
    private final ExecutorService executor = Executors.newSingleThreadExecutor(r -> {
        Thread thread = new Thread(r, "hdt-longmemeval-benchmark");
        thread.setDaemon(true);
        return thread;
    });
    private final AtomicBoolean running = new AtomicBoolean(false);
    private volatile String jobStatus = "Not started";
    private volatile Map<String, Object> lastResult = Map.of();
    private volatile String lastError = "";

    public BenchmarkJobService(BenchmarkRunner runner, MemoryStrategies memoryStrategies) {
        this.runner = runner;
        this.memoryStrategies = memoryStrategies;
    }

    public Map<String, Object> start(Path dataset, int limit, List<String> strategies) {
        if (limit < 1 || limit > 500) throw new IllegalArgumentException("limit must be between 1 and 500");
        if (strategies != null) {
            for (String strategy : strategies) {
                if (!memoryStrategies.ids().contains(strategy)) {
                    throw new IllegalArgumentException("Unknown memory strategy: " + strategy);
                }
            }
        }
        if (!running.compareAndSet(false, true)) {
            throw new IllegalStateException("A benchmark job is already running.");
        }
        lastError = "";
        lastResult = Map.of();
        jobStatus = "Accepted; waiting for benchmark worker";
        executor.submit(() -> {
            try {
                jobStatus = "Running";
                lastResult = runner.run(dataset, limit, strategies);
                jobStatus = "Completed";
            } catch (Exception ex) {
                lastError = ex.getMessage() == null ? ex.getClass().getSimpleName() : ex.getMessage();
                jobStatus = "Failed";
            } finally {
                running.set(false);
            }
        });
        return Map.of("accepted", true, "status", jobStatus, "questionsLimit", limit,
                "strategies", strategies == null ? List.of("all") : strategies);
    }

    public Map<String, Object> status() {
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("running", running.get());
        result.put("jobStatus", jobStatus);
        result.put("lastError", lastError);
        result.put("lastResult", lastResult);
        result.put("benchmark", runner.status());
        return result;
    }
}
