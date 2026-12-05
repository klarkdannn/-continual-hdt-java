package edu.hdt.context.api;

import edu.hdt.context.benchmark.BenchmarkJobService;
import edu.hdt.context.benchmark.BenchmarkRunner;
import edu.hdt.context.memory.MemoryStrategies;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.Max;
import org.springframework.validation.annotation.Validated;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

@RestController
@Validated
@RequestMapping("/api")
public class BenchmarkController {
    private final BenchmarkRunner benchmark;
    private final BenchmarkJobService jobs;
    private final MemoryStrategies strategies;

    public BenchmarkController(BenchmarkRunner benchmark, BenchmarkJobService jobs, MemoryStrategies strategies) {
        this.benchmark = benchmark;
        this.jobs = jobs;
        this.strategies = strategies;
    }

    @GetMapping("/health")
    public Map<String, Object> health() { return benchmark.status(); }

    @GetMapping("/strategies")
    public Map<String, Object> strategies() { return Map.of("strategies", strategies.ids()); }

    @PostMapping("/benchmark/run")
    public ResponseEntity<?> run(@RequestParam(required = false) String dataset,
                                 @RequestParam(defaultValue = "5") @Min(1) @Max(500) int limit,
                                 @RequestParam(required = false) List<String> strategies) {
        try {
            Map<String, Object> accepted = jobs.start(
                    dataset == null || dataset.isBlank() ? null : Path.of(dataset), limit, strategies);
            return ResponseEntity.accepted().body(accepted);
        } catch (Exception ex) {
            return ResponseEntity.badRequest().body(Map.of("error", ex.getMessage()));
        }
    }

    @PostMapping("/benchmark/quick")
    public ResponseEntity<?> quick(@RequestParam(required = false) String dataset,
                                    @RequestParam(defaultValue = "2") @Min(1) @Max(5) int perType,
                                    @RequestParam(defaultValue = "2026") long seed,
                                    @RequestParam(required = false) List<String> strategies) {
        try {
            Map<String, Object> accepted = jobs.startQuick(
                    dataset == null || dataset.isBlank() ? null : Path.of(dataset), perType, seed, strategies);
            return ResponseEntity.accepted().body(accepted);
        } catch (Exception ex) {
            return ResponseEntity.badRequest().body(Map.of("error", ex.getMessage()));
        }
    }

    @PostMapping("/benchmark/retrieval-audit")
    public ResponseEntity<?> retrievalAudit(@RequestParam(required = false) String dataset) {
        try {
            Map<String, Object> accepted = jobs.startRetrievalAudit(
                    dataset == null || dataset.isBlank() ? null : Path.of(dataset));
            return ResponseEntity.accepted().body(accepted);
        } catch (Exception ex) {
            return ResponseEntity.badRequest().body(Map.of("error", ex.getMessage()));
        }
    }

    @GetMapping("/benchmark/status")
    public Map<String, Object> status() { return jobs.status(); }
}
