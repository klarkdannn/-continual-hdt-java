package edu.hdt.context.api;

import edu.hdt.context.llm.OllamaGateway;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.web.bind.annotation.*;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;

import java.util.Map;

@RestController
@RequestMapping("/api/chat")
public class InteractiveController {
    private final ChatClient chatClient;
    private final OllamaGateway gateway;

    public InteractiveController(ChatClient.Builder builder, OllamaGateway gateway) {
        this.chatClient = builder.build();
        this.gateway = gateway;
    }

    @PostMapping
    public Map<String, Object> chat(@Valid @RequestBody ChatRequest request) {
        String memory = request.memory() == null ? "" : request.memory();
        String response = chatClient.prompt()
                .system("Answer only from the supplied memory. If the answer is absent, say you do not know. Do not invent facts.")
                .user("MEMORY:\n" + memory + "\n\nQUESTION:\n" + request.question())
                .call().content();
        return Map.of("answer", response == null ? "" : response, "model", gateway.chatModel());
    }

    public record ChatRequest(@NotBlank String question, String memory) { }
}
