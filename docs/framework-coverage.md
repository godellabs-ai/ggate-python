# Framework Coverage

The SDK is a collector: it captures framework activity and sends it to the Console's scan API
(`GGATE_CONSOLE_URL` + `GGATE_API_KEY`), which is its only destination. Sync mode waits for that
verdict before the framework call proceeds; async mode queues preflight events. Explicit waits and `enforce` calls wait for the Console in either mode. Response/result delivery
checks use `before_delivery` (or `enforce`) while content is still withheld.

## Coverage Matrix

| Framework | Python | Node.js | Integration point | Enforcement |
|---|---:|---:|---|---|
| Microsoft 365 Agents SDK | Yes | Yes | Adapter middleware and public send/update hooks | Incoming content and outgoing delivery in sync mode; internal tools need separate scans |
| LangChain | Yes | Yes | Callback handler | Prompt/tool preflight in sync mode |
| LangGraph | Yes | Yes | LangChain-compatible callback handler | Prompt/tool preflight in sync mode |
| CrewAI | Yes | N/A | CrewAI event listener | Prompt/tool preflight where start events fire |
| AutoGen / AG2 | Yes | Yes | Public `run` / stream method wrapper | Run-boundary preflight |
| OpenAI Chat/Responses | Yes | Yes | OpenAI client wrapper | Prompt preflight, response audit |
| OpenAI Assistants (retired API) | Legacy adapter | Legacy adapter | Files, thread messages, thread runs, tool outputs | Message/run/file preflight; response audit; tool-output enforcement |
| OpenAI Swarm | Yes | Yes | Swarm `run(...)` wrapper plus Chat Completions underneath | Run-boundary preflight |
| LlamaIndex | Yes | Yes | Callback handler | Event-start preflight, event-end audit |
| Haystack | Yes | N/A | Pipeline/Agent `run` wrapper | Run-boundary preflight |
| Semantic Kernel | Yes | Yes | Prompt/function filters | Prompt/function preflight |
| DSPy | Yes | N/A | Module/callable wrapper | Module-call preflight |
| Phidata / Agno | Yes | N/A | Agent `run` / `print_response` wrapper | Run-boundary preflight |

## Official-Docs Basis

- LangChain Python and JS expose callback handlers for LLM/tool lifecycle events.
- LangGraph uses the LangChain callback model for graph execution instrumentation.
- CrewAI exposes event listeners for monitoring integrations.
- AutoGen AgentChat exposes `run` and `run_stream` methods on agents.
- OpenAI shut down the Assistants API on August 26, 2026. The SDK retains its legacy wrapper,
  but that does not make the upstream API available. Use the [Responses migration guide](https://developers.openai.com/api/docs/assistants/migration)
  for new and migrated integrations.
- OpenAI Swarm is stateless and powered by Chat Completions, so the OpenAI chat wrapper covers most
  calls. A direct `run(...)` wrapper is also provided.
- LlamaIndex exposes callback managers/handlers for event start/end.
- Haystack exposes pipeline/agent run surfaces and tracing; the SDK wraps run boundaries rather than
  relying on private internals.
- Semantic Kernel exposes prompt render, function invocation, and automatic function invocation
  filters.
- DSPy documents observability and custom callback/logging patterns; the SDK uses module/callable
  wrappers for deterministic coverage.
- Phidata provides built-in monitoring, but that sends to Phidata. The SDK wraps agent run methods
  so events still flow through Gödel Gate.

## Important Limitations

- Streaming token-by-token blocking is not implemented yet. Streaming wrappers audit the completed
  stream/output when the stream is consumed.
- For frameworks without stable public callbacks, run-boundary wrappers see inputs/outputs but not
  every internal tool step unless the framework exposes it through return values/events.
- Generated files are captured when they pass through visible file APIs or framework payloads. If a
  framework writes directly to disk without an event or API object, the customer must call
  `scan_file(...)` or attach generated-file metadata manually.
- A warning about a package or a downloaded file (`decision.agent_notice`) is added to the tool result the
  model reads by the Semantic Kernel and CrewAI adapters, ModelGuard, the model-client hooks and the
  AgentCore Gateway interceptor. The OpenAI Chat Completions adapter adds it for the last tool result of a
  request only. LangChain callbacks cannot change a tool's result, and neither can the event listener used
  with CrewAI releases that have no execution hooks: read `decision.agent_notice` from your own
  `scan_tool_call(...)` there.
- In sync mode the CrewAI adapter waits for the scan of each tool result, so that its notice is there
  before the model reads the result.
- Files an agent downloads are scanned for malware only when the application calls `scan_download(...)`.
- Python-only frameworks are intentionally not exposed as Node adapters.
- SDK events emit `agent_source: "agent-framework"`; the precise framework remains in
  `collector.labels.framework` and `source.client` for connector/UI resolution.

## References

- LangChain Python callbacks: https://reference.langchain.com/python/langchain-core/callbacks
- LangChain JS callbacks: https://reference.langchain.com/javascript/langchain-core/callbacks/base/CallbackHandlerMethods
- CrewAI event listeners: https://docs.crewai.com/en/concepts/event-listener
- AutoGen AgentChat agents: https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/tutorial/agents.html
- OpenAI Assistants deep dive/deprecation: https://developers.openai.com/api/docs/assistants/deep-dive
- OpenAI Swarm: https://github.com/openai/swarm
- LlamaIndex callbacks: https://developers.llamaindex.ai/python/framework/module_guides/observability/callbacks/
- Haystack tracing: https://docs.haystack.deepset.ai/docs/tracing
- Haystack pipeline breakpoints/snapshot callbacks: https://docs.haystack.deepset.ai/docs/pipeline-breakpoints
- Semantic Kernel filters: https://learn.microsoft.com/en-us/semantic-kernel/concepts/enterprise-readiness/filters
- DSPy observability: https://dspy.ai/tutorials/observability/
- Phidata monitoring: https://docs.phidata.com/monitoring

Microsoft 365 middleware never fetches attachment URLs. Inline card/invoke content is scanned;
remote attachments remain metadata-only. Streaming chunks already delivered cannot be recalled.
The middleware does not instrument the internals of hosted Foundry or Copilot Studio services.
Microsoft Agent Framework and Microsoft Agent 365 are distinct products; this adapter targets
Microsoft 365 Agents SDK only.
