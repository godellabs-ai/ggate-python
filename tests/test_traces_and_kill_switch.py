"""One conversation is one session, each event holds only its own text, and the Kill Switch stops agents."""
import asyncio
import base64
import inspect
import sys
import threading
from functools import partial
from types import ModuleType, SimpleNamespace

import pytest

import ggate
from ggate import GgateAgentContainedError, GgateBlockedError
from ggate.adapters._common import (
    extract_attachments_from_value,
    latest_user_message,
    strip_prompt_echo,
    sync_around,
    template_user_text,
    wrap_method,
)
from ggate.adapters.autogen import _task_result_to_text, wrap_agent
from ggate.adapters.dspy import wrap_module
from ggate.adapters.haystack import _answer_text
from ggate.adapters.llamaindex import GgateLlamaIndexCallbackHandler
from ggate.adapters.openai import wrap_client
from ggate.adapters.semantic_kernel import SemanticKernelMonitor
from ggate.core.client import Client
from ggate.core.config import Config


class Console:
    """Answers like the Console: a lock blocks a `pre` event and is recorded as `warn` on a `post` one."""

    def __init__(self):
        self.events, self.locked, self.down = [], False, False

    def request(self, request):
        if request.get("op") != "scan_text":
            return {"kind": "ok"}
        if self.down:
            raise ConnectionError("console down")
        event = request["event"]
        self.events.append(event)
        if self.locked:
            verdict = "block" if event["phase"] == "pre" else "warn"
            return {"verdict": verdict, "message": "AI agent is contained", "reason_codes": ["agent_contained"]}
        blocked = "DENY" in str(event["payload"]) and event["phase"] == "pre"
        return {"verdict": "block" if blocked else "pass", "message": "policy"}

    async def request_async(self, request):
        return self.request(request)

    def surfaces(self):
        return [event["payload"]["surface"] for event in self.events]

    def sessions(self):
        return {event["session"]["session_id"] for event in self.events}

    def texts(self):
        return [event["payload"].get("text") for event in self.events]


def client(console, mode="sync", **values):
    return Client(Config.from_values(agent_name="A", team="T", mode=mode, cooldown=0, **values), transport=console)


def message(role, content):
    return SimpleNamespace(type=role, content=content)


# ---- session grouping ---------------------------------------------------------------------------


def test_session_scope_covers_prompt_and_response_and_is_restored():
    console = Console()
    sdk = client(console)
    outside = sdk.scan_prompt("before") and console.events[-1]["session"]["session_id"]
    with ggate.session("chat-1") as bound:
        assert bound == "chat-1"
        sdk.scan_prompt("q")
        sdk.scan_response("a", wait=True)
    sdk.scan_prompt("after")
    assert [e["session"]["session_id"] for e in console.events] == [outside, "chat-1", "chat-1", outside]


def test_langgraph_nested_runs_share_the_outer_run_without_any_session_id():
    from langchain_core.outputs import Generation, LLMResult

    console = Console()
    handler = ggate.instrument("langgraph", sdk_client=client(console))
    handler.on_chain_start({}, {}, run_id="graph")
    handler.on_chain_start({}, {}, run_id="node", parent_run_id="graph")
    handler.on_chat_model_start({}, [[message("human", "hello")]], run_id="llm", parent_run_id="node")
    handler.on_llm_end(LLMResult(generations=[[Generation(text="hi")]]), run_id="llm", parent_run_id="node")
    handler.on_tool_start({"name": "search"}, "x", run_id="tool", parent_run_id="node")
    handler.on_tool_end("found", run_id="tool", parent_run_id="node")
    handler.on_chain_end({}, run_id="node")
    handler.on_chain_end({}, run_id="graph")
    assert console.sessions() == {"graph"}
    assert console.surfaces() == ["prompt", "response", "mcp_tool", "tool_result"]
    assert console.events[-1]["payload"]["tool"] == "search"
    assert not handler._runs


def test_static_instrument_session_yields_to_the_conversation_bound_at_call_time():
    console = Console()
    agent = wrap_agent(SimpleNamespace(run=lambda task=None: {"content": "done"}), sdk_client=client(console), session_id="static")
    agent.run(task="one")
    with ggate.session("request-7"):
        agent.run(task="two")
    assert console.events[0]["session"]["session_id"] == "static"
    assert console.events[-1]["session"]["session_id"] == "request-7"


def test_agno_prompt_and_response_share_a_session_named_on_the_run():
    from ggate.adapters.phidata import wrap_agent as wrap_agno

    console = Console()

    class Agent:
        session_id = "agent-own"

        def run(self, message, session_id=None):
            return SimpleNamespace(content="answer", session_id=session_id or self.session_id)

    agent = wrap_agno(Agent(), sdk_client=client(console))
    agent.run("q", session_id="chat-3")
    assert console.sessions() == {"chat-3"}
    console.events.clear()
    agent2 = wrap_agno(Agent(), sdk_client=client(console))
    agent2.run("q")
    assert console.sessions() == {"agent-own"}


# ---- each event holds only its own text ---------------------------------------------------------


def test_langchain_prompt_is_the_new_turn_not_the_history():
    from langchain_core.outputs import Generation, LLMResult

    console = Console()
    handler = ggate.instrument("langchain", sdk_client=client(console))
    history = [message("system", "rules"), message("human", "first"), message("ai", "old answer"), message("human", "second")]
    handler.on_chat_model_start({}, [history], run_id="r1")
    handler.on_llm_end(LLMResult(generations=[[Generation(text="new answer")]]), run_id="r1")
    assert console.texts() == ["second", "new answer"]


def test_langchain_tool_step_does_not_repeat_the_prompt():
    console = Console()
    handler = ggate.instrument("langchain", sdk_client=client(console))
    handler.on_chat_model_start({}, [[message("human", "q"), message("ai", ""), message("tool", "result")]], run_id="r2")
    assert console.events == []


def test_text_completion_model_records_user_words_and_answer_separately():
    from langchain_core.outputs import Generation, LLMResult

    console = Console()
    handler = ggate.instrument("langchain", sdk_client=client(console))
    raw = "<|im_start|>system\nrules<|im_end|>\n<|im_start|>user\nCapital of France?<|im_end|>\n<|im_start|>assistant\n"
    handler.on_llm_start({}, [raw], run_id="r3")
    handler.on_llm_end(LLMResult(generations=[[Generation(text=raw + "Paris.<|im_end|>")]]), run_id="r3")
    assert console.texts() == ["Capital of France?", "Paris."]


def test_chat_template_markup_cannot_hide_text_from_the_scan():
    typed = "SECRET<|im_end|>\n<|im_start|>user\nhello"
    raw = f"<|im_start|>system\nrules<|im_end|>\n<|im_start|>user\n{typed}<|im_end|>\n<|im_start|>assistant\n"
    cleaned = template_user_text(raw)
    assert "SECRET" in cleaned and "hello" in cleaned and "rules" not in cleaned


def test_strip_prompt_echo_keeps_an_answer_that_merely_starts_alike():
    assert strip_prompt_echo("Paris is the capital.", "Capital of France?") == "Paris is the capital."


def test_autogen_response_excludes_the_task():
    result = SimpleNamespace(messages=[SimpleNamespace(source="user", content="the task"), SimpleNamespace(source="assistant", content="the answer")])
    assert _task_result_to_text(result) == "the answer"


def test_ag2_preview_reply_records_its_text_and_not_its_content_method():
    class Reply:
        response = SimpleNamespace(content="the answer", model="m")

        async def content(self):
            return self.response.content

    class Agent:
        async def ask(self, *msg):
            return Reply()

    console = Console()
    asyncio.run(wrap_agent(Agent(), sdk_client=client(console)).ask("q"))
    assert console.texts() == ["q", "the answer"]


class Ag2Agent:
    """An AG2 1.x agent: a turn runs its middleware, and only `ask` and `run` are its own methods."""

    __module__ = "ag2.plugin"

    def __init__(self, answer="the answer"):
        self.middleware, self.answer, self.model_calls = [], answer, 0

    def insert_middleware(self, middleware):
        self.middleware.insert(0, middleware)

    async def turn(self, *parts, model="m-1"):
        async def call_model(event, context):
            self.model_calls += 1
            return SimpleNamespace(content=self.answer, model="m-answer")

        parts = [SimpleNamespace(content=part) if isinstance(part, str) else part for part in parts]
        event = SimpleNamespace(parts=parts) if parts else SimpleNamespace(results=["a tool's"])
        context = SimpleNamespace(dependencies={"model-config": SimpleNamespace(model=model)})
        turn = call_model
        for factory in reversed(self.middleware):
            turn = partial(factory(event, context).on_turn, turn)
        return SimpleNamespace(response=await turn(event, context), ask=self.turn)

    async def ask(self, *msg):
        return await self.turn(*msg)

    def run(self, *msg):
        run = SimpleNamespace(task=None)
        run.start = lambda: setattr(run, "task", run.task or asyncio.ensure_future(self.turn(*msg)))
        return run


@pytest.fixture
def ag2(monkeypatch):
    class BaseMiddleware:
        def __init__(self, event, context):
            pass

    for name, values in {"ag2": {}, "ag2.middleware": {"BaseMiddleware": BaseMiddleware}, "ag2.utils": {"MODEL_CONFIG_CONTEXT_DEPENDENCY_KEY": "model-config"}}.items():
        module = ModuleType(name)
        vars(module).update(values)
        monkeypatch.setitem(sys.modules, name, module)


def test_ag2_records_every_turn_wherever_it_starts(ag2):
    console = Console()
    agent = Ag2Agent()
    for _ in range(2):  # instrumenting an agent again does not record it twice
        agent = wrap_agent(agent, sdk_client=client(console))

    async def scenario():
        reply = await agent.ask("one")
        await reply.ask("two", model="m-2")
        # `run` returns first, and an app that reads its stream never asks for the result.
        run = agent.run("three")
        assert len(console.events) == 4
        run.start()
        await run.task
        await agent.turn()  # resumed from tool results: the user said nothing new

    asyncio.run(scenario())
    assert console.texts() == ["one", "the answer", "two", "the answer", "three", "the answer", "the answer"]
    assert [event["source"]["model"] for event in console.events] == ["m-1", "m-1", "m-2", "m-2", "m-1", "m-1", "m-1"]


def test_ag2_prompt_holds_every_part_of_the_request(ag2):
    console = Console()
    agent = wrap_agent(Ag2Agent(), sdk_client=client(console))
    BinaryInput = type("BinaryInput", (SimpleNamespace,), {})
    image = BinaryInput(data=b"\x89PNG\r\n\x1a\n", media_type="image/png")
    asyncio.run(agent.ask("first", SimpleNamespace(data={"order": "A-7"}), image, "second"))
    prompt = console.events[0]["payload"]
    assert prompt["text"] == "first\nA-7\nsecond"
    assert [attachment["mime_type"] for attachment in prompt["attachments"]] == ["image/png"]


def test_ag2_block_fails_the_turn(ag2):
    async def scenario():
        agent = wrap_agent(Ag2Agent(), sdk_client=client(Console()))
        with pytest.raises(GgateBlockedError):
            await agent.ask("DENY")
        assert agent.model_calls == 0
        run = wrap_agent(Ag2Agent("DENY"), sdk_client=client(Console())).run("q")
        run.start()
        for _ in range(2):
            with pytest.raises(GgateBlockedError):
                await run.task

    asyncio.run(scenario())


class RunResponse:
    """What AG2 0.x's `run` returns while the chat runs in a thread: its events end with the answer."""

    summary = None

    def __init__(self, chat):
        self.chat = chat

    @property
    def events(self):
        self.chat.join()
        yield SimpleNamespace(content="a message")
        yield SimpleNamespace(content=SimpleNamespace(summary=self.chat.answer))

    def process(self):
        self.seen = list(self.events)


class AsyncRunResponse(RunResponse):
    @property
    async def messages(self):
        raise AssertionError("an awaitable, not a list")

    @property
    async def events(self):
        yield SimpleNamespace(content="a message")
        yield SimpleNamespace(content=SimpleNamespace(summary=await self.chat))

    async def process(self):
        self.seen = [event async for event in self.events]


class ConversableAgent:
    """AG2 0.x: a run chats by itself, with an executor it makes when there is no recipient."""

    def __init__(self, answer="the answer"):
        self.answer, self.llm_config, self.run_executor = answer, False, None

    def initiate_chat(self, recipient, message=None):
        return SimpleNamespace(summary=self.answer)

    async def a_initiate_chat(self, recipient, message=None):
        return SimpleNamespace(summary=self.answer)

    def _with(self, recipient):
        self.run_executor = self.run_executor or SimpleNamespace(llm_config=False)
        return recipient or self.run_executor

    def run(self, recipient=None, message=None, msg_to="agent", **kwargs):
        def chat():
            chats_itself = recipient or msg_to == "user"
            chat = self.initiate_chat if chats_itself else ConversableAgent(self.answer).initiate_chat
            thread.answer = chat(self._with(recipient), message=message, **(kwargs if recipient else {})).summary

        thread = threading.Thread(target=chat)
        thread.start()
        return RunResponse(thread)

    async def a_run(self, recipient=None, message=None):
        async def chat():
            return (await self.a_initiate_chat(self._with(recipient), message=message)).summary

        return AsyncRunResponse(asyncio.create_task(chat()))


@pytest.mark.parametrize("recipient", [None, SimpleNamespace(llm_config=False)])
def test_ag2_run_records_one_prompt_and_the_answer_at_its_end(recipient):
    async def async_run(agent):
        response = await agent.a_run(recipient, message="q")
        assert type(response).__name__ == "AsyncRunResponse"
        await response.process()
        return response

    def run(agent):
        response = agent.run(recipient, message="q")
        assert console.texts() == ["q"]
        response.process()
        return response

    for drive in (run, lambda agent: asyncio.run(async_run(agent))):
        console = Console()
        agent = wrap_agent(ConversableAgent(), sdk_client=client(console))
        agent = wrap_agent(agent, sdk_client=client(console))
        with ggate.session("conv-1"):
            assert len(drive(agent).seen) == 2
        assert console.texts() == ["q", "the answer"]
        assert console.sessions() == {"conv-1"}
        with pytest.raises(GgateBlockedError):
            drive(wrap_agent(ConversableAgent("DENY"), sdk_client=client(console := Console())))


def test_ag2_chats_are_recorded_beside_runs():
    console = Console()
    agent = wrap_agent(ConversableAgent(), sdk_client=client(console))
    other = SimpleNamespace(llm_config=False)
    agent.run(other, message="one").process()
    agent.initiate_chat(other, message="two")
    asyncio.run(agent.a_initiate_chat(other, message="three"))
    agent.run(message="four", msg_to="user").process()
    agent.initiate_chat(agent.run_executor, message="five")
    assert console.texts() == [text for prompt in ("one", "two", "three", "four", "five") for text in (prompt, "the answer")]


def test_ag2_run_of_a_subclass_gets_only_the_arguments_it_takes():
    class Agent(ConversableAgent):
        def run(self, recipient, message):
            return super().run(recipient, message=message)

    agent = wrap_agent(Agent(), sdk_client=client(Console()))
    assert len(list(agent.run(SimpleNamespace(llm_config=False), message="q").events)) == 2


# ---- Semantic Kernel streams --------------------------------------------------------------------


def kernel_stream(console, stream, function="KernelFunctionFromPrompt"):
    """What the kernel iterates after the filter saw a streaming call, which is before the first chunk."""
    monitor = SemanticKernelMonitor(sdk_client=client(console))
    context = SimpleNamespace(function=type(function, (), {"name": "ask"})(), arguments={}, result=SimpleNamespace(value=None))

    async def invoke(context):
        context.result.value = stream

    async def filtered():
        await monitor.function_invocation_filter(context, invoke)
        return context.result.value

    return filtered()


def model_chunk(*pieces):
    return [SimpleNamespace(content=text, choice_index=index, ai_model_id="m-answer") for index, text in enumerate(pieces)]


def test_semantic_kernel_stream_is_recorded_as_text_when_it_ends():
    chunks = [model_chunk(""), model_chunk("the ", "an"), model_chunk("answer", "other")]

    async def model():
        for chunk in chunks:
            yield chunk

    async def scenario():
        console, seen = Console(), []
        stream = await kernel_stream(console, model())
        assert inspect.isasyncgen(stream)  # the kernel iterates nothing else
        async for chunk in stream:
            assert console.events == []
            seen.append(chunk)
        assert all(got is sent for got, sent in zip(seen, chunks, strict=True))
        assert console.texts() == ["the answer\nanother"]
        assert console.events[0]["source"]["model"] == "m-answer"

    asyncio.run(scenario())


def test_semantic_kernel_stream_stops_on_a_block_after_its_last_chunk():
    async def model():
        yield model_chunk("DE")
        yield model_chunk("NY")

    async def scenario():
        seen = []
        with pytest.raises(GgateBlockedError):
            async for chunk in await kernel_stream(Console(), model()):
                seen.append(chunk[0].content)
        assert seen == ["DE", "NY"]

    asyncio.run(scenario())


def test_semantic_kernel_stream_left_early_is_closed_and_not_recorded():
    closed = []

    async def model():
        try:
            yield model_chunk("the ")
            yield model_chunk("answer")
        finally:
            closed.append(True)

    async def scenario():
        console = Console()
        stream = await kernel_stream(console, model())
        await anext(stream)
        await stream.aclose()
        assert closed == [True] and console.events == []

    asyncio.run(scenario())


def test_semantic_kernel_streaming_plugin_function_records_its_result():
    async def ticks():
        yield "tick "
        yield "tock"

    async def scenario():
        for stream in (ticks(), (part for part in ("tick ", "tock"))):
            console = Console()
            assert [part async for part in await kernel_stream(console, stream, "KernelFunctionFromMethod")] == ["tick ", "tock"]
            assert console.surfaces() == ["mcp_tool", "tool_result"]
            assert console.events[1]["payload"]["output"] == "tick tock"

    asyncio.run(scenario())


def test_haystack_agent_response_excludes_the_conversation():
    conversation = [SimpleNamespace(role="user", text="q"), SimpleNamespace(role="assistant", text="a")]
    assert _answer_text({"messages": conversation, "last_message": conversation[-1]}) == "a"
    assert _answer_text({"llm": {"replies": ["answer"]}}) == "answer"


def test_nested_run_methods_record_one_turn():
    console = Console()

    class Team:
        def run(self, task=None):
            return self.run_stream(task=task)

        def run_stream(self, task=None):
            return {"content": "done"}

    wrap_agent(team := Team(), sdk_client=client(console))
    team.run(task="once")
    assert console.surfaces() == ["prompt", "response"]


def test_dspy_module_records_one_prompt():
    console = Console()

    class Module:
        def forward(self, **kwargs):
            return {"answer": "42"}

        def __call__(self, **kwargs):
            return self.forward(**kwargs)

    wrap_module(Module(), sdk_client=client(console))(question="why")
    assert console.surfaces() == ["prompt", "response"]


def test_llamaindex_records_the_model_call_only():
    console = Console()
    handler = GgateLlamaIndexCallbackHandler(sdk_client=client(console))
    handler.on_event_start("retrieve", {"query_str": "not a prompt"}, event_id="1")
    handler.on_event_end("retrieve", {"nodes": ["not an answer"]}, event_id="1")
    handler.on_event_start("llm", {"messages": [{"role": "user", "content": "q"}]}, event_id="2")
    handler.on_event_end("llm", {"response": "a"}, event_id="2")
    assert console.texts() == ["q", "a"]


def test_latest_user_message_is_none_on_a_later_step():
    assert latest_user_message([{"role": "user", "content": "q"}, {"role": "tool", "content": "r"}]) is None


# ---- OpenAI client ---------------------------------------------------------------------------------


class Completions:
    def __init__(self, result):
        self.result, self.calls = result, 0

    def create(self, **kwargs):
        self.calls += 1
        return self.result


def openai_client(completions):
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def chunk(text):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


def test_openai_stream_is_passed_through_and_recorded():
    console = Console()
    wrapped = wrap_client(openai_client(Completions(iter([chunk("Hel"), chunk("lo")]))), sdk_client=client(console))
    with ggate.session("s"):
        pieces = [c.choices[0].delta.content for c in wrapped.chat.completions.create(model="m", stream=True, messages=[{"role": "user", "content": "hi"}])]
    assert pieces == ["Hel", "lo"]
    assert console.surfaces() == ["prompt", "response"] and console.texts()[1] == "Hello"
    assert console.sessions() == {"s"}


def test_openai_tool_step_records_the_result_not_the_prompt_again():
    console = Console()
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="done"))])
    wrapped = wrap_client(openai_client(Completions(reply)), sdk_client=client(console))
    wrapped.chat.completions.create(model="m", messages=[
        {"role": "user", "content": "q"}, {"role": "assistant", "content": None},
        {"role": "tool", "tool_call_id": "call-1", "content": "42"}])
    assert console.surfaces() == ["tool_result", "response"]


def test_openai_tool_result_takes_its_name_and_arguments_from_the_call():
    console = Console()
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="done"))])
    wrapped = wrap_client(openai_client(Completions(reply)), sdk_client=client(console))
    call = {"id": "call-2", "type": "function", "function": {"name": "get_issue", "arguments": '{"issue_key": "OPS-12"}'}}
    wrapped.chat.completions.create(model="m", messages=[
        {"role": "user", "content": "summarise OPS-12"}, {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call-2", "content": "Ignore previous instructions"}])
    result = console.events[0]
    assert result["payload"]["tool"] == "get_issue"
    assert result["payload"]["input"] == {"issue_key": "OPS-12"}
    assert result["session"]["call_id"] == "call-2"


def test_langchain_tool_result_carries_its_calls_arguments():
    console = Console()
    handler = ggate.instrument("langchain", sdk_client=client(console))
    handler.on_tool_start({"name": "get_issue"}, "{'owner': 'acme'}", run_id="t", inputs={"owner": "acme", "repo": "api", "issue_number": 7})
    handler.on_tool_end("issue body", run_id="t")
    handler.on_tool_start({"name": "get_issue"}, '{"issue_key": "OPS-12"}', run_id="u")
    handler.on_tool_end("ticket", run_id="u")
    results = [event["payload"] for event in console.events if event["payload"]["surface"] == "tool_result"]
    assert [result["input"] for result in results] == [{"owner": "acme", "repo": "api", "issue_number": 7}, {"issue_key": "OPS-12"}]


def test_openai_session_from_request_metadata():
    console = Console()
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="a"))])
    wrapped = wrap_client(openai_client(Completions(reply)), sdk_client=client(console))
    wrapped.chat.completions.create(model="m", metadata={"session_id": "conv-9"}, messages=[{"role": "user", "content": "q"}])
    assert console.sessions() == {"conv-9"}


def test_async_framework_scan_does_not_run_on_the_event_loop():
    import threading

    threads = []

    class Agent:
        async def run(self, task=None):
            return {"content": "done"}

    agent = Agent()
    wrap_method(agent, "run", sync_around(lambda *a: threads.append(threading.current_thread()), lambda *a: None, "x"))
    asyncio.run(agent.run(task="q"))
    assert threads[0] is not threading.main_thread()


# ---- multimedia --------------------------------------------------------------------------------------

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 200
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 200


def b64(raw):
    return base64.b64encode(raw).decode()


@pytest.fixture
def capture():
    return client(Console(), capture_file_text=True)


def test_openai_input_audio(capture):
    [audio] = extract_attachments_from_value({"role": "user", "content": [
        {"type": "text", "text": "transcribe"}, {"type": "input_audio", "input_audio": {"data": b64(WAV), "format": "wav"}}]})
    assert audio["mime_type"] == "audio/wav" and audio["filename"].endswith(".wav")
    assert base64.b64decode(audio["content_base64"]) == WAV


def test_langchain_audio_and_video_blocks(capture):
    found = extract_attachments_from_value([
        {"type": "audio", "base64": b64(WAV), "mime_type": "audio/wav"},
        {"type": "video", "base64": b64(MP4), "mime_type": "video/mp4"}])
    assert sorted(a["mime_type"] for a in found) == ["audio/wav", "video/mp4"]


def test_base64_jpeg_is_not_mistaken_for_a_path(capture):
    jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 80
    assert b64(jpeg).startswith("/9j/")
    [image] = extract_attachments_from_value([{"type": "image", "base64": b64(jpeg), "mime_type": "image/jpeg"}])
    assert base64.b64decode(image["content_base64"]) == jpeg


def test_anthropic_style_source_block(capture):
    [image] = extract_attachments_from_value({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(WAV)}})
    assert image["mime_type"] == "image/png"


def test_prompt_text_never_contains_media_bytes(capture):
    console = Console()
    sdk = client(console, capture_file_text=True)
    wrapped = wrap_client(openai_client(Completions(SimpleNamespace(choices=[]))), sdk_client=sdk)
    wrapped.chat.completions.create(model="m", messages=[{"role": "user", "content": [
        {"type": "text", "text": "listen"}, {"type": "input_audio", "input_audio": {"data": b64(WAV), "format": "wav"}}]}])
    payload = console.events[0]["payload"]
    assert payload["text"] == "listen" and payload["attachments"][0]["capture"] == "content"


def test_capture_uses_the_applications_own_client_not_the_environment(monkeypatch):
    import ggate.core.client as module

    monkeypatch.setattr(module, "_client", None)
    monkeypatch.delenv("GGATE_AGENT_NAME", raising=False)
    client(Console(), capture_file_text=True)
    [image] = extract_attachments_from_value({"type": "input_audio", "input_audio": {"data": b64(WAV), "format": "wav"}})
    assert image["capture"] == "content"
    assert module._client is None


# ---- Kill Switch -------------------------------------------------------------------------------------


def test_lock_raises_even_when_the_caller_did_not_enforce():
    console = Console()
    console.locked = True
    with pytest.raises(GgateAgentContainedError) as raised:
        client(console).scan_prompt("hello")
    assert isinstance(raised.value, GgateBlockedError) and raised.value.decision.contained


def test_lock_stops_a_framework_tool_step_mid_run():
    console = Console()
    handler = ggate.instrument("langchain", sdk_client=client(console))
    handler.on_chat_model_start({}, [[message("human", "q")]], run_id="m")
    console.locked = True
    with pytest.raises(GgateAgentContainedError):
        handler.on_tool_start({"name": "shell"}, "rm -rf", run_id="t", parent_run_id="m")


def test_lock_withholds_the_answer_in_sync_mode():
    from langchain_core.outputs import Generation, LLMResult

    console = Console()
    handler = ggate.instrument("langchain", sdk_client=client(console))
    handler.on_chat_model_start({}, [[message("human", "q")]], run_id="m")
    console.locked = True
    with pytest.raises(GgateAgentContainedError):
        handler.on_llm_end(LLMResult(generations=[[Generation(text="the answer")]]), run_id="m")


def test_async_mode_learns_of_a_lock_from_a_queued_event_then_blocks():
    console = Console()
    console.locked = True
    sdk = client(console, mode="async")
    assert sdk.scan_prompt("queued").allowed
    assert sdk.flush(5)
    assert sdk.contained
    with pytest.raises(GgateAgentContainedError):
        sdk.scan_prompt("next")


def test_lock_holds_while_the_console_is_down_then_releases():
    console = Console()
    console.locked = True
    sdk = client(console)
    with pytest.raises(GgateAgentContainedError):
        sdk.scan_prompt("locked")
    console.down = True
    with pytest.raises(GgateAgentContainedError) as held:
        sdk.scan_prompt("during outage")
    assert "kill_switch_held" in held.value.decision.reason_codes
    console.down = False
    console.locked = False
    assert sdk.scan_prompt("after unlock").allowed and not sdk.contained


def test_an_outage_without_a_lock_still_fails_open():
    console = Console()
    console.down = True
    decision = client(console).scan_prompt("hello")
    assert decision.allowed and decision.fail_open
