import asyncio
import sys
import time
import unittest
from functools import partial
from types import ModuleType, SimpleNamespace as Obj
from unittest.mock import patch

import ggate
from ggate.adapters._common import textify
from ggate.adapters.autogen import wrap_agent as wrap_autogen_agent
from ggate.adapters.crewai import GgateCrewAIHooks, GgateCrewAIListener
from ggate.adapters.dspy import wrap_module as wrap_dspy_module
from ggate.adapters.haystack import wrap_target as wrap_haystack_target
from ggate.adapters.llamaindex import GgateLlamaIndexCallbackHandler
from ggate.adapters.phidata import wrap_agent as wrap_phidata_agent
from ggate.adapters.semantic_kernel import SemanticKernelMonitor
from ggate.core.client import Client
from ggate.core.config import Config


class FakeTransport:
    def __init__(self):
        self.requests = []

    def request(self, request):
        if request.get("op") != "collector_ready":
            self.requests.append(request)
        return {"kind": "verdict", "verdict": "pass", "message": "allowed"}

    async def request_async(self, request):
        if request.get("op") != "collector_ready":
            self.requests.append(request)
        return {"kind": "verdict", "verdict": "pass", "message": "allowed"}


class Agent:
    def run(self, task=None, **kwargs):
        return {"content": f"done {task}"}


class Module:
    def __call__(self, **kwargs):
        return {"answer": "42"}


class FrameworkAdapterTests(unittest.TestCase):
    def setUp(self):
        self.transport = FakeTransport()
        self.client = Client(Config.from_values(mode="sync"), transport=self.transport)

    def test_instrument_routes_every_python_framework(self):
        cases = [
            ("langchain", {}),
            ("langgraph", {}),
            ("crewai", {"sdk_client": self.client}),
            ("autogen", {"sdk_client": self.client}),
            ("llamaindex", {"sdk_client": self.client}),
            ("haystack", {"sdk_client": self.client}),
            ("semantic-kernel", {"sdk_client": self.client}),
            ("dspy", {"sdk_client": self.client}),
            ("phidata", {"sdk_client": self.client}),
            ("agno", {"sdk_client": self.client}),
        ]
        for framework, kwargs in cases:
            with self.subTest(framework=framework):
                self.assertIsNotNone(ggate.instrument(framework, **kwargs))

    def test_autogen_run_wrapper_scans_prompt_and_response(self):
        agent = wrap_autogen_agent(Agent(), sdk_client=self.client)
        self.assertEqual(agent.run("hello")["content"], "done hello")
        self._wait_for_requests(2)
        self.assertEqual([r["event"]["payload"]["surface"] for r in self.transport.requests], ["prompt", "response"])

    def test_haystack_run_wrapper_scans_prompt_and_response(self):
        pipeline = wrap_haystack_target(Agent(), sdk_client=self.client)
        pipeline.run({"query": "hello"})
        self.assertEqual(self.transport.requests[0]["event"]["collector"]["labels"]["framework"], "haystack")

    def test_phidata_run_wrapper_scans_prompt_and_response(self):
        agent = wrap_phidata_agent(Agent(), sdk_client=self.client)
        agent.run("hello")
        self.assertEqual(self.transport.requests[0]["event"]["collector"]["labels"]["framework"], "phidata")

    def test_dspy_proxy_scans_call(self):
        module = wrap_dspy_module(Module(), sdk_client=self.client)
        module(question="life")
        self.assertEqual(self.transport.requests[0]["event"]["collector"]["labels"]["framework"], "dspy")

    def test_crewai_listener_manual_event(self):
        listener = GgateCrewAIListener(sdk_client=self.client)
        listener.handle_event({"task": "do it"}, phase="start")
        listener.handle_tool_event({"tool_name": "search", "input": "query"}, started=True)
        self.assertEqual(len(self.transport.requests), 2)
        finished = type("ToolUsageFinishedEvent", (), {"tool_name": "get_issue", "tool_args": {"issue_key": "OPS-12"}, "output": "ok"})()
        listener.handle_tool_event(finished, started=False)
        self.assertEqual(self.transport.requests[-1]["event"]["payload"]["input"], {"issue_key": "OPS-12"})

    def test_framework_payload_text_does_not_include_wrapper_keys_or_metadata(self):
        self.assertEqual(textify({"llm": "User: hello world\nAssistant:"}), "User: hello world\nAssistant:")
        self.assertEqual(
            textify(
                {
                    "replies": "Hello! How can I assist you today?",
                    "meta": {
                        "model": "qwen",
                        "finish_reason": "stop",
                        "usage": {"total_tokens": 15},
                    },
                }
            ),
            "Hello! How can I assist you today?",
        )

    def test_llamaindex_callback_scans_start_and_end(self):
        handler = GgateLlamaIndexCallbackHandler(sdk_client=self.client)
        handler.on_event_start("LLM", {"prompt": "hello"}, event_id="1")
        handler.on_event_end("LLM", {"response": "hi"}, event_id="1")
        self._wait_for_requests(2)
        self.assertEqual(len(self.transport.requests), 2)

    def test_semantic_kernel_filters_block_without_next(self):
        async def scenario():
            monitor = SemanticKernelMonitor(sdk_client=self.client)
            called = False

            async def next_fn(context):
                nonlocal called
                called = True

            await monitor.prompt_render_filter(type("Ctx", (), {"prompt": "hello"})(), next_fn)
            self.assertTrue(called)

        asyncio.run(scenario())

    def _wait_for_requests(self, count):
        deadline = time.time() + 1
        while len(self.transport.requests) < count and time.time() < deadline:
            time.sleep(0.01)


if __name__ == "__main__":
    unittest.main()


class LangChainSessionTests(unittest.TestCase):
    """A LangChain app names its conversation; run ids are only the fallback."""

    def _session(self, handler, transport, run_id="run-1", **kwargs):
        handler.on_llm_start({}, ["hello"], run_id=run_id, **kwargs)
        return transport.requests[-1]["event"]["session"]["session_id"]

    def test_session_order(self):
        transport = FakeTransport()
        client = Client(Config.from_values(agent_name="A", team="T", mode="sync"), transport=transport)
        handler = ggate.instrument("langchain", sdk_client=client)

        self.assertEqual(self._session(handler, transport, "run-1", metadata={"session_id": "chat-7"}), "chat-7")
        self.assertEqual(self._session(handler, transport, "run-2", metadata={"thread_id": "thread-3"}), "thread-3")
        with ggate.monitor(session_id="bound-1"):
            self.assertEqual(self._session(handler, transport, "run-3"), "bound-1")
        self.assertEqual(self._session(handler, transport, "run-4"), "run-4")

    def test_end_callbacks_keep_the_session_of_their_start(self):
        # LangChain passes `metadata` to start callbacks only.
        from langchain_core.outputs import Generation, LLMResult

        transport = FakeTransport()
        client = Client(Config.from_values(agent_name="A", team="T", mode="sync"), transport=transport)
        handler = ggate.instrument("langchain", sdk_client=client)
        handler.on_llm_start({}, ["hello"], run_id="run-9", metadata={"session_id": "chat-7"})
        handler.on_llm_end(LLMResult(generations=[[Generation(text="hi there")]]), run_id="run-9")
        client.flush(5)
        sessions = {r["event"]["payload"]["surface"]: r["event"]["session"]["session_id"]
                    for r in transport.requests if r.get("op") == "scan_text"}
        self.assertEqual(sessions, {"prompt": "chat-7", "response": "chat-7"})
        self.assertEqual(dict(handler._runs), {})


class LangChainModelTests(unittest.TestCase):
    """The model a call goes to is on its prompt and its answer."""

    def _models(self, drive, **metadata):
        transport = FakeTransport()
        client = Client(Config.from_values(agent_name="A", team="T", mode="sync"), transport=transport)
        drive(ggate.instrument("langchain", sdk_client=client, **metadata))
        client.flush(5)
        return [(r["event"]["payload"]["surface"], r["event"]["source"].get("model"))
                for r in transport.requests if r.get("op") == "scan_text"]

    def test_a_chat_models_own_name_reaches_the_prompt_and_the_answer_but_not_its_tools(self):
        from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
        from langchain_core.messages import AIMessage
        from langchain_core.tools import tool

        class Named(GenericFakeChatModel):
            def _get_ls_params(self, stop=None, **kwargs):
                return {**super()._get_ls_params(stop=stop, **kwargs), "ls_model_name": "example-model-1"}

        @tool
        def lookup(query: str) -> str:
            """Look something up."""
            return "found"

        def drive(handler):
            Named(messages=iter([AIMessage("hi there")])).invoke("hello", config={"callbacks": [handler]})
            lookup.invoke({"query": "x"}, config={"callbacks": [handler]})

        self.assertEqual(self._models(drive), [
            ("prompt", "example-model-1"), ("response", "example-model-1"), ("mcp_tool", None), ("tool_result", None)])

    def test_the_name_is_read_from_a_models_parameters_or_its_answer(self):
        from langchain_core.outputs import Generation, LLMResult

        answer = lambda **output: LLMResult(generations=[[Generation(text="hi there")]], llm_output=output or None)
        for key in ("model", "model_name", "model_id"):
            def by_parameter(handler):
                handler.on_llm_start({}, ["hello"], run_id="r", invocation_params={key: "example-model-2"})
                handler.on_llm_end(answer(model_name="example-model-2-dated"), run_id="r")
            self.assertEqual(self._models(by_parameter), [("prompt", "example-model-2"), ("response", "example-model-2")], key)

        def by_answer(handler):
            handler.on_llm_start({}, ["hello"], run_id="r")
            handler.on_llm_end(answer(model_name="example-model-3"), run_id="r")
        self.assertEqual(self._models(by_answer), [("prompt", None), ("response", "example-model-3")])
        # What the app set on the handler stands where the call names none.
        self.assertEqual(self._models(by_answer, model="declared")[0], ("prompt", "declared"))


class Raising:
    """A framework object whose every attribute fails, as after a release that changed it."""

    def __getattribute__(self, name):
        raise RuntimeError(f"{name} is gone")


class CalledModelTests(unittest.TestCase):
    """The model a call goes to is on its prompt and its answer, for each framework that names one.

    The objects have the shape of the frameworks' own, which are not installed here.
    """

    def _models(self, framework, drive, **options):
        """The models recorded while `drive` uses what `ggate.instrument`, or an adapter's own class, returns."""
        create = framework if callable(framework) else partial(ggate.instrument, framework)
        transport = FakeTransport()
        client = Client(Config.from_values(agent_name="A", team="T", mode="sync"), transport=transport)
        drive(create(sdk_client=client, **options))
        client.flush(5)
        return [(r["event"]["payload"]["surface"], r["event"]["source"].get("model"))
                for r in transport.requests if r.get("op") == "scan_text"]

    def _run(self, framework, target, result="hi there", *args, method="run", key="agent", **options):
        """The models recorded for one run of `target`, which answers with `result`."""
        setattr(target, method, lambda *args, **kwargs: result)
        return self._models(framework, lambda wrapped: getattr(wrapped, method)(*(args or ("hello",))), **{key: target}, **options)

    def assertCalls(self, recorded, prompt, answer="same"):
        self.assertEqual(recorded, [("prompt", prompt), ("response", prompt if answer == "same" else answer)])

    # AutoGen and AG2

    def test_autogen_agent(self):
        client = lambda name: Obj(_create_args={"model": name})
        for model_client in (client("m-1"), Obj(client=client("m-1")), Obj(_sk_client=Obj(ai_model_id="m-1"))):
            self.assertCalls(self._run("autogen", Obj(_model_client=model_client)), "m-1")
        self.assertCalls(self._run("autogen", Obj(model="m-1")), "m-1")
        self.assertCalls(self._run("autogen", Obj(_model_client=Obj())), None)

    def test_an_autogen_team_names_a_model_when_its_agents_share_one_and_else_the_answers_author(self):
        agent = lambda name, model: Obj(name=name, _model_client=Obj(_create_args={"model": model}))
        answer = Obj(messages=[Obj(source="user", content="hello"), Obj(source="b", content="hi there")])
        user = Obj(name="u")  # calls no model
        self.assertCalls(self._run("autogen", Obj(_participants=[user, agent("a", "m-1"), agent("b", "m-1")]), answer), "m-1")
        mixed = [agent("a", "m-1"), agent("b", "m-2")]
        self.assertCalls(self._run("autogen", Obj(_participants=mixed), answer), None, "m-2")
        self.assertCalls(self._run("autogen", Obj(_participants=[agent("c", "m-3"), Obj(name="t", _participants=mixed)]), answer), None, "m-2")
        # An orchestrator that is not one of the agents, and answers itself.
        lead = Obj(_participants=mixed, _model_client=Obj(_create_args={"model": "m-lead"}), _group_chat_manager_name="b-lead")
        self.assertCalls(self._run("autogen", lead, Obj(messages=[Obj(source="b-lead", content="hi")])), None, "m-lead")
        self.assertCalls(self._run("autogen", lead, Obj(messages=[Obj(source="someone", content="hi")])), None)

    def test_ag2(self):
        config = lambda *models: Obj(config_list=[Obj(model=model) for model in models])
        user, chat = Obj(llm_config=False), dict(method="initiate_chat")
        for llm_config in (config("m-1"), {"config_list": [{"model": "m-1"}]}, {"model": "m-1"}):
            self.assertCalls(self._run("autogen", user, "hi there", Obj(llm_config=llm_config), "hello", **chat), "m-1")
        self.assertCalls(self._run("autogen", user, "hi there", Obj(llm_config=config("m-1", "m-2")), "hello", **chat), None)
        group = Obj(llm_config=config("m-1"), groupchat=Obj(agents=[user, Obj(llm_config=config("m-1"))]))
        self.assertCalls(self._run("autogen", user, "hi there", group, "hello", **chat), "m-1")
        # AG2 1.x: a turn can bring its own config.
        self.assertCalls(self._run("ag2", Obj(config=Obj(model="m-1")), method="ask"), "m-1")
        turn = Obj(config=Obj(model="m-1"), ask=lambda *args, **kwargs: "hi there")
        self.assertCalls(self._models("ag2", lambda agent: agent.ask("hello", config=Obj(model="m-2")), agent=turn), "m-2")
        self.assertCalls(self._run("ag2", Obj(config=None), Obj(content="hi", response=Obj(model="m-3")), method="ask"), None, "m-3")

    # CrewAI

    def test_crewai_hooks_name_the_model_but_not_on_tools(self):
        def calls(llm, **metadata):
            def drive(hooks):
                context = Obj(llm=llm, messages=[{"role": "user", "content": "hello"}], response="hi there")
                hooks.before_llm_call(context)
                hooks.after_llm_call(context)
                tool = Obj(tool_name="lookup", tool_input={"q": "x"}, tool_result="found")
                hooks.before_tool_call(tool)
                hooks.after_tool_call(tool)
            return self._models(GgateCrewAIHooks, drive, **metadata)

        for llm in (Obj(model="m-1"), "m-1"):
            self.assertEqual(calls(llm), [("prompt", "m-1"), ("response", "m-1"), ("mcp_tool", None), ("tool_result", None)])
        self.assertEqual(calls(Raising())[:2], [("prompt", None), ("response", None)])
        self.assertEqual(calls(None, model="declared")[:2], [("prompt", "declared"), ("response", "declared")])

    def test_crewai_listener(self):
        def drive(event):
            def run(listener):
                listener.handle_event(event, phase="start")
                listener.handle_event(event, phase="end")
            return run

        agent = Obj(llm=Obj(model="m-1"))
        for event in (Obj(content="hi", agent=agent), Obj(content="hi", agent=None, task=Obj(agent=agent))):
            self.assertCalls(self._models("crewai", drive(event)), "m-1")
        self.assertCalls(self._models("crewai", drive(Obj(content="hi"))), None)

    # DSPy

    def test_dspy_names_the_lm_of_the_call_the_predictor_or_the_settings(self):
        dspy = ModuleType("dspy")
        dspy.settings = Obj(lm=Obj(model="openai/m-default"))

        def calls(*lms, **call):
            class Program:
                def predictors(self):
                    return [Obj(lm=lm) for lm in lms]

                def __call__(self, **kwargs):
                    return {"answer": "hi there"}

            with patch.dict(sys.modules, {"dspy": dspy}):
                return self._models("dspy", lambda program: program(question="hello", **call), module=Program())

        own = Obj(model="openai/m-own")
        self.assertCalls(calls(None), "openai/m-default")
        self.assertCalls(calls(own), "openai/m-own")
        self.assertCalls(calls(None, lm=own), "openai/m-own")
        self.assertCalls(calls(None, own), None)

    # Haystack

    def test_haystack_agent_and_pipeline(self):
        generator = lambda model: Obj(model=model)
        reply = lambda model: Obj(role="assistant", text="hi there", meta={"model": model})

        def pipeline(**components):
            sockets = {name: {"embedding"} if name == "embedder" else {"replies"} for name in components}
            return Obj(walk=lambda: iter(components.items()), outputs=lambda **_: sockets)

        calls = lambda target, result, key="pipeline": self._run("haystack", target, result, key=key)
        self.assertCalls(calls(Obj(chat_generator=generator("m-1")), {"last_message": reply("m-1-dated")}, "agent"), "m-1")
        one = {"llm": {"replies": [reply("m-1-dated")]}}
        self.assertCalls(calls(pipeline(embedder=generator("m-embed"), llm=generator("m-1")), one), "m-1")
        # Several generators: the answer names its own.
        self.assertCalls(calls(pipeline(first=generator("m-1"), llm=generator("m-2")), {"llm": {"replies": [reply("m-2-dated")]}}), None, "m-2-dated")
        fallback = pipeline(llm=Obj(chat_generators=[generator("m-1"), generator("m-2")]))
        self.assertCalls(calls(fallback, {"llm": {"replies": [reply("m-2-dated")], "meta": {}}}), None, "m-2-dated")

    # LlamaIndex

    def test_llamaindex_keeps_the_model_of_the_start_event_for_the_end(self):
        def calls(start, **metadata):
            def drive(handler):
                handler.on_event_start("llm", {"messages": [{"role": "user", "content": "hello"}], **start}, event_id="e")
                handler.on_event_end("llm", {"response": "hi there"}, event_id="e")
                self.assertFalse(handler._models)
            return self._models("llamaindex", drive, **metadata)

        self.assertCalls(calls({"serialized": {"model_name": "m-1"}}), "m-1")
        self.assertCalls(calls({"serialized": {"model_name": "m-1"}, "additional_kwargs": {"model": "m-2"}}), "m-2")
        self.assertCalls(calls({"serialized": {"model_name": "unknown"}}), None)
        self.assertCalls(calls({"serialized": {"model_name": "unknown"}}, model="declared"), "declared")
        self.assertCalls(calls({"serialized": "not a dict"}), None)

    # Phidata and Agno

    def test_phidata_and_agno(self):
        for framework in ("phidata", "agno"):
            self.assertCalls(self._run(framework, Obj(model=Obj(id="m-1"))), "m-1")
        self.assertCalls(self._run("agno", Obj(model="openai:m-1")), "m-1")
        self.assertCalls(self._run("agno", Obj(model=None), Obj(content="hi there", model="m-default")), None, "m-default")

    # Semantic Kernel

    def test_semantic_kernel_asks_its_own_selector_but_never_an_apps(self):
        class AIServiceSelector:
            pass

        class AppSelector(AIServiceSelector):
            pass

        module = ModuleType("semantic_kernel.services.ai_service_selector")
        module.AIServiceSelector = AIServiceSelector
        modules = {"semantic_kernel": ModuleType("semantic_kernel"), "semantic_kernel.services": ModuleType("semantic_kernel.services"), module.__name__: module}
        KernelFunctionFromPrompt = type("KernelFunctionFromPrompt", (), {"name": "ask"})
        plugin = type("KernelFunctionFromMethod", (), {"name": "lookup"})()

        def calls(selector=AIServiceSelector, setting=None, **metadata):
            picks = []

            def select(function, arguments):
                picks.append(function)
                return Obj(ai_model_id="m-1"), Obj(ai_model_id=setting)

            kernel = Obj(ai_service_selector=selector(), select_ai_service=select)
            context = lambda function, value: Obj(
                kernel=kernel, function=function, arguments={}, rendered_prompt="hello", result=Obj(value=value))

            async def done(_context):
                pass

            def drive(monitor):
                async def run():
                    ask = context(KernelFunctionFromPrompt(), [Obj(content="hi there", ai_model_id="m-answer")])
                    await monitor.prompt_render_filter(ask, done)
                    await monitor.function_invocation_filter(ask, done)
                    await monitor.function_invocation_filter(context(plugin, "found"), done)
                asyncio.run(run())

            with patch.dict(sys.modules, modules):
                recorded = self._models("semantic-kernel", drive, **metadata)
            return recorded, picks

        tools = [("mcp_tool", None), ("tool_result", None)]
        self.assertEqual(calls()[0], [("prompt", "m-1"), ("response", "m-1")] + tools)
        self.assertEqual(calls(setting="m-2")[0], [("prompt", "m-2"), ("response", "m-2")] + tools)
        self.assertEqual(calls(AppSelector), ([("prompt", None), ("response", "m-answer")] + tools, []))
        self.assertEqual(calls(AppSelector, model="declared")[0][0], ("prompt", "declared"))

    # Every wrapper

    def test_a_declared_model_stands_where_the_framework_names_none(self):
        for framework, key in (("autogen", "agent"), ("ag2", "agent"), ("haystack", "agent"), ("phidata", "agent"), ("agno", "agent")):
            with self.subTest(framework):
                self.assertCalls(self._run(framework, Obj(), key=key, model="declared"), "declared")
        self.assertCalls(self._models("dspy", lambda module: module(question="hello"), module=Module(), model="declared"), "declared")

    def test_a_model_that_cannot_be_read_never_fails_the_call(self):
        broken = {
            "autogen": Obj(_model_client=Raising()), "ag2": Obj(config=Raising()), "haystack": Obj(chat_generator=Raising()),
            "phidata": Obj(model=Raising()), "agno": Obj(model=Obj(id=["not", "a", "name"])),
        }
        for framework, target in broken.items():
            with self.subTest(framework):
                self.assertCalls(self._run(framework, target), None)
        self.assertCalls(self._models("llamaindex", lambda handler: (
            handler.on_event_start("llm", {"prompt": "hello", "additional_kwargs": Raising()}, event_id="e"),
            handler.on_event_end("llm", {"response": "hi there"}, event_id="e"))), None)
