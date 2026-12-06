"""Run with python -m unittest discover -s tests -v."""

import asyncio
import json
import os
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from app import judge, llm, orchestrator
from app.main import app


MOCK_ENV = {"GROQ_API_KEY": "", "OLLAMA_BASE_URL": ""}


def response(a, b, verdict="Output A is more concise.", winner="A"):
    return json.dumps({"scores": {"A": a, "B": b}, "verdict": verdict, "winner": winner})


def finished(run_id):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        state = orchestrator.get_run(run_id)
        if state["status"] != "running":
            return state
        time.sleep(.02)
    raise AssertionError(f"Run {run_id} did not finish")


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.settings = judge.JudgeSettings(
            axes=[judge.Axis(name="Clarté", description="Lisibilité.")],
            minimum=2, maximum=20, bidirectional=True,
        )
        environment = patch.dict(os.environ, MOCK_ENV)
        environment.start()
        self.addCleanup(environment.stop)

    def test_bidirectional_remaps_scores_and_verdicts(self):
        replies = [response({"Clarté": 18}, {"Clarté": 6}), response({"Clarté": 14}, {"Clarté": 10})]
        passes = {}
        def publish(record):
            passes[record["number"]] = record
        with patch.object(judge.random, "random", return_value=.1), patch.object(
            judge, "call_llm", side_effect=replies
        ) as transport:
            result = judge.run_judge("🌙", "original A", "original B", self.settings, publish)
        messages = [json.loads(call.args[1]) for call in transport.call_args_list]
        self.assertEqual(messages[0], {"task": "🌙", "Output A": "original B", "Output B": "original A"})
        self.assertEqual(messages[1], {"task": "🌙", "Output A": "original A", "Output B": "original B"})
        self.assertEqual(passes[1]["order"], ["B", "A"])
        self.assertEqual(passes[1]["winner"], "B")
        self.assertEqual(passes[1]["verdict"], "Output B is more concise.")
        self.assertEqual(result["scores"], {"A": {"Clarté": 10}, "B": {"Clarté": 14}})
        self.assertEqual(result["winner"], "B")
        self.assertIn("disagreed", result["verdict"])

    def test_second_pass_failure_prevents_aggregate(self):
        valid = response({"Clarté": 18}, {"Clarté": 6})
        passes = {}
        with patch.object(judge, "call_llm", side_effect=[valid, "invalid", "still invalid"]):
            with self.assertRaises(ValueError):
                judge.run_judge("task", "A", "B", self.settings, lambda p: passes.update({p["number"]: p}))
        self.assertEqual(passes[1]["status"], "done")
        self.assertEqual(passes[2]["status"], "error")
        self.assertEqual(len(passes[2]["attempts"]), 2)
        self.assertTrue(passes[2]["attempts"][1]["correction"])

    def test_validation_toggle_keeps_minimum_safety(self):
        self.settings.validation = False
        for raw in ("[]", "broken", response({"Clarté": True}, {"Clarté": 15}),
                    response({"Clarté": 21}, {"Clarté": 15}), response({"Other": 10}, {"Clarté": 15})):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                judge.validate(raw, self.settings)
        relaxed = '{"scores":{"A":{"Clarté":4},"B":{"Clarté":4}},"verdict":"Equivalent."}'
        self.assertEqual(judge.validate(relaxed, self.settings)["verdict"], "Equivalent.")
        with patch.object(judge, "call_llm", return_value="invalid") as transport, self.assertRaises(ValueError):
            judge.run_judge("task", "A", "B", self.settings, lambda _: None)
        self.assertEqual(transport.call_count, 1)
        self.settings.validation = True
        with self.assertRaises(ValueError):
            judge.validate(relaxed, self.settings)

    def test_empty_provider_completion_can_retry_but_rate_limit_does_not(self):
        valid = response({"Clarté": 18}, {"Clarté": 6})
        self.settings.bidirectional = False
        with patch.object(judge, "call_llm", side_effect=[llm.InvalidResponseError("empty"), valid]) as model:
            judge.run_judge("task", "A", "B", self.settings, lambda _: None)
            self.assertEqual(model.call_count, 2)
        with patch.object(judge, "call_llm", side_effect=llm.RateLimitError("429")) as model:
            with self.assertRaises(llm.RateLimitError):
                judge.run_judge("task", "A", "B", self.settings, lambda _: None)
            self.assertEqual(model.call_count, 1)

    def test_only_shuffle_can_stay_active(self):
        settings = judge.JudgeSettings(validation=False, bidirectional=False)
        self.assertEqual(settings.techniques(), ["Blind shuffle"])
        with self.assertRaises(ValueError):
            judge.JudgeSettings(shuffle=False, validation=False, bidirectional=False)


class ProviderTests(unittest.TestCase):
    @patch.dict(os.environ, {**MOCK_ENV, "GROQ_API_KEY": "test-only"})
    @patch.object(llm.httpx, "post")
    def test_candidate_request_and_transport_errors(self, post):
        post.return_value = httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}]})
        self.assertEqual(llm.call_llm("candidate instructions only", "shared task", "some-model"), "answer")
        request = post.call_args.kwargs
        self.assertEqual(request["headers"], {"Authorization": "Bearer test-only"})
        self.assertEqual(request["json"]["messages"], [
            {"role": "system", "content": "candidate instructions only"},
            {"role": "user", "content": "shared task"},
        ])
        for status in (402, 429):
            post.return_value = httpx.Response(status)
            with self.assertRaises(llm.RateLimitError):
                llm.call_llm("prompt", "task", "model")
        post.return_value = httpx.Response(200, json={"choices": [{"message": {"content": " "}}]})
        with self.assertRaisesRegex(llm.LLMError, "empty answer"):
            llm.call_llm("prompt", "task", "model")
        post.side_effect = httpx.ConnectError("test connection error")
        with self.assertRaisesRegex(llm.LLMError, "Could not reach Groq"):
            llm.call_llm("prompt", "task", "model")
        post.side_effect = httpx.ReadTimeout("test read timeout")
        with self.assertRaisesRegex(llm.LLMError, "timed out"):
            llm.call_llm("prompt", "task", "model")

    @patch.dict(os.environ, {"GROQ_API_KEY": "test-only", "OLLAMA_BASE_URL": "http://127.0.0.1:11434"})
    @patch.object(llm.httpx, "post")
    def test_ollama_request_uses_structured_schema_without_groq_credentials(self, post):
        post.return_value = httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})
        schema = {"type": "object"}
        self.assertEqual(llm.provider(), "Ollama")
        llm.call_llm("judge", "data", "local", response_schema=schema)
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:11434/v1/chat/completions")
        self.assertEqual(post.call_args.kwargs["headers"], {})
        self.assertEqual(post.call_args.kwargs["json"]["response_format"]["json_schema"]["schema"], schema)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        for context in (patch.dict(os.environ, MOCK_ENV), patch.object(llm, "time", SimpleNamespace(sleep=lambda _: None)),
                        patch.object(orchestrator, "RUNS_DIR", Path(temp.name)),
                        patch.object(orchestrator, "RUNS", {})):
            context.start()
            self.addCleanup(context.stop)

    def test_battle_sends_two_isolated_candidate_requests_before_the_judge(self):
        task = "Evaluate 2 + 2 🌙"
        prompts = {"Candidate instructions alpha": "4", "Candidate instructions beta": "2 + 2 = 4"}
        calls = []

        def complete(url, *, json, **kwargs):
            del url, kwargs
            calls.append(json)
            system = json["messages"][0]["content"]
            output = prompts[system] if system in prompts else response(
                {"Accuracy": 10, "Quality": 8, "Efficiency": 10},
                {"Accuracy": 10, "Quality": 10, "Efficiency": 8},
                winner="tie",
            )
            return httpx.Response(200, json={"choices": [{"message": {"content": output}}]})

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-only"}), patch.object(
            llm.httpx, "post", side_effect=complete
        ):
            state = finished(orchestrator.new_run(task, *prompts, judge.JudgeSettings(shuffle=False)))

        self.assertEqual(state["status"], "done")
        self.assertEqual(len(calls), 3)
        self.assertEqual({call["messages"][0]["content"] for call in calls[:2]}, set(prompts))
        for call in calls[:2]:
            self.assertEqual(call["model"], state["models"]["agent"])
            self.assertEqual(call["temperature"], state["temperatures"]["agent"])
            self.assertEqual(call["messages"][1:], [{"role": "user", "content": task}])
        judge_call = calls[2]
        self.assertEqual(judge_call["model"], state["models"]["judge"])
        self.assertEqual(judge_call["messages"][0]["content"], state["judge_instructions"])
        self.assertNotIn('"winner": "tie"', state["judge_instructions"])
        self.assertEqual(json.loads(judge_call["messages"][1]["content"]),
                         {"task": task, "Output A": "4", "Output B": "2 + 2 = 4"})
        self.assertTrue(all(prompt not in str(judge_call) for prompt in prompts))

    def test_concurrent_mock_battles_stay_isolated(self):
        ids = [orchestrator.new_run(task, "different A", "different B") for task in ("café 🌙", "第二問")]
        for run_id, task in zip(ids, ("café 🌙", "第二問")):
            state = finished(run_id)
            self.assertEqual(state["status"], "done")
            self.assertEqual(state["task"], task)
            self.assertTrue(state["mock"])
            self.assertIn(task, state["agent_a"]["output"])
            self.assertNotEqual(state["agent_a"]["output"], state["agent_b"]["output"])
            self.assertEqual(state["judge"]["output"]["winner"], "tie")
            self.assertTrue((orchestrator.RUNS_DIR / f"{run_id}.json").exists())

    def test_judge_failure_preserves_outputs_and_retries(self):
        state = finished(orchestrator.new_run("[badjudge]", "original A", "original B"))
        self.assertEqual(state["status"], "error")
        self.assertIsNone(state["judge"]["output"])
        self.assertEqual(len(state["judge"]["passes"][0]["attempts"]), 2)
        self.assertTrue(state["agent_a"]["output"] and state["agent_b"]["output"])

    def test_rate_limit_preserves_other_side(self):
        state = finished(orchestrator.new_run("task", "[ratelimit]", "original B"))
        self.assertEqual(state["status"], "error")
        self.assertIn("429", state["agent_a"]["error"])
        self.assertTrue(state["agent_b"]["output"])
        self.assertEqual(state["judge"]["passes"], [])

    def test_benchmark_averages_scored_tasks_and_retains_failures(self):
        def determine(system, message, **kwargs):
            task = json.loads(message)["task"]
            return {"one": response({"Clarity": 10}, {"Clarity": 2}),
                    "two": response({"Clarity": 6}, {"Clarity": 8}), "bad": "invalid"}[task]

        settings = judge.JudgeSettings(shuffle=False, axes=[judge.Axis(name="Clarity", description="Clear.")])
        with patch.object(judge, "call_llm", side_effect=determine):
            state = finished(orchestrator.new_benchmark(["one", "two", "bad"], "a", "b", settings))
        self.assertEqual(state["status"], "partial")
        self.assertEqual(state["summary"], {"scored": 2, "scores": {"A": {"Clarity": 8}, "B": {"Clarity": 5}},
                                           "totals": {"A": 8, "B": 5}, "winner": "A"})
        self.assertEqual(state["matches"][2]["judge"]["status"], "error")
        self.assertEqual(state["matches"][0]["judge"]["status"], "done")

    def test_tournament_reuses_candidates_and_ranks_ties(self):
        settings = judge.JudgeSettings(shuffle=False)
        calls = []
        def candidate(prompt, task):
            calls.append((task, prompt))
            return f"Answer from {prompt}"

        with patch.object(orchestrator, "run_agent", side_effect=candidate):
            state = finished(orchestrator.new_tournament("same task", ["one", "two", "three"], settings))
        self.assertEqual(Counter(calls), Counter(("same task", prompt) for prompt in ("one", "two", "three")))
        self.assertEqual([match["labels"] for match in state["matches"]], [("A", "B"), ("A", "C"), ("B", "C")])
        self.assertEqual([(row["rank"], row["ties"], row["points"]) for row in state["summary"]["ranking"]],
                         [(1, 2, 2)] * 3)

    def test_tournament_failure_excludes_only_affected_matches(self):
        state = finished(orchestrator.new_tournament("task", ["one", "two", "[fail]"], judge.JudgeSettings()))
        self.assertEqual(state["status"], "partial")
        self.assertEqual(state["summary"]["scored"], 1)
        ranks = state["summary"]["ranking"]
        self.assertEqual([(row["label"], row["unscored"], row["rank"]) for row in ranks],
                         [("A", 1, 1), ("B", 1, 1), ("C", 2, 3)])

    def test_ranking_uses_wins_to_break_point_ties(self):
        matches = [
            {"labels": (a, b), "judge": {"output": {"winner": winner}}}
            for a, b, winner in [("A", "B", "A"), ("A", "C", "B"), ("B", "C", "tie"),
                                 ("A", "D", "B"), ("B", "D", "tie")]
        ]
        result = orchestrator._tournament_summary([{"label": c} for c in "ABCD"], matches)
        self.assertEqual([(row["label"], row["rank"]) for row in result["ranking"]],
                         [("C", 1), ("D", 1), ("A", 3), ("B", 4)])


class APITests(unittest.IsolatedAsyncioTestCase):
    async def test_routes_validate_and_serve(self):
        with patch.dict(os.environ, MOCK_ENV), patch.object(orchestrator, "RUNS", {}), tempfile.TemporaryDirectory() as directory, patch.object(orchestrator, "RUNS_DIR", Path(directory)):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                for path in ("/", "/static/app.js", "/static/report.js", "/static/style.css"):
                    self.assertEqual((await client.get(path)).status_code, 200)
                config = (await client.get("/api/config")).json()
                self.assertTrue(config["mock"])
                self.assertEqual(len(config["settings"]["axes"]), 3)
                self.assertEqual((await client.get("/api/runs/missing")).status_code, 404)
                for bad in (
                    {"task": "　", "prompt_a": "a", "prompt_b": "b"},
                    {"task": 7, "prompt_a": "a", "prompt_b": "b"},
                    {"task": chr(0xD800), "prompt_a": "a", "prompt_b": "b"},
                    {"mode": "benchmark", "tasks": ["one"], "prompt_a": "a", "prompt_b": "b"},
                    {"mode": "tournament", "task": "task", "prompts": ["same", "same", "other"]},
                    {"task": "task", "prompt_a": "a", "prompt_b": "b",
                     "settings": {"shuffle": False, "validation": False}},
                ):
                    reply = await client.post("/api/runs", content=json.dumps(bad),
                                              headers={"Content-Type": "application/json"})
                    self.assertEqual(reply.status_code, 422, reply.text)
                reply = await client.post("/api/runs", json={"task": "🌙", "prompt_a": "a", "prompt_b": "b"})
                self.assertEqual(reply.status_code, 202, reply.text)
                for _ in range(100):
                    state = (await client.get(f"/api/runs/{reply.json()['id']}")).json()
                    if state["status"] != "running":
                        break
                    await asyncio.sleep(.03)
                self.assertEqual(state["status"], "done")
                self.assertEqual(state["task"], "🌙")
