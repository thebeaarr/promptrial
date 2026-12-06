"""Own run state and reuse the same two-candidate judging flow in all modes."""

import json
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import combinations
from pathlib import Path

from .agents import AGENT_MODEL, run_agent
from .judge import JUDGE_MODEL, JudgeSettings, run_judge, totals_for, winner_for
from .llm import AGENT_TEMPERATURE, JUDGE_TEMPERATURE, LLMError, provider

RUNS: dict[str, dict] = {}
RUNS_DIR = Path(__file__).resolve().parents[1] / "runs"
LOCK = threading.Lock()
LOGGER = logging.getLogger(__name__)


def _stage() -> dict:
    return {"status": "pending", "output": None, "error": None}


def _match(task, prompt_a, prompt_b, agent_a, agent_b, labels=("A", "B")) -> dict:
    return {
        "task": task, "prompt_a": prompt_a, "prompt_b": prompt_b,
        "agent_a": agent_a, "agent_b": agent_b, "labels": labels,
        "judge": {**_stage(), "passes": []},
    }


def new_run(task: str, prompt_a: str, prompt_b: str, settings: JudgeSettings | None = None) -> str:
    match = _match(task, prompt_a, prompt_b, _stage(), _stage())
    return _start("battle", match, settings)


def new_benchmark(tasks: list[str], prompt_a: str, prompt_b: str, settings: JudgeSettings) -> str:
    matches = [_match(task, prompt_a, prompt_b, _stage(), _stage()) for task in tasks]
    return _start("benchmark", {"matches": matches}, settings)


def new_tournament(task: str, prompts: list[str], settings: JudgeSettings) -> str:
    candidates = [{"label": chr(65 + i), "prompt": prompt, **_stage()}
                  for i, prompt in enumerate(prompts)]
    matches = [
        _match(task, a["prompt"], b["prompt"], a, b, (a["label"], b["label"]))
        for a, b in combinations(candidates, 2)
    ]
    return _start("tournament", {"task": task, "candidates": candidates, "matches": matches}, settings)


def _start(mode: str, details: dict, settings: JudgeSettings | None) -> str:
    settings = settings or JudgeSettings()
    run_id = uuid.uuid4().hex
    source = provider()
    state = {
        "id": run_id, "mode": mode, "status": "running",
        "provider": source, "mock": source == "Mock",
        "models": {"agent": AGENT_MODEL, "judge": JUDGE_MODEL},
        "temperatures": {"agent": AGENT_TEMPERATURE, "judge": JUDGE_TEMPERATURE},
        "reliability": settings.techniques(), "settings": settings.model_dump(),
        "judge_instructions": settings.instructions(), "summary": None, "error": None,
        **details,
    }
    with LOCK:
        RUNS[run_id] = state
    threading.Thread(target=_run, args=(state, settings), daemon=True).start()
    return run_id


def get_run(run_id: str) -> dict | None:
    with LOCK:
        return deepcopy(RUNS.get(run_id))


def _update(stage: dict, **fields):
    with LOCK:
        stage.update(fields)


def _agent_step(stage: dict, task: str, prompt: str):
    _update(stage, status="running")
    try:
        output = run_agent(prompt, task)
        if not output.strip():
            raise LLMError("Candidate returned an empty answer.")
    except LLMError as exc:
        _update(stage, status="error", error=str(exc))
    except Exception:
        LOGGER.exception("Unexpected candidate failure")
        _update(stage, status="error", error="Unexpected candidate failure.")
    else:
        _update(stage, status="done", output=output)


def _candidates(task: str, entries):
    with ThreadPoolExecutor(max_workers=2) as pool:
        for stage, prompt in entries:
            pool.submit(_agent_step, stage, task, prompt)


def _battle(match: dict, settings: JudgeSettings, reuse_candidates: bool = False):
    if not reuse_candidates:
        _candidates(match["task"], [(match[f"agent_{side}"], match[f"prompt_{side}"]) for side in ("a", "b")])
    judge = match["judge"]

    def publish(record):
        with LOCK:
            index = record["number"] - 1
            judge["passes"][index:index + 1] = [deepcopy(record)]

    missing = [label for side, label in zip(("a", "b"), match["labels"])
               if match[f"agent_{side}"]["status"] != "done"]
    if missing:
        reason = f"output {missing[0]} is missing" if len(missing) == 1 else "both outputs are missing"
        _update(judge, status="error", error=f"Judge skipped because {reason}.")
        return

    _update(judge, status="running")
    try:
        result = run_judge(match["task"], match["agent_a"]["output"], match["agent_b"]["output"], settings, publish)
    except LLMError as exc:
        _update(judge, status="error", error=str(exc))
    except (ValueError, RecursionError):
        _update(judge, status="error", error="The Judge returned an invalid scorecard. No winner was declared.")
    except Exception:
        LOGGER.exception("Unexpected Judge failure")
        _update(judge, status="error", error="Unexpected Judge failure.")
    else:
        _update(judge, status="done", output=result)


def _benchmark_summary(matches: list[dict]) -> dict:
    results = [match["judge"]["output"] for match in matches if match["judge"]["output"] is not None]
    count = len(results)
    if not count:
        return {"scored": 0, "scores": None, "totals": None, "winner": None}
    sums = {
        side: {axis: sum(result["scores"][side][axis] for result in results)
               for axis in results[0]["scores"][side]}
        for side in ("A", "B")
    }
    return {
        "scored": count,
        "scores": {side: {axis: value / count for axis, value in axes.items()} for side, axes in sums.items()},
        "totals": {side: total / count for side, total in totals_for(sums).items()},
        "winner": winner_for(totals_for(sums)),
    }


def _tournament_summary(candidates: list[dict], matches: list[dict]) -> dict:
    standings = {c["label"]: {"label": c["label"], "wins": 0, "losses": 0, "ties": 0, "unscored": 0}
                 for c in candidates}
    scored = 0
    for match in matches:
        a, b = (standings[label] for label in match["labels"])
        result = match["judge"]["output"]
        if result is None:
            a["unscored"] += 1
            b["unscored"] += 1
            continue
        scored += 1
        if result["winner"] == "tie":
            a["ties"] += 1
            b["ties"] += 1
        else:
            won, lost = (a, b) if result["winner"] == "A" else (b, a)
            won["wins"] += 1
            lost["losses"] += 1
    for row in standings.values():
        row["points"] = 2 * row["wins"] + row["ties"]
    ranking = sorted(standings.values(), key=lambda row: (-row["points"], -row["wins"], row["label"]))
    previous = None
    for position, row in enumerate(ranking, 1):
        key = (row["points"], row["wins"])
        if key != previous:
            rank = position
        row["rank"] = rank if scored else None
        previous = key
    return {"scored": scored, "ranking": ranking}


def _run(state: dict, settings: JudgeSettings):
    mode = state["mode"]
    try:
        if mode == "battle":
            _battle(state, settings)
            status = state["judge"]["status"]
        else:
            if mode == "tournament":
                _candidates(state["task"], [(c, c["prompt"]) for c in state["candidates"]])
            matches = state["matches"]
            for match in matches:
                _battle(match, settings, reuse_candidates=mode == "tournament")
            summary = (_benchmark_summary(matches) if mode == "benchmark"
                       else _tournament_summary(state["candidates"], matches))
            _update(state, summary=summary)
            status = "done" if summary["scored"] == len(matches) else "partial" if summary["scored"] else "error"
    except Exception:
        LOGGER.exception("Unexpected evaluation failure")
        _update(state, error="Unexpected evaluation failure.")
        status = "error"
    _save({**state, "status": status})
    _update(state, status=status)


def _save(state: dict):
    try:
        RUNS_DIR.mkdir(exist_ok=True)
        target = RUNS_DIR / f"{state['id']}.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(target)
    except OSError:
        LOGGER.warning("Could not save run %s", state["id"], exc_info=True)
