"""
orchestrator.py - the boss of one run.

Flow:   task + Prompt A + Prompt B
           |-> Agent A (own LLM call) --\
           |-> Agent B (own LLM call) ---+-> Judge (own LLM call) -> winner
The agents never call each other or the judge. Only the orchestrator does.

The orchestrator OWNS the run state (a plain dict). The web page polls it
every half second and redraws, so the user sees each stage as it finishes.
"""


import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .agents import AGENT_MODEL ,run_agent
from .judge import JUDGE_MODEL, run_judge
from .llm import call_llm, LLMError, RateLimitError , is_mock

RUNS: dict[str, dict] = {} # run_id -> state ? 
RUNS_DIR=  Path(__file__).resolve().parent.parent / "runs"  # where to save finished runs


def new_run(task: str, prompt_a : str, prompt_b : str ) -> str :
    run_id = uuid.uuid4().hex[:8] # short random id
    RUNS[run_id] = {
        "id": run_id ,
        "status": "running",
        "mock": is_mock(),
        "models": {"agent": AGENT_MODEL , "judge": JUDGE_MODEL},
        "reliability": ["Blind Shuffle" , "JSON Validation(+1 retry)"],
        "task": task,
        "prompt_a": prompt_a,
        "prompt_b": prompt_b,
        # each stage: status = pending | running | done | error
        "agent_a" : {"status": "pending", "output": None, "error": None},
        "agent_b" : {"status": "pending", "output": None, "error": None},
        "judge"   : {"status": "pending", "output": None, "error": None, "log": []},
    }
    threading.Thread(target=_run ,args=(run_id,) , daemon=True).start()
    return run_id 



def _describe(e: Exception) -> str:
    if isinstance(e, RateLimitError):
        return f"Rate Limit Error: {e}"
    return f"{type(e).__name__}: {e}"


def _agent_step(state : dict, key : str ,prompt: str):
    stage  = state[key]
    stage["status"] = "running" 
    try :
        stage["output"] = run_agent(prompt , state["task"])
        stage["status"] = "done"
    except Exception as e:
        stage["error"] = _describe(e)
        stage["status"] = "error"

def _run(run_id: str):
    state = RUNS[run_id]


    # 1) - Two agents run in parallel, two separate calls
    with ThreadPoolExecutor(max_workers=2) as pool:
        pool.submit(_agent_step, state , "agent_a" , state["prompt_a"])
        pool.submit(_agent_step , state , "agent_b" , state["prompt_b"])
        #(leaving the `with` block waits for both to finish)

    # 2) - judge, only if both outputs exist.
    judge = state["judge"]

    missing = [k[-1].upper() for k in ("agent_a" , "agent_b") if state[k]["status"] !="done"]
    if missing:
        judge["status"] = "error"
        judge["error"] = (f"Judge skipped: output {' and '.join(missing)} is missing, "
                        f"so there is nothing fair to compare.")
    else :
        judge["status"] = "running"
        try :
            judge["output"] = run_judge(state["task"], state["agent_a"]["output"], state["agent_b"]["output"], judge["log"].append)
            judge["status"] = "done"
        except Exception as e:
            judge["error"] = _describe(e)
            judge["status"] = "error"


    state["status"] = "done"
    _save(state)



def _save(state: dict):
    """write every finished run  to runs/<time>_<id>.json(copy good ones to samples/)."""
    try:
        RUNS_DIR.mkdir(exist_ok=True)
        name = time.strftime("%Y%m%d-%H%M%S") + f"_{state['id']}.json"
        (RUNS_DIR / name).write_text(json.dumps(state , indent=2 , ensure_ascii=False))
    except OSError:
        pass
