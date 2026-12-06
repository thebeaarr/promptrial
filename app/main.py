"""Serve the arena and expose snapshots of the orchestrator's run state."""

from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, RootModel, field_validator, model_validator

from .judge import JudgeSettings, Text
from .llm import provider
from .orchestrator import get_run, new_benchmark, new_run, new_tournament

STATIC = Path(__file__).resolve().parents[1] / "static"
app = FastAPI(title="PrompTrial")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class EvaluationInput(BaseModel):
    settings: JudgeSettings = Field(default_factory=JudgeSettings)


class BattleInput(EvaluationInput):
    mode: Literal["battle"]
    task: Text
    prompt_a: Text
    prompt_b: Text


class BenchmarkInput(EvaluationInput):
    mode: Literal["benchmark"]
    tasks: list[Text] = Field(min_length=2, max_length=10)
    prompt_a: Text
    prompt_b: Text


class TournamentInput(EvaluationInput):
    mode: Literal["tournament"]
    task: Text
    prompts: list[Text] = Field(min_length=3, max_length=8)

    @field_validator("prompts")
    @classmethod
    def distinct_prompts(cls, prompts: list[str]) -> list[str]:
        if len({prompt.strip() for prompt in prompts}) != len(prompts):
            raise ValueError("Enter a distinct prompt for each tournament candidate.")
        return prompts


Evaluation = Annotated[
    BattleInput | BenchmarkInput | TournamentInput,
    Field(discriminator="mode"),
]


class RunInput(RootModel[Evaluation]):
    @model_validator(mode="before")
    @classmethod
    def default_mode(cls, value):
        if isinstance(value, dict) and "mode" not in value:
            return {"mode": "battle", **value}
        return value


@app.exception_handler(RequestValidationError)
async def invalid_request(request, error):
    # Do not echo malformed input, which can contain invalid Unicode.
    details = [{"loc": item["loc"], "msg": item["msg"]} for item in error.errors()]
    return JSONResponse({"detail": details}, status_code=422)


@app.get("/", include_in_schema=False)
def arena():
    return FileResponse(STATIC / "index.html")


@app.get("/api/config")
def config():
    source = provider()
    return {"provider": source, "mock": source == "Mock", "settings": JudgeSettings().model_dump()}


@app.post("/api/runs", status_code=202)
def start_evaluation(payload: RunInput):
    run = payload.root
    if isinstance(run, BattleInput):
        run_id = new_run(run.task, run.prompt_a, run.prompt_b, run.settings)
    elif isinstance(run, BenchmarkInput):
        run_id = new_benchmark(run.tasks, run.prompt_a, run.prompt_b, run.settings)
    else:
        run_id = new_tournament(run.task, run.prompts, run.settings)
    return {"id": run_id}


@app.get("/api/runs/{run_id}")
def battle_state(run_id: str):
    state = get_run(run_id)
    if state is None:
        raise HTTPException(404, "Run not found. The server may have restarted.")
    return JSONResponse(state, headers={"Cache-Control": "no-store"})
