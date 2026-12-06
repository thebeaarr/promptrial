"""
main.py - the web server (FastAPI).

Routes:
  GET  /               -> the web page (static/index.html)
  POST /api/run        -> start a run, returns {"id": ...}
  GET  /api/run/{id}   -> current state of that run (the page polls this)

Start with:  uvicorn app.main:app --reload    then open http://localhost:8000
"""
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()  # reads .env Before the other modules read os.getenv(...)

from fastapi import FastAPI , HTTPException # noqa : E402
from fastapi.responses import FileResponse # noqa : E402
from fastapi.staticfiles import StaticFiles # noqa : E402
from fastapi.middleware.cors import CORSMiddleware # noqa : E402
from pydantic import BaseModel # noqa : E402
from . import orchestrator # noqa : E402


STATIC = Path(__file__).resolve().parent.parent / "static" # where web page files live
MAX_LEN = 8000 # characters per field, keeps us under free-tier LLM (tokens) limits

app = FastAPI(title="Prompt Trial" )

app.mount("/static" , StaticFiles(directory=STATIC), name="static")


class RunRequest(BaseModel):
    task : str 
    prompt_a : str 
    prompt_b : str

@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.post("/api/run")
def start_run(req: RunRequest):
    # reject empty / whitespace-only / too long inputs with a clear message.
    for name , value  in (("Task" , req.task) , ("Prompt A" , req.prompt_a) , ("Prompt B" , req.prompt_b)):
        if not value.strip():
            raise HTTPException(status_code=400, detail=f"{name} is empty or whitespace only")
        if len(value) > MAX_LEN:
            raise HTTPException(status_code=400, detail=f"{name} is too long (max {MAX_LEN} chars)")
    return {"id": orchestrator.new_run(req.task , req.prompt_a , req.prompt_b)}


@app.get("/api/run/{run_id}")
def get_run(run_id: str):
    if run_id not in orchestrator.RUNS:
        raise HTTPException(status_code=404 , detail="unkown run id.")
    return orchestrator.RUNS[run_id]
