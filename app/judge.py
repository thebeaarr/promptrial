"""
judge.py - the Judge agent + its two reliability techniques.

The Judge is a third, separate LLM call with OUR OWN system prompt.
It only sees: the task, "Output A", "Output B". Never Prompt A / Prompt B.

Reliability technique 1: BLIND SHUFFLE (fixes positional bias)
    LLM judges tend to prefer the answer they read first. So we flip a coin:
    half the time the real B output is shown to the judge as "Output A".
    After judging, we map the scores back to the real labels.
    If the judge just always picks "the first one", that bias now lands
    randomly on A or B instead of always helping A.

Reliability technique 2: JSON VALIDATION (fixes malformed / invented scores)
    We demand strict JSON, check every field and every score range (0-10).
    If the answer is broken we retry once; if it is still broken we REFUSE
    to declare a winner instead of guessing.
"""


import json 
import os
import random
from .llm import call_llm , LLMError, RateLimitError


JUDGE_MODEL = os.getenv("JUDGE_MODEL" , "openai/gpt-oss-20b")

AXES = ["accuracy" , "quality" , "efficiency"] # the three axes we ask the judge to score

MAX_ATTEMPTS = 2 # if the judge gives malformed JSON, we retry once before giving up


JUDGE_SYSTEM_PROMPT = """You are an impartial judge comparing two answers to the same task.
You do not know who wrote them. Ignore the order in which they appear.
Do not reward length: a shorter answer that fully solves the task is better.

Score EACH output on three axes, integers from 0 to 10:
- accuracy:   is it correct and does it actually do what the task asks?
- quality:    is it clear, well organised, well written?
- efficiency: is it concise, no padding, no useless repetition?

Then write a short verdict (2-3 sentences) and pick a winner:
"A", "B", or "tie". The winner should be the output with the higher total;
use "tie" only if they are truly equivalent.

Answer with ONLY this JSON, nothing before or after:
{"reasoning": "<think step by step here first>",
 "scores": {"A": {"accuracy": 0, "quality": 0, "efficiency": 0},
            "B": {"accuracy": 0, "quality": 0, "efficiency": 0}},
 "verdict": "<short explanation>",
 "winner": "A"}"""


def validate(raw :str) -> dict:
    """Parse and check the judge's JSON answer. Raise ValueError if anything is wrong."""
    start , end =  raw.find("{") , raw.rfind("}")  # model may add ``` json fences
    if start == -1 or end == -1:
        raise ValueError("No JSON object found")

    data = json.loads(raw[start:end+1]) # parse JSON
    data["scores"] = {side.strip().upper(): {k.strip().lower(): v for k, v in axes.items()}
                    for side, axes in data["scores"].items()}
    for side in ("A" , "B"):
        for axis in AXES:
            v = data["scores"][side][axis]
            if type(v) is not int or not 0 <= v <= 10:
                raise ValueError(f"score {side}.{axis}={v!r} is not an int in 0-10")

    if data.get("winner") not in ("A" , "B" , "tie"):
        raise ValueError(f"winner={data.get('winner')!r} is not A/B/tie")
    if not isinstance(data.get("verdict") , str) or not data["verdict"].strip():
        raise ValueError("verdict is missing")
    return data


def run_judge(task: str , output_a : str ,output_b: str , log) -> dict:
    """Returns a scorecard using the REAL labels A/B. 'log(msg)` shows a line in the UI."""
    swapped = random.random() < 0.5 
    first , second = (output_b , output_a) if swapped else (output_a , output_b)
    log(f"Blind shuffle: coin flip -> {'SWAPPED' if swapped else 'not swapped'} "
        f"(judge's 'Output A' is really {'B' if swapped else 'A'})")
    user_message = (f"TASK:\n{task}\n\n=== OUTPUT A ===\n{first}\n\n"
                    f"=== OUTPUT B ===\n{second}\n\n")

    last_error = None 
    for attempt in range( 1, MAX_ATTEMPTS + 1):
        raw = call_llm(JUDGE_SYSTEM_PROMPT , user_message , model=JUDGE_MODEL , temperature=0)
        try : 
            data = validate(raw)
            log(f"JSON validation: attempt {attempt} OK")
            break
        except (ValueError  , KeyError , TypeError) as e :
            last_error = f"{type(e).__name__}: {e}"
            log(f"JSON validation: attempt {attempt} REJECTED {last_error}")
    else:
        #for/else: runs only if we never hit break 
        log(f"RAW judge output: {raw[:500]}")
        raise ValueError(f"judge gave invalid output {MAX_ATTEMPTS} times; "
                        f"refusing to declare a winner. Last error: {last_error}")
    #Map the judge's labels back to the real ones
    def unswap(label):
        if not swapped or label == "tie":
            return label
        return "B" if label == "A" else "A"

    scores = data["scores"]
    real_scores = {"A": scores["B"], "B": scores["A"]} if swapped else scores
    totals =  {k: sum(v.values()) for k , v in real_scores.items()}
    winner = unswap(data["winner"])


    expected = "A" if totals["A"] > totals["B"] else "B" if totals["B"] > totals["A"] else "tie"
    if winner != expected :
        log(f"Warning: judge picked {winner} but totals say {expected}"
            f" {totals['A']} vs {totals['B']}. keeping the totals' result.")
        winner = expected

    return {
        "scores": real_scores,
        "totals": totals,
        "verdict": data["verdict"],
        "reasoning": data.get("reasoning" , ""),
        "winner":winner,
        "swapped": swapped,
        "raw": raw
    }

