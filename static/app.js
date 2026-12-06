// app.js - the browser side.
// 1) on submit: POST the form to /api/run, get a run id
// 2) every 500 ms: GET /api/run/<id> and redraw the page from that state
// We always use .textContent (never innerHTML) for model text, so an LLM
// answer containing <script> cannot inject code into our page.

const $ = (id) => document.getElementById(id);
let timer = null ;

$("form").addEventListener("submit" , async (event) => {
    event.preventDefault(); // don't reload the page
    $("form-error").textContent = "";
    const body = {
        task: $("task").value,
        prompt_a: $("prompt_a").value,
        prompt_b: $("prompt_b").value,
    };
    // check empty fields int the browser too (the server checks again)
    const names = {task : "Task" , prompt_a: "Prompt A", prompt_b : "Prompt B"};
    for (const [k, v] of Object.entries(body)) {
        if (!v.trim()) {
            $("form-error").textContent = `${names[k]} cannot be empty`;
            return ;
        }
    }
    $("run").disabled = true ;
    try {
        const res = await fetch("/api/run" , {
            method:"POST",
            headers: {"Content-Type":"application/json"},
            body: JSON.stringify(body),
        });
        const data = await res.json();
        if(!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        poll(data.id);
    }catch(err) {
        $("form-error").textContent = "Could not start the run : " + err.message;
        $("run").disabled = false;
    }

});


function poll(id) {
    clearInterval(timer);
    timer = setInterval(async () => {
        try {
            const res = await fetch(`/api/run/${id}`);
            const state = await res.json();
            render(state);
            if(state.status === "done") {clearInterval(timer); $("run").disabled= false;}

        }catch(err) {
            clearInterval(timer);
            $("run").disabled= false;
            $("form-error").textContent = "Lost Contact with the server: " + err.message;
        }
    },500);
}


function setStatus(el , status) {
    el.textContent = status;
    el.className = "status " + status;
}

function showAgent(stage , outEl , statusEl) {
    setStatus(statusEl , stage.status);
    if(stage.status === "done"){ outEl.textContent = stage.output; outEl.className = ""}
    else if(stage.status ===  "error") {
        outEl.textContent = stage.error;
        outEl.className = "error";
    }else {
        outEl.textContent = "...waiting";
        outEl.className = "";
    }
}


function render(s) {
    $("pipeline").hidden = false;

    // Badges: the reliability technique must be VISIBLE during the run.
    $("badges").innerHTML = "";
    for (const t of s.reliability) addBadge(t + ": ON");
    if (s.mock) addBadge("MOCK MODE (no API key)", "mock");
    else addBadge(`agents: ${s.models.agent}  · judge: ${s.models.judge}`);

    $("p-task").textContent = s.task;
    $("p-prompt-a").textContent = s.prompt_a;
    $("p-prompt-b").textContent = s.prompt_b;
    showAgent(s.agent_a , $("out-a") , $("st-a"));
    showAgent(s.agent_b , $("out-b") , $("st-b"));

    const j = s.judge;
    setStatus($("st-j"), j.status);
    $("judge-log").innerHTML = "";
    for (const line of j.log) {
        const li = document.createElement("li");
        li.textContent = line ;
        $("judge-log").append(li);
    }

    const card = $("scorecard");
    card.innerHTML = "";
    if (j.status === "error" || j.status === "skipped") {
        card.append(el("p",j.error,"error"));
        card.append(el("p", "The raw outputs above are still valid."));
    }
    if(j.status === "done") {
        drawScorecard(card, j.output);
    }
}



function drawScorecard(card, r) {
    const table = document.createElement("table");
    table.innerHTML = "<tr><th>Axis (0-10)</th><th>Agent A</th><th>Agent B</th></tr>";
    for (const axis of ["accuracy" , "quality" , "efficiency"]) {
        const tr = document.createElement("tr");
        tr.append(
            el("td",axis),
            el("td", r.scores.A[axis]),
            el("td", r.scores.B[axis]),
        );
        table.append(tr);
    }
    const tr = document.createElement("tr");
    tr.append(
        el("th", "TOTAL /30"),
        el("th" , r.totals.A),
        el("th", r.totals.B)
    );
    table.append(tr);
    card.append(table);
    
    const w  = r.winner === "tie" ? "It's a tie!" : `Winner: Agent ${r.winner}`;
    card.append(
        el("div" , "🏆 " + w, "winner")
    );
    card.append(el("h3", "Verdict"));
    card.append(el("pre" , r.verdict));
    if (r.swapped) card.append(el("p",
    "Note: outputs were swapped for the judge, so in the verdict text the judge's " +
    "'Output A' means real B and vice versa. Scores above are already mapped back."));
    const details = document.createElement("details");
    details.append(el("summary", "Judge reasoning and raw JSON"));
    details.append(el("pre", r.reasoning), el("pre", r.raw));
    card.append(details);
}


function el(tag, text , cls) {
    const e  = document.createElement(tag) ;
    e.textContent = text ;
    if(cls) e.className = cls ;
    return e ;
}


function addBadge(text, cls = "") {
    $("badges").append(el("span", text, "badge " + cls));
}