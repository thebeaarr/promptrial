"use strict";

const byId = (id) => document.getElementById(id);
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const labels = { pending: "Waiting", running: "Running", done: "Complete", error: "Error", partial: "Partial" };
const toggles = ["shuffle", "validation", "bidirectional"];
let defaults;
let currentId;
let finishedRun;
let matchViews = [];
let cachedSettings = "";
let cachedAggregate = "";
let cachedCandidates = "";

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (className) node.className = className;
  return node;
}

async function request(url, options) {
  let response;
  try {
    response = await fetch(url, { ...options, signal: AbortSignal.timeout(10000) });
  } catch {
    throw new Error("Could not reach the arena server. Check the connection.");
  }
  const data = await response.json().catch(() => null);
  if (response.ok && data) return data;
  const details = data?.detail;
  if (Array.isArray(details)) {
    const { msg, loc } = details[0];
    const field = loc.slice(loc[1] in modeTitle ? 2 : 1).join(" · ");
    throw new Error([field, msg.replace(/^Value error, /, "")].filter(Boolean).join(" — "));
  }
  throw new Error(typeof details === "string" ? details : `Server response: HTTP ${response.status}.`);
}

function showMode(state) {
  const badge = byId("mode");
  badge.textContent = state.mock ? "Mock mode · simulated results" : `Real inference · ${state.provider}`;
  badge.dataset.mock = String(state.mock);
}

function mode() {
  return document.querySelector('[name="evaluation"]:checked').value;
}

function showInputs() {
  const current = mode();
  const help = {
    battle: "Compare two prompts on the same task.",
    benchmark: "Compare two prompts across 2–10 tasks.",
    tournament: "Compare 3–8 prompts on one task. Each pair plays once.",
  };
  for (const [id, visible] of [
    ["single-task", current !== "benchmark"], ["benchmark-tasks", current === "benchmark"],
    ["pair-prompts", current !== "tournament"], ["tournament-prompts", current === "tournament"],
  ]) {
    const section = byId(id);
    section.hidden = !visible;
    section.querySelectorAll("textarea, button").forEach((input) => { input.disabled = !visible; });
  }
  syncRows("tasks", "Task", 2, 10);
  syncRows("prompts", "Prompt", 3, 8);
  byId("mode-help").textContent = help[current];
  byId("run").textContent = `Run ${current} →`;
}

function syncRows(id, noun, minimum, maximum) {
  const list = byId(id);
  const visible = !list.parentElement.hidden;
  byId(noun === "Task" ? "add-task" : "add-prompt").disabled = !visible || list.children.length >= maximum;
  Array.from(list.children).forEach((row, index) => {
    const name = noun === "Task" ? index + 1 : String.fromCharCode(65 + index);
    row.querySelector(".input-name").textContent = `${noun} ${name}`;
    const remove = row.querySelector("button");
    remove.disabled = !visible || list.children.length <= minimum;
    remove.setAttribute("aria-label", `Remove ${noun.toLowerCase()} ${name}`);
  });
}

function addTextRow(id, noun, minimum, maximum, focus = false) {
  const row = element("div", undefined, "input-row");
  const name = element("span", "", "input-name");
  const label = element("label");
  const input = element("textarea");
  input.rows = noun === "Task" ? 2 : 4;
  input.required = true;
  label.append(name, input);
  const remove = element("button", "Remove", "secondary");
  remove.type = "button";
  remove.addEventListener("click", () => {
    row.remove();
    syncRows(id, noun, minimum, maximum);
  });
  row.append(label, remove);
  byId(id).append(row);
  syncRows(id, noun, minimum, maximum);
  if (focus) input.focus();
}

function syncAxes() {
  const count = byId("axes").children.length;
  byId("add-axis").disabled = count >= 8;
  for (const button of byId("axes").querySelectorAll("button")) button.disabled = count <= 1;
}

function addAxis(axis, focus = false) {
  const row = element("div", undefined, "axis-row");
  for (const [field, title, max] of [["name", "Axis name", 50], ["description", "What it measures", 500]]) {
    const label = element("label", title);
    const input = element("input");
    input.type = "text";
    input.name = field;
    input.required = true;
    input.maxLength = max;
    input.value = axis[field];
    label.append(input);
    row.append(label);
  }
  const remove = element("button", "Remove axis", "secondary");
  remove.type = "button";
  remove.addEventListener("click", () => { row.remove(); syncAxes(); });
  row.append(remove);
  byId("axes").append(row);
  syncAxes();
  if (focus) row.querySelector("input").focus();
}

function resetJudge() {
  for (const key of toggles) byId(key).checked = defaults[key];
  for (const key of ["minimum", "maximum", "system_prompt"]) byId(key).value = defaults[key];
  byId("axes").replaceChildren();
  for (const axis of defaults.axes) addAxis(axis);
}

function formPayload() {
  const current = mode();
  const axes = Array.from(byId("axes").children, (row) => ({
    name: row.querySelector('[name="name"]').value.trim(),
    description: row.querySelector('[name="description"]').value.trim(),
  }));
  const settings = {
    axes, minimum: byId("minimum").valueAsNumber, maximum: byId("maximum").valueAsNumber,
    system_prompt: byId("system_prompt").value,
    ...Object.fromEntries(toggles.map((key) => [key, byId(key).checked])),
  };
  const list = (id) => Array.from(byId(id).querySelectorAll("textarea"), (input) => input.value);
  const tasks = current === "benchmark" ? { tasks: list("tasks") } : { task: byId("task").value };
  const prompts = current === "tournament" ? { prompts: list("prompts") }
    : { prompt_a: byId("prompt_a").value, prompt_b: byId("prompt_b").value };
  return { mode: current, settings, ...tasks, ...prompts };
}

function badge(status) {
  const node = element("span", labels[status], "status");
  node.dataset.state = status;
  return node;
}

function table(headers, rows) {
  const wrapper = element("div", undefined, "table-wrap");
  const grid = element("table");
  const header = grid.createTHead().insertRow();
  for (const name of headers) {
    const cell = element("th", name);
    cell.scope = "col";
    header.append(cell);
  }
  const body = grid.createTBody();
  for (const [name, ...values] of rows) {
    const row = body.insertRow();
    const label = element("th", name);
    label.scope = "row";
    row.append(label);
    for (const value of values) row.insertCell().textContent = value;
  }
  wrapper.append(grid);
  return wrapper;
}

function scorecard(result, settings, candidates, heading = "Axis") {
  return table([heading, ...candidates.map((label) => `Output ${label}`)], scoreRows(result, settings));
}

function showSettings(state) {
  const settings = state.settings;
  const signature = JSON.stringify(settings);
  if (signature === cachedSettings) return;
  cachedSettings = signature;
  byId("applied-settings").replaceChildren(
    element("p", `Candidate model · ${state.models.agent} · Temperature ${state.temperatures.agent}`),
    element("p", `Judge model · ${state.models.judge} · Temperature ${state.temperatures.judge}`),
    element("p", `Score range ${settings.minimum}–${settings.maximum} · Equal weight per axis`),
    element("p", `Shuffle ${onOff(settings.shuffle)} · Validation and retry ${onOff(settings.validation)} · Bidirectional ${onOff(settings.bidirectional)}`),
    table(["Axis", "What it measures"], settings.axes.map((axis) => [axis.name, axis.description])),
    element("h3", "Editable system prompt"), element("pre", settings.system_prompt),
    element("h3", "Full instructions sent to the Judge"), element("pre", state.judge_instructions),
  );
}

function showAggregate(state) {
  const signature = JSON.stringify([state.summary, state.status]);
  if (signature === cachedAggregate) return;
  cachedAggregate = signature;
  const target = byId("aggregate");
  target.replaceChildren();
  if (!state.summary) return;
  const summary = state.summary;
  const count = `${summary.scored} of ${state.matches.length} comparisons scored`;
  if (state.mode === "tournament") {
    const title = state.status === "partial" ? "Provisional standings" : "Tournament standings";
    target.append(element("h3", title), element("p", count),
      table(rankingHeaders, rankingRows(summary)));
    if (!summary.scored) target.append(element("p", "No ranking was assigned."));
  } else {
    target.append(element("h3", "Benchmark averages"), element("p", count));
    if (summary.scores) {
      const prefix = state.status === "partial" ? "Provisional · " : "";
      target.append(scorecard(summary, state.settings, ["A", "B"], "Mean score"),
        element("p", prefix + winnerLabel(summary.winner), "winner"));
    } else {
      target.append(element("p", "No tasks were scored. No winner was declared."));
    }
  }
}

function showCandidates(state) {
  if (!state.candidates) return;
  const signature = JSON.stringify(state.candidates);
  if (signature === cachedCandidates) return;
  cachedCandidates = signature;
  byId("candidate-list").replaceChildren(element("h3", "Tournament candidates"),
    table(["Candidate", "Inference"], state.candidates.map((c) => [`Prompt ${c.label}`, labels[c.status]])));
}

function showAgent(stage, prompt, name, side) {
  const card = element("div", undefined, `side ${side}`);
  const heading = element("h4", `Prompt ${name} `);
  heading.append(badge(stage.status));
  card.append(heading, element("pre", prompt), element("h4", `Raw output ${name}`),
    element("pre", stage.output ?? stage.error ?? "Waiting for output…", stage.error ? "error" : undefined));
  return card;
}

function showPass(pass, settings, candidates, individualScores) {
  const section = element("section", undefined, "pass");
  const order = pass.order.map((side) => candidates["AB".indexOf(side)]).join(" → ");
  const heading = element("h4", `Pass ${pass.number} · Order ${order} `);
  heading.append(badge(pass.status));
  section.append(heading);
  if (pass.scores) {
    if (individualScores) {
      section.append(scorecard(pass, settings, candidates), element("p", winnerLabel(pass.winner, candidates), "winner"),
        element("p", pass.verdict));
    }
    if (pass.reported_winner && pass.reported_winner !== pass.winner) {
      section.append(element("p", "The reported winner differed from the score totals. The totals decided."));
    }
  }
  for (const attempt of pass.attempts) {
    const label = attempt.error ? `Attempt ${attempt.number} rejected · ${attempt.error}`
      : `Attempt ${attempt.number} accepted`;
    section.append(element("p", label, attempt.error ? "error" : undefined));
  }
  return section;
}

function showMatch(match, index, state) {
  const title = state.mode === "battle" ? "Battle scorecard" : state.mode === "benchmark"
    ? `Task ${index + 1} · ${match.task.replace(/\s+/g, " ").slice(0, 65)}`
    : `Match ${index + 1} · ${match.labels.join(" vs ")}`;
  if (!matchViews[index]) {
    const details = element("details", undefined, "match");
    const summary = element("summary");
    const body = element("div", undefined, "match-body");
    details.open = state.mode === "battle" || index === 0;
    details.append(summary, body);
    byId("matches").append(details);
    matchViews[index] = { summary, body, signature: "" };
  }
  const view = matchViews[index];
  const signature = JSON.stringify(match);
  if (signature === view.signature) return;
  view.signature = signature;
  const judge = match.judge;
  view.summary.replaceChildren(element("span", title), badge(judge.status));
  const agents = element("div", undefined, "cols");
  agents.append(showAgent(match.agent_a, match.prompt_a, match.labels[0], "a"),
    showAgent(match.agent_b, match.prompt_b, match.labels[1], "b"));
  const panel = element("div", undefined, "judge");
  panel.append(element("h3", "Judge"));
  if (state.mode === "tournament") panel.append(element("p",
    `In verdict text, Output A corresponds to Prompt ${match.labels[0]} and Output B to Prompt ${match.labels[1]}.`, "hint"));
  if (judge.output) {
    panel.append(element("h4", state.settings.bidirectional ? "Mean of both passes" : "Scorecard"),
      scorecard(judge.output, state.settings, match.labels),
      element("p", winnerLabel(judge.output.winner, match.labels), "winner"), element("p", judge.output.verdict));
  }
  if (judge.error) panel.append(element("p", judge.error, "error"));
  const planned = state.settings.bidirectional ? 2 : 1;
  panel.append(element("p", `Judging passes completed · ${judge.passes.filter((p) => p.status === "done").length} / ${planned}`));
  for (const pass of judge.passes) panel.append(showPass(pass, state.settings, match.labels, state.settings.bidirectional));
  view.body.replaceChildren(element("h3", "Task"), element("pre", match.task), agents, panel);
}

function render(state) {
  const running = state.status === "running";
  finishedRun = running ? null : state;
  byId("exports").hidden = running;
  showMode(state);
  byId("pipeline").hidden = false;
  byId("result-title").textContent = `${modeTitle[state.mode]} results`;
  byId("run-error").textContent = state.error ?? "";
  if (!byId("badges").childElementCount) {
    byId("badges").replaceChildren(...state.reliability.map((text) => element("span", text, "badge")));
  }
  const matches = state.mode === "battle" ? [state] : state.matches;
  const terminal = (stage) => stage.status === "done" || stage.status === "error";
  const progress = state.mode === "battle"
    ? `${[state.agent_a, state.agent_b, state.judge].filter(terminal).length} of 3 stages finished`
    : `${matches.filter((match) => terminal(match.judge)).length} of ${matches.length} comparisons finished`;
  const statusText = {
    running: progress, done: `Complete · ${progress}`,
    partial: `Complete with errors · ${progress}`, error: `Ended with errors · ${progress}`,
  };
  if (byId("progress").textContent !== statusText[state.status]) byId("progress").textContent = statusText[state.status];
  showSettings(state);
  showAggregate(state);
  showCandidates(state);
  if (state.mode === "tournament" && !byId("matches").childElementCount) {
    byId("matches").append(element("h3", "Round-robin pairings"));
  }
  matches.forEach((match, index) => showMatch(match, index, state));
}

function download(extension, content, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = element("a");
  link.href = url;
  link.download = `promptrial-${finishedRun.mode}-${finishedRun.id}.${extension}`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function watch() {
  let failures = 0;
  byId("resume").hidden = true;
  while (true) {
    let state;
    try {
      state = await request(`/api/runs/${currentId}`);
    } catch (error) {
      if (++failures >= 3) throw error;
      byId("progress").textContent = "Connection interrupted. Retrying…";
      await delay(900);
      continue;
    }
    failures = 0;
    render(state);
    if (state.status !== "running") return;
    await delay(500);
  }
}

function interrupted(error) {
  byId("pipeline").hidden = false;
  byId("run-error").textContent = error.message;
  byId("progress").textContent = "Live updates interrupted. Resume to check the run again.";
  byId("resume").hidden = false;
}

byId("resume").addEventListener("click", async () => {
  byId("setup").disabled = true;
  byId("run-error").textContent = "";
  try { await watch(); } catch (error) { interrupted(error); }
  finally { byId("setup").disabled = false; }
});

byId("form").addEventListener("invalid", (event) => {
  const section = event.target.closest("details");
  if (section) section.open = true;
}, true);

byId("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const payload = formPayload();
  const errorBox = byId("form-error");
  errorBox.textContent = "";
  if (!toggles.some((key) => payload.settings[key])) {
    errorBox.textContent = "Enable at least one Judge reliability technique.";
    return;
  }
  byId("setup").disabled = true;
  byId("run").textContent = "Evaluation running…";
  try {
    const { id } = await request("/api/runs", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
    currentId = id;
    matchViews = [];
    cachedSettings = cachedAggregate = cachedCandidates = "";
    finishedRun = null;
    for (const key of ["badges", "applied-settings", "candidate-list", "aggregate", "matches"]) byId(key).replaceChildren();
    byId("exports").hidden = true;
    byId("pipeline").hidden = false;
    byId("result-title").textContent = `${modeTitle[payload.mode]} results`;
    byId("run-error").textContent = "";
    byId("progress").textContent = "Loading live results…";
    try { await watch(); } catch (error) { interrupted(error); }
  } catch (error) {
    errorBox.textContent = error.message;
  } finally {
    byId("setup").disabled = false;
    byId("run").textContent = `Run ${mode()} →`;
  }
});

byId("export-json").addEventListener("click", () => {
  if (finishedRun) download("json", JSON.stringify(finishedRun, null, 2), "application/json");
});
byId("export-md").addEventListener("click", () => {
  if (finishedRun) download("md", markdownReport(finishedRun), "text/markdown;charset=utf-8");
});

for (const [id, noun, minimum, maximum] of [["tasks", "Task", 2, 10], ["prompts", "Prompt", 3, 8]]) {
  for (let i = 0; i < minimum; i++) addTextRow(id, noun, minimum, maximum);
  byId(noun === "Task" ? "add-task" : "add-prompt").addEventListener("click",
    () => addTextRow(id, noun, minimum, maximum, true));
}
document.querySelector(".mode-picker").addEventListener("change", showInputs);
byId("add-axis").addEventListener("click", () => addAxis({ name: "", description: "" }, true));
byId("reset-judge").addEventListener("click", resetJudge);
showInputs();
request("/api/config").then((state) => {
  defaults = state.settings;
  resetJudge();
  showMode(state);
  byId("setup").disabled = false;
}).catch((error) => {
  byId("mode").textContent = "Inference mode unavailable";
  byId("form-error").textContent = `${error.message} Reload the page to retry setup.`;
});
