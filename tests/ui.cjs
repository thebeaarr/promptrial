/* Start a mock server and run with jsdom available through NODE_PATH. */
const assert = require("node:assert/strict");
const { JSDOM } = require("jsdom");

const origin = process.env.PROMPTRIAL_TEST_URL ?? "http://127.0.0.1:8000";
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function waitFor(predicate) {
  for (let i = 0; i < 200; i++) {
    if (predicate()) return;
    await sleep(50);
  }
  throw new Error("Timed out waiting for the arena");
}

async function main() {
  const source = await (await fetch(origin)).text();
  const dom = new JSDOM(source, { url: origin, runScripts: "outside-only" });
  const win = dom.window;
  const $ = (id) => win.document.getElementById(id);
  const downloads = [];
  const posted = [];
  let dropNextPoll = false;
  let blob;
  win.fetch = (path, options) => {
    if (options?.method === "POST") posted.push(JSON.parse(options.body));
    if (dropNextPoll && path.startsWith("/api/runs/") && !options?.method) {
      dropNextPoll = false;
      return Promise.reject(new Error("Simulated connection drop"));
    }
    return fetch(new URL(path, origin), options);
  };
  win.AbortSignal = AbortSignal;
  win.Blob = Blob;
  win.URL.createObjectURL = (value) => { blob = value; return "blob:test"; };
  win.URL.revokeObjectURL = () => {};
  win.HTMLAnchorElement.prototype.click = function () {
    downloads.push([this.download, blob]);
  };

  try {
    const scripts = [];
    for (const name of ["report.js", "app.js"]) {
      const script = await fetch(`${origin}/static/${name}`);
      assert.equal(script.status, 200);
      scripts.push(await script.text());
    }
    win.eval(scripts.join("\n"));
    await waitFor(() => !$("setup").disabled);
    assert.match($("mode").textContent, /Mock mode/);

    function choose(mode) {
      const radio = win.document.querySelector(`input[value="${mode}"]`);
      radio.click();
    }
    async function submit() {
      $("form").requestSubmit();
      assert.equal($("setup").disabled, true);
      await waitFor(() => !$("setup").disabled);
      assert.equal($("form-error").textContent, "");
      assert.equal($("exports").hidden, false);
    }
    async function exportRun(mode) {
      $("export-json").click();
      $("export-md").click();
      const [json, markdown] = downloads.slice(-2);
      assert.match(json[0], /\.json$/);
      assert.match(markdown[0], /\.md$/);
      const data = JSON.parse(await json[1].text());
      assert.equal(data.mode, mode);
      assert.equal(data.temperatures.judge, 0);
      assert.equal(data.mock, true);
      return { data, markdown: await markdown[1].text() };
    }

    $("form").requestSubmit();
    assert.equal(posted.length, 0);
    const untrusted = "<script>alert(1)</script> 🌙 " + String.fromCharCode(96).repeat(5);
    $("task").value = untrusted;
    $("prompt_a").value = "Answer in an equation.";
    $("prompt_b").value = "Answer in a sentence.";
    $("bidirectional").checked = true;
    $("form").requestSubmit();
    await waitFor(() => $("progress").textContent.includes("stages finished"));
    assert.equal($("exports").hidden, true);
    await waitFor(() => !$("setup").disabled);
    assert.match($("matches").textContent, /Pass 1.*Pass 2/s);
    assert.match($("matches").textContent, /Mean of both passes/);
    assert.equal($("matches").querySelector("script"), null);
    assert.ok($("matches").textContent.includes(untrusted));
    const battle = await exportRun("battle");
    assert.equal(battle.data.task, untrusted);
    assert.equal(battle.data.judge.passes.length, 2);
    assert.ok(battle.markdown.includes(String.fromCharCode(96).repeat(6) + "\n" + untrusted));
    assert.match(battle.markdown, /Full instructions sent to the Judge/);

    choose("benchmark");
    assert.equal($("task").disabled, true);
    $("add-task").click();
    assert.equal($("tasks").children.length, 3);
    $("tasks").lastElementChild.querySelector("button").click();
    assert.equal($("tasks").children.length, 2);
    [...$("tasks").querySelectorAll("textarea")].forEach((input, index) => {
      input.value = index === 0 ? "Une question 🌙" : "[badjudge]";
    });
    $("bidirectional").checked = false;
    $("add-axis").click();
    const axis = $("axes").lastElementChild;
    axis.querySelector('[name="name"]').value = 'Précision | "citations"';
    axis.querySelector('[name="description"]').value = "Vérifie les références.";
    $("minimum").value = "2";
    $("maximum").value = "20";
    $("system_prompt").value = "Evaluate the references and task completion.";
    dropNextPoll = true;
    await submit();
    assert.equal(dropNextPoll, false);
    assert.match($("aggregate").textContent, /Provisional/);
    assert.match($("matches").textContent, /invalid scorecard/);
    assert.match($("applied-settings").textContent, /Précision/);
    const benchmark = await exportRun("benchmark");
    assert.equal(benchmark.data.matches.length, 2);
    assert.equal(benchmark.data.settings.maximum, 20);
    assert.equal(benchmark.data.summary.scored, 1);
    assert.equal(benchmark.data.summary.scores.A['Précision | "citations"'], 11);
    assert.match(benchmark.markdown, /Précision &#124; "citations"/);

    choose("tournament");
    $("reset-judge").click();
    assert.equal($("axes").children.length, 3);
    $("add-prompt").click();
    assert.equal($("prompts").children.length, 4);
    $("prompts").lastElementChild.querySelector("button").click();
    [...$("prompts").querySelectorAll("textarea")].forEach((input, index) => {
      input.value = ["One", "Two", "[ratelimit]"][index];
    });
    $("task").value = "Test all pairs.";
    await submit();
    assert.equal($("matches").querySelectorAll(".match").length, 3);
    assert.match($("matches").textContent, /Round-robin pairings/);
    assert.match($("matches").textContent, /429/);
    assert.match($("aggregate").textContent, /Provisional standings/);
    const tournament = await exportRun("tournament");
    assert.equal(tournament.data.candidates.length, 3);
    assert.equal(tournament.data.summary.scored, 1);
    assert.match(tournament.markdown, /Match 3/);
    assert.match(tournament.markdown, /Output A corresponds to Prompt B and Output B to Prompt C/);
    assert.match(tournament.markdown, /Provisional standings/);
  } finally {
    dom.window.close();
  }
  console.log("DOM integration passed: three modes, controls, live polling, safe text, failure states and six exports.");
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
