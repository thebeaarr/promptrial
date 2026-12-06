"use strict";

const modeTitle = { battle: "Battle", benchmark: "Benchmark", tournament: "Tournament" };

function formatScore(value) {
  return Number.isInteger(value) ? String(value) : String(Number(value.toFixed(3)));
}

function scoreRows(scorecard, settings) {
  const { scores, totals } = scorecard;
  return [
    ...settings.axes.map(({ name }) => [name, ...["A", "B"].map((side) =>
      `${formatScore(scores[side][name])} / ${settings.maximum}`)]),
    ["Total", ...["A", "B"].map((side) =>
      `${formatScore(totals[side])} / ${settings.maximum * settings.axes.length}`)],
  ];
}

function winnerLabel(winner, labels = ["A", "B"]) {
  return winner === "tie" ? "Tie" : `Winner · Prompt ${labels["AB".indexOf(winner)]}`;
}

function rankingRows(summary) {
  return summary.ranking.map((row) => [
    row.rank ?? "—", `Prompt ${row.label}`, row.wins, row.losses, row.ties, row.unscored, row.points,
  ]);
}

const rankingHeaders = ["Rank", "Candidate", "Wins", "Losses", "Ties", "Unscored", "Points"];

function markdownReport(state) {
  function block(text) {
    let longest = 2;
    for (const run of text.matchAll(/`+/g)) longest = Math.max(longest, run[0].length);
    const fence = "`".repeat(longest + 1);
    return `${fence}\n${text}\n${fence}`;
  }

  function cell(value) {
    return String(value).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/[|`\\*_\[\]~]/g, (char) => `&#${char.charCodeAt(0)};`).replace(/\s+/g, " ");
  }

  function table(headers, rows) {
    const row = (values) => `| ${values.map(cell).join(" | ")} |`;
    return [row(headers), row(headers.map(() => "---")), ...rows.map(row)].join("\n");
  }

  const { settings, summary, mode } = state;
  const source = state.mock ? "Mock mode (simulated)" : state.provider;
  const lines = [
    `# PrompTrial — ${modeTitle[mode]}`,
    `Run ${state.id} · ${source} · Status: ${state.status}`,
    `Candidate model: ${state.models.agent} (temperature ${state.temperatures.agent})\n\n`
      + `Judge model: ${state.models.judge} (temperature ${state.temperatures.judge})`,
    "## Applied Judge configuration",
    `Scale: ${settings.minimum}–${settings.maximum}\n\n`
      + `Blind shuffle: ${onOff(settings.shuffle)} · Strict JSON validation and retry: ${onOff(settings.validation)}`
      + ` · Bidirectional judging: ${onOff(settings.bidirectional)}`,
    table(["Axis", "Description"], settings.axes.map((axis) => [axis.name, axis.description])),
    "### Editable system prompt", block(settings.system_prompt),
    "### Full instructions sent to the Judge", block(state.judge_instructions),
  ];

  if (summary) {
    lines.push("## Aggregate results", `Scored comparisons: ${summary.scored} / ${state.matches.length}`);
    if (mode === "tournament") {
      lines.push(summary.scored ? (state.status === "partial" ? "Provisional standings" : "Final standings")
        : "No scored matches. No ranking was assigned.", table(rankingHeaders, rankingRows(summary)));
    } else if (summary.scores) {
      lines.push(state.status === "partial" ? `Provisional result · ${winnerLabel(summary.winner)}`
        : winnerLabel(summary.winner), table(["Mean scores", "Prompt A", "Prompt B"], scoreRows(summary, settings)));
    } else {
      lines.push("No tasks were scored. No winner was declared.");
    }
  }
  if (state.error) lines.push("## Evaluation error", block(state.error));

  const matches = mode === "battle" ? [state] : state.matches;
  matches.forEach((match, index) => {
    const [a, b] = match.labels;
    const headers = ["Axis", `Output ${a}`, `Output ${b}`];
    lines.push(`## ${mode === "benchmark" ? "Task" : "Match"} ${index + 1} · ${a} vs ${b}`,
      "### Task", block(match.task));
    match.labels.forEach((label, side) => {
      const suffix = side === 0 ? "a" : "b";
      const agent = match[`agent_${suffix}`];
      lines.push(`### Prompt ${label}`, block(match[`prompt_${suffix}`]),
        `### Raw output ${label} (${agent.status})`, block(agent.output ?? agent.error ?? "No output"));
    });
    const judge = match.judge;
    lines.push(`### Judge (${judge.status})`);
    if (mode === "tournament") {
      lines.push(`In verdict text, Output A corresponds to Prompt ${a} and Output B to Prompt ${b}.`);
    }
    if (judge.output) {
      lines.push(winnerLabel(judge.output.winner, match.labels), table(headers, scoreRows(judge.output, settings)),
        block(judge.output.verdict));
    }
    if (judge.error) lines.push(block(judge.error));
    for (const pass of judge.passes) {
      const order = pass.order.map((side) => match.labels["AB".indexOf(side)]).join(" → ");
      lines.push(`#### Pass ${pass.number} · ${order} · ${pass.status} · Format: ${pass.response_format}`);
      if (pass.scores) {
        lines.push(winnerLabel(pass.winner, match.labels), table(headers, scoreRows(pass, settings)), block(pass.verdict));
        if (pass.reported_winner && pass.reported_winner !== pass.winner) {
          lines.push("The reported winner differed from the score totals. The totals decided.");
        }
      }
      for (const attempt of pass.attempts) {
        lines.push(`Attempt ${attempt.number} · ${attempt.error ? "rejected" : "accepted"}`);
        if (attempt.correction) lines.push(block(attempt.correction));
        if (attempt.error) lines.push(block(attempt.error));
        if (attempt.raw !== null) lines.push(block(attempt.raw));
      }
    }
  });
  return lines.join("\n\n") + "\n";
}

function onOff(enabled) {
  return enabled ? "On" : "Off";
}
