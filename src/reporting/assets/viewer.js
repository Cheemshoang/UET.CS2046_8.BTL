"use strict";
(() => {
  const data = JSON.parse(document.getElementById("report-data").textContent);
  const $ = id => document.getElementById(id);
  const games = {
    tic_tac_toe: { label: "3×3 Tic-tac-toe", size: 3, rules: "Three in a row wins. Black plays first." },
    gomoku: { label: "15×15 Gomoku", size: 15, rules: "Five or more in a row wins. Black plays first." },
    xiangqi: { label: "9×10 Xiangqi", rules: "Starting position · Red plays first." },
  };
  const colors = { 1: "Black", "-1": "White" };
  const number = value => Number(value).toLocaleString("en-US");
  const coordinate = move => `${String.fromCharCode(65 + move[1])}${move[0] + 1}`;
  const cell = (text, className) => {
    const span = document.createElement("span");
    span.textContent = text;
    if (className) span.className = className;
    return span;
  };
  let match = null, ply = 0, timer = null;
  function pause() {
    if (timer !== null) clearInterval(timer);
    timer = null;
    $("play").textContent = "Play";
    $("pause").disabled = true;
  }
  function go(position) {
    pause();
    ply = Math.max(0, Math.min(position, match?.moves.length || 0));
    render();
  }
  function drawXiangqi(grid) {
    grid.className = "board-grid xiangqi-board";
    grid.setAttribute("aria-label", "Xiangqi starting position, Red at bottom, Black at top");
    function line(left, top, width, height) {
      const element = cell("", "x-line");
      Object.assign(element.style, { left: `${left}%`, top: `${top}%`, width, height });
      element.setAttribute("aria-hidden", "true");
      grid.append(element);
    }
    for (let row = 0; row < 10; row++) line(10, 8 + row * 84 / 9, "80%", "1px");
    for (let col = 0; col < 9; col++) {
      line(10 + col * 10, 8, "1px", `${84 * 4 / 9}%`);
      line(10 + col * 10, 8 + 84 * 5 / 9, "1px", `${84 * 4 / 9}%`);
      if (col === 0 || col === 8) line(10 + col * 10, 8, "1px", "84%");
      const top = cell(col + 1, "x-coordinate");
      Object.assign(top.style, { left: `${10 + col * 10}%`, top: "2%" });
      const bottom = cell(String.fromCharCode(65 + col), "x-coordinate");
      Object.assign(bottom.style, { left: `${10 + col * 10}%`, bottom: "2%" });
      grid.append(top, bottom);
    }
    for (const row of [0, 7]) {
      const palace = cell("", "x-palace");
      Object.assign(palace.style, { position: "absolute", left: "40%", top: `${8 + row * 84 / 9}%`, width: "20%", height: `${168 / 9}%`, background: "linear-gradient(to top right, transparent calc(50% - .5px), #796949 50%, transparent calc(50% + .5px)), linear-gradient(to bottom right, transparent calc(50% - .5px), #796949 50%, transparent calc(50% + .5px))" });
      palace.setAttribute("aria-hidden", "true");
      grid.append(palace);
    }
    grid.append(cell("River", "x-river"));
    function piece(row, col, glyph, red, name) {
      const element = cell(glyph, `x-piece${red ? " red" : ""}`);
      Object.assign(element.style, { left: `${10 + col * 10}%`, top: `${8 + row * 84 / 9}%` });
      element.setAttribute("role", "img");
      element.setAttribute("aria-label", `${red ? "Red" : "Black"} ${name} at ${coordinate([row, col])}`);
      grid.append(element);
    }
    const names = ["rook", "horse", "elephant", "advisor", "general", "advisor", "elephant", "horse", "rook"];
    for (const red of [false, true]) {
      const back = red ? "俥傌相仕帥仕相傌俥" : "車馬象士將士象馬車";
      [...back].forEach((glyph, col) => piece(red ? 9 : 0, col, glyph, red, names[col]));
      for (const col of [1, 7]) piece(red ? 7 : 2, col, red ? "炮" : "砲", red, "cannon");
      for (const col of [0, 2, 4, 6, 8]) piece(red ? 6 : 3, col, red ? "兵" : "卒", red, "soldier");
    }
  }
  function drawBoard(name) {
    const grid = $("board");
    grid.replaceChildren();
    $("ranks").replaceChildren();
    $("files").replaceChildren();
    $("board-stage").classList.toggle("xiangqi", name === "xiangqi");
    if (name === "xiangqi") { drawXiangqi(grid); return; }
    const size = games[name].size;
    grid.className = "board-grid";
    grid.setAttribute("aria-label", `${games[name].label}, position ${ply}`);
    $("board-stage").style.setProperty("--board-size", size);
    const board = Array(size * size).fill(0);
    const turns = match?.moves.slice(0, ply) || [];
    turns.forEach(turn => { board[turn.move[0] * size + turn.move[1]] = turn.player; });
    for (let i = 0; i < size; i++) {
      $("ranks").append(cell(i + 1));
      $("files").append(cell(String.fromCharCode(65 + i)));
    }
    board.forEach((stone, i) => {
      const square = document.createElement("div"), row = Math.floor(i / size), col = i % size;
      square.className = `board-cell${(row + col) % 2 ? " dark" : ""}`;
      square.setAttribute("role", "img");
      square.setAttribute("aria-label", `${coordinate([row, col])}: ${colors[stone] || "empty"}`);
      if (stone) {
        const piece = cell("", `board-stone ${stone === 1 ? "black" : "white"}`);
        piece.setAttribute("aria-hidden", "true");
        square.append(piece);
      }
      const last = turns.at(-1)?.move;
      if (last && last[0] === row && last[1] === col) square.classList.add("last-move");
      if (match && ply === match.moves.length && (match.winning_line || []).some(m => m[0] === row && m[1] === col)) square.classList.add("winning-cell");
      grid.append(square);
    });
  }
  function render() {
    const name = $("game-select").value;
    const count = match?.moves.length || 0;
    const turn = match?.moves[ply - 1];
    const atEnd = ply === count;
    drawBoard(name);
    $("game-label").textContent = games[name].label;
    $("board-position").textContent = match ? `Ply ${ply}` : "Starting position";
    $("rules").textContent = games[name].rules;
    $("preview-notice").hidden = Boolean(match) && !data.metadata.replay_sampled;
    $("preview-notice").textContent = match && data.metadata.replay_sampled ? "Sample replays: first two games per configuration. Experiment totals, CSV and charts cover all games." : name === "xiangqi" ? "Board preview · Xiangqi engine coming later" : "No saved matches for this game in this report.";
    $("status").textContent = !match ? "Board preview" : atEnd
      ? (match.result === 0 ? "Draw" : `${colors[match.result]} wins${match.reason === "technical_loss" ? " · technical loss" : ""}`)
      : `${ply % 2 ? "White" : "Black"} to move`;
    $("position-label").textContent = `Move ${ply} / ${count}`;
    $("timeline").max = count;
    $("timeline").value = ply;
    $("timeline").disabled = !count;
    $("move-count").textContent = `${Math.ceil(count / 2)} turns · ${count} plies`;
    $("first").disabled = $("previous").disabled = ply === 0;
    $("last").disabled = $("next").disabled = $("step").disabled = $("jump").disabled = atEnd;
    $("play").disabled = $("resume").disabled = $("stop").disabled = !count;
    $("pause").disabled = timer === null;
    $("error").hidden = !match?.error;
    $("error").textContent = match?.error || "";
    $("seed").textContent = match ? `Seed ${match.seed} · ${match.reason === "normal" ? "Normal finish" : "Technical loss"}` : "";
    for (const [i, side] of [[0, "black"], [1, "white"]]) {
      const player = match?.players[i];
      $("player-" + side).textContent = player?.name || "Not connected";
      $("player-" + side).title = player?.name || "Not connected";
      $("side-" + side).textContent = name === "xiangqi" ? (i ? "BLACK" : "RED") : side.toUpperCase();
      $("config-" + side).textContent = !player ? "Awaiting engine" : player.strategy.endsWith(":MCTSAgent")
        ? `c=${Number(player.params?.c ?? Math.SQRT2).toFixed(2)} · iter=${player.budget?.iterations ?? 1000} · ${player.params?.rollout ?? "random"}`
        : `depth=${player.budget?.depth ?? (name === "tic_tac_toe" ? 9 : 2)} · ${player.params?.alpha_beta === false ? "plain minimax" : "alpha-beta"}`;
      const latest = match?.moves.slice(0, ply).findLast(move => move.player === (i ? -1 : 1));
      $("metrics-" + side).replaceChildren();
      $("metrics-" + side).append(cell(latest ? (latest.metrics.iterations !== undefined ? `${number(latest.metrics.iterations)} sims` : `${number(latest.metrics.nodes || 0)} nodes`) : "—"), cell(latest ? `${((latest.think_ms ?? latest.elapsed_ms) / 1000).toFixed(2)}s` : "—"));
    }
    const isMcts = turn?.metrics.iterations !== undefined;
    $("search-detail").textContent = !turn ? "Select a saved move to inspect its search." : isMcts
      ? `${turn.metrics.iterations} iterations · c ${Number(turn.metrics.c).toFixed(3)} · ${turn.metrics.rollout ?? "random"} rollout · ranked by visits`
      : `Depth ${turn.metrics.depth ?? "—"} · ${turn.metrics.cutoffs ?? 0} cutoffs`;
    $("search-limit").textContent = name === "xiangqi" ? "The Xiangqi board is a UI preview. Engine integration is planned separately." : "Minimax uses configured depth and local candidates on Gomoku. MCTS uses its configured rollout policy with a finite budget. Time shows bot thinking time when recorded, otherwise legacy elapsed time. Values are recorded from the moving player's perspective.";
    $("candidate-value-label").textContent = isMcts ? "Wins (W)" : "Score";
    $("candidates").replaceChildren();
    const candidates = [...(turn?.metrics.candidates || [])].sort((a, b) => isMcts ? b.visits - a.visits : b.score - a.score).slice(0, 5);
    candidates.forEach(candidate => {
      const chosen = candidate.move[0] === turn.move[0] && candidate.move[1] === turn.move[1];
      const row = document.createElement("div");
      row.className = `candidate-row${chosen ? " chosen" : ""}`;
      const score = Math.abs(candidate.score) >= 1e6 ? candidate.score.toExponential(2) : number(candidate.score);
      row.append(cell(coordinate(candidate.move)), cell(isMcts ? number(candidate.wins) : score), cell(isMcts ? number(candidate.visits) : "—"), cell(isMcts ? `${(candidate.score * 100).toFixed(1)}%` : "—"));
      $("candidates").append(row);
    });
    if (!candidates.length) $("candidates").append(cell("No candidate data at this position.", "empty-state"));
    $("history").replaceChildren();
    (match?.moves || []).forEach((move, i) => {
      const button = document.createElement("button");
      button.className = `history-row${i + 1 === ply ? " active" : ""}${i + 1 > ply ? " future" : ""}`;
      button.setAttribute("aria-label", `Position ${i + 1}: ${colors[move.player]} ${coordinate(move.move)}`);
      if (i + 1 === ply) button.setAttribute("aria-current", "step");
      const position = cell("", "move-position");
      const piece = cell("", `history-stone ${move.player === 1 ? "black" : "white"}`);
      piece.setAttribute("aria-hidden", "true");
      position.append(piece, cell(`${colors[move.player]} ${coordinate(move.move)}`));
      button.append(cell(i + 1), position, cell(`${((move.think_ms ?? move.elapsed_ms) / 1000).toFixed(2)}s`));
      button.addEventListener("click", () => go(i + 1));
      $("history").append(button);
    });
    if (!count) $("history").append(cell("No recorded moves.", "empty-state"));
  }
  function selectGame() {
    pause();
    $("match-select").replaceChildren();
    const name = $("game-select").value;
    const selected = data.matches.filter(item => item.game.name === name);
    data.matches.forEach((item, i) => {
      if (item.game.name === name) $("match-select").add(new Option(`Match ${$("match-select").options.length + 1}${item.configuration === undefined ? "" : ` · config ${item.configuration}`} · seed ${item.seed}`, i));
    });
    if (!selected.length) $("match-select").add(new Option("Board preview", ""));
    $("match-select").disabled = !selected.length;
    match = selected.length ? data.matches[Number($("match-select").value)] : null;
    ply = 0;
    $("summary").replaceChildren();
    const total = data.metadata.game_totals?.[name];
    const stats = [[total?.games ?? selected.length, "MATCHES"], [total?.normal_wins ?? selected.filter(m => m.reason === "normal" && m.result !== 0).length, "NORMAL WINS"], [total?.draws ?? selected.filter(m => m.result === 0).length, "DRAWS"], [total?.errors ?? selected.filter(m => m.reason !== "normal").length, "BOT ERRORS"]];
    stats.forEach(([value, title]) => {
      const block = document.createElement("div"), strong = document.createElement("strong");
      strong.textContent = value;
      block.append(strong, cell(title));
      $("summary").append(block);
    });
    render();
  }
  function play() {
    if (timer !== null || !match?.moves.length) return;
    if (ply === match.moves.length) ply = 0;
    timer = setInterval(() => {
      ply++;
      if (ply >= match.moves.length) pause();
      render();
    }, 700 / Number($("speed").value));
    render();
    $("play").textContent = "Pause";
  }
  $("game-select").replaceChildren();
  Object.entries(games).forEach(([name, game]) => $("game-select").add(new Option(game.label, name)));
  $("game-select").value = data.matches[0]?.game.name || "tic_tac_toe";
  $("game-select").addEventListener("change", selectGame);
  $("match-select").addEventListener("change", () => { match = data.matches[Number($("match-select").value)]; go(0); });
  $("first").addEventListener("click", () => go(0));
  $("previous").addEventListener("click", () => go(ply - 1));
  $("next").addEventListener("click", () => go(ply + 1));
  $("step").addEventListener("click", () => go(ply + 1));
  $("last").addEventListener("click", () => go(match?.moves.length || 0));
  $("jump").addEventListener("click", () => go(match?.moves.length || 0));
  $("stop").addEventListener("click", () => go(0));
  $("pause").addEventListener("click", pause);
  $("resume").addEventListener("click", play);
  $("play").addEventListener("click", () => timer === null ? play() : pause());
  $("timeline").addEventListener("input", event => go(Number(event.target.value)));
  $("speed").addEventListener("change", () => { if (timer !== null) { pause(); play(); } });
  $("export").addEventListener("click", () => {
    const blob = new Blob(["<!doctype html>\n" + document.documentElement.outerHTML], { type: "text/html;charset=utf-8" });
    const url = URL.createObjectURL(blob), link = document.createElement("a");
    link.href = url;
    link.download = "bot-arena-replay.html";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  document.addEventListener("keydown", event => {
    if (["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(event.target.tagName)) return;
    if (event.key === "ArrowRight") { event.preventDefault(); go(ply + 1); }
    if (event.key === "ArrowLeft") { event.preventDefault(); go(ply - 1); }
  });
  selectGame();
})();
