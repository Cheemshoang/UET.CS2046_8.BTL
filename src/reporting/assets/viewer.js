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
  const sideName = (gameName, player) => gameName === "xiangqi" ? (player === 1 ? "Red" : "Black") : colors[player];
  const number = value => Number(value).toLocaleString("en-US");
  const ptCoord = (r, c) => `${String.fromCharCode(65 + c)}${r + 1}`;
  const coordinate = move => move.length === 4
    ? `${ptCoord(move[0], move[1])}→${ptCoord(move[2], move[3])}`
    : ptCoord(move[0], move[1]);
  const sameMove = (a, b) => Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((v, i) => v === b[i]);
  const cell = (text, className) => {
    const span = document.createElement("span");
    span.textContent = text;
    if (className) span.className = className;
    return span;
  };
  const HOSHI_15 = new Set(["3,3", "3,11", "7,7", "11,3", "11,11"]);
  const XIANGQI_START = [
    -5, -4, -3, -2, -1, -2, -3, -4, -5,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
     0, -6,  0,  0,  0,  0,  0, -6,  0,
    -7,  0, -7,  0, -7,  0, -7,  0, -7,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
     7,  0,  7,  0,  7,  0,  7,  0,  7,
     0,  6,  0,  0,  0,  0,  0,  6,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
     5,  4,  3,  2,  1,  2,  3,  4,  5,
  ];
  const XIANGQI_INFO = {
     1: ["帥", "general"],  2: ["仕", "advisor"],  3: ["相", "elephant"],  4: ["傌", "horse"],  5: ["俥", "rook"],  6: ["炮", "cannon"],  7: ["兵", "soldier"],
    "-1": ["將", "general"], "-2": ["士", "advisor"], "-3": ["象", "elephant"], "-4": ["馬", "horse"], "-5": ["車", "rook"], "-6": ["砲", "cannon"], "-7": ["卒", "soldier"],
  };
  let match = null, ply = 0, timer = null, flipped = false;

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

  function scoreToWinProb(score, isMcts) {
    const val = Number(score ?? 0);
    if (isMcts) return Math.max(0.01, Math.min(0.99, val));
    if (val >= 5e8) return 0.99;
    if (val <= -5e8) return 0.01;
    return Math.max(0.01, Math.min(0.99, 0.5 + 0.49 * Math.tanh(val / 3000)));
  }

  function updateEvalBar() {
    let p1Share = 50;
    if (match && ply > 0) {
      const count = match.moves.length;
      if (ply === count && (match.result === 1 || match.result === -1)) {
        p1Share = match.result === 1 ? 96 : 4;
      } else if (ply === count && match.result === 0) {
        p1Share = 50;
      } else {
        const turn = match.moves[ply - 1];
        const isMcts = turn?.metrics?.iterations !== undefined;
        const cands = turn?.metrics?.candidates || [];
        if (cands.length) {
          const best = [...cands].sort((a, b) => isMcts ? (b.visits - a.visits) : (b.score - a.score))[0];
          const moverWinProb = scoreToWinProb(best.score, isMcts);
          const p1Prob = turn.player === 1 ? moverWinProb : (1 - moverWinProb);
          p1Share = Math.round(p1Prob * 100);
        }
      }
    }
    const topShare = 100 - p1Share;
    if ($("eval-fill-top")) {
      $("eval-fill-top").style.height = `${topShare}%`;
      $("eval-bar-wrap")?.style.setProperty("--eval-top-pct", `${topShare}%`);
    }
    if ($("eval-top-label")) $("eval-top-label").textContent = `${topShare}%`;
    if ($("eval-bottom-label")) $("eval-bottom-label").textContent = `${p1Share}%`;
  }

  function drawXiangqi(grid) {
    grid.className = "board-grid xiangqi-board";
    grid.setAttribute("aria-label", `Xiangqi position ${ply}, Red at bottom, Black at top`);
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
      Object.assign(palace.style, { position: "absolute", left: "40%", top: `${8 + row * 84 / 9}%`, width: "20%", height: `${168 / 9}%`, background: "linear-gradient(to top right, transparent calc(50% - .5px), #6b5331 50%, transparent calc(50% + .5px)), linear-gradient(to bottom right, transparent calc(50% - .5px), #6b5331 50%, transparent calc(50% + .5px))" });
      palace.setAttribute("aria-hidden", "true");
      grid.append(palace);
    }
    grid.append(cell("River", "x-river"));
    const board = [...XIANGQI_START];
    const turns = (match?.game.name === "xiangqi" ? match.moves.slice(0, ply) : []) || [];
    turns.forEach(turn => {
      const [fr, fc, tr, tc] = turn.move;
      board[tr * 9 + tc] = board[fr * 9 + fc];
      board[fr * 9 + fc] = 0;
    });
    const mapRow = r => flipped ? (9 - r) : r;
    const mapCol = c => flipped ? (8 - c) : c;
    const lastMove = turns.at(-1)?.move;
    if (lastMove && lastMove.length === 4) {
      const origin = cell("", "x-origin");
      Object.assign(origin.style, { left: `${10 + mapCol(lastMove[1]) * 10}%`, top: `${8 + mapRow(lastMove[0]) * 84 / 9}%` });
      origin.setAttribute("aria-hidden", "true");
      grid.append(origin);
    }
    board.forEach((code, idx) => {
      if (!code) return;
      const row = Math.floor(idx / 9), col = idx % 9;
      const red = code > 0;
      const [glyph, name] = XIANGQI_INFO[code];
      const isLastTarget = lastMove && lastMove.length === 4 && lastMove[2] === row && lastMove[3] === col;
      const element = cell(glyph, `x-piece${red ? " red" : ""}${isLastTarget ? " last-move" : ""}`);
      Object.assign(element.style, { left: `${10 + mapCol(col) * 10}%`, top: `${8 + mapRow(row) * 84 / 9}%` });
      element.setAttribute("role", "img");
      element.setAttribute("aria-label", `${red ? "Red" : "Black"} ${name} at ${ptCoord(row, col)}`);
      grid.append(element);
    });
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
      const rIdx = flipped ? (size - 1 - i) : i;
      const cIdx = flipped ? (size - 1 - i) : i;
      $("ranks").append(cell(rIdx + 1));
      $("files").append(cell(String.fromCharCode(65 + cIdx)));
    }
    for (let disp = 0; disp < size * size; disp++) {
      const dRow = Math.floor(disp / size), dCol = disp % size;
      const row = flipped ? (size - 1 - dRow) : dRow;
      const col = flipped ? (size - 1 - dCol) : dCol;
      const stone = board[row * size + col];
      const square = document.createElement("div");
      square.className = `board-cell${(row + col) % 2 ? " dark" : ""}`;
      square.setAttribute("role", "img");
      square.setAttribute("aria-label", `${coordinate([row, col])}: ${colors[stone] || "empty"}`);
      if (size === 15 && HOSHI_15.has(`${row},${col}`) && !stone) {
        const dot = cell("", "hoshi-dot");
        dot.setAttribute("aria-hidden", "true");
        square.append(dot);
      }
      if (stone) {
        const piece = cell("", `board-stone ${stone === 1 ? "black" : "white"}`);
        piece.setAttribute("aria-hidden", "true");
        square.append(piece);
      }
      const last = turns.at(-1)?.move;
      if (last && last[0] === row && last[1] === col) square.classList.add("last-move");
      if (match && ply === match.moves.length && (match.winning_line || []).some(m => m[0] === row && m[1] === col)) square.classList.add("winning-cell");
      grid.append(square);
    }
  }

  function render() {
    const name = $("game-select").value;
    const count = match?.moves.length || 0;
    const turn = match?.moves[ply - 1];
    const atEnd = ply === count;
    drawBoard(name);
    updateEvalBar();
    $("game-label").textContent = games[name].label;
    $("board-position").textContent = match ? `Ply ${ply}` : "Starting position";
    $("rules").textContent = games[name].rules;
    $("preview-notice").hidden = Boolean(match);
    $("preview-notice").textContent = name === "xiangqi" ? "Board preview · Xiangqi engine coming later" : "No saved matches for this game in this report.";
    const firstSide = sideName(name, 1);
    const secondSide = sideName(name, -1);
    $("status").textContent = !match ? "Board preview" : atEnd
      ? (match.result === null || match.result === undefined
          ? `${ply % 2 ? secondSide : firstSide} to move · in progress`
          : (match.result === 0 ? "Draw" : `${sideName(name, match.result)} wins${match.reason === "technical_loss" ? " · technical loss" : ""}`))
      : `${ply % 2 ? secondSide : firstSide} to move`;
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
    $("seed").textContent = match ? `Seed ${match.seed} · ${match.reason === "normal" ? "Normal finish" : (match.reason === "in_progress" ? "In progress" : "Technical loss")}` : "";
    for (const [i, side] of [[0, "black"], [1, "white"]]) {
      const player = match?.players[i];
      $("player-" + side).textContent = player?.name || "Not connected";
      $("player-" + side).title = player?.name || "Not connected";
      $("side-" + side).textContent = name === "xiangqi" ? (i ? "BLACK" : "RED") : side.toUpperCase();
      $("config-" + side).textContent = !player ? "Awaiting engine" : player.strategy.endsWith(":MCTSAgent")
        ? `c=${Number(player.params?.c ?? Math.SQRT2).toFixed(2)} · iter=${player.budget?.iterations ?? 1000} · ${player.params?.uct_variant || "standard"} · ${player.params?.rollout_policy || "random"}`
        : player.strategy.endsWith(":RandomAgent")
        ? "random baseline"
        : `depth=${player.budget?.depth ?? (name === "tic_tac_toe" ? 9 : 2)} · ${player.params?.pvs ? ("pvs+" + (player.params?.eval_mode || "heuristic")) : (player.params?.alpha_beta === false ? "minimax" : "alpha-beta")}`;
      const latest = match?.moves.slice(0, ply).findLast(move => move.player === (i ? -1 : 1));
      $("metrics-" + side).replaceChildren();
      $("metrics-" + side).append(cell(latest ? (latest.metrics.iterations !== undefined ? `${number(latest.metrics.iterations)} sims` : `${number(latest.metrics.nodes || 0)} nodes`) : "—"), cell(latest ? `${((latest.think_ms ?? latest.elapsed_ms) / 1000).toFixed(2)}s` : "—"));
    }
    const isMcts = turn?.metrics.iterations !== undefined;
    const rolloutLabel = turn?.metrics.rollout || "random";
    $("search-detail").textContent = !turn ? "Select a saved move to inspect its search." : isMcts
      ? `${turn.metrics.iterations} iterations · c ${Number(turn.metrics.c).toFixed(3)} · ${rolloutLabel} rollout · ranked by visits`
      : `Depth ${turn.metrics.depth ?? "—"} · ${turn.metrics.cutoffs ?? 0} cutoffs`;
    $("search-limit").textContent = (!match && name === "xiangqi") ? "The Xiangqi board is a UI preview. Engine integration is planned separately." : "Minimax uses configured depth and local candidates on Gomoku/Xiangqi. MCTS uses finite rollouts. Values are recorded at search time from the moving player's perspective.";
    $("candidate-value-label").textContent = isMcts ? "Wins (W)" : "Score";
    $("candidates").replaceChildren();
    const candidates = [...(turn?.metrics.candidates || [])].sort((a, b) => isMcts ? b.visits - a.visits : b.score - a.score).slice(0, 5);
    const maxWeight = candidates.length
      ? Math.max(1, ...candidates.map(c => isMcts ? (c.visits || 1) : Math.abs(c.score || 1)))
      : 1;
    candidates.forEach(candidate => {
      const chosen = sameMove(candidate.move, turn.move);
      const row = document.createElement("div");
      row.className = `candidate-row${chosen ? " chosen" : ""}`;
      const share = isMcts
        ? Math.round(((candidate.visits || 0) / maxWeight) * 100)
        : 0;
      row.style.setProperty("--visit-share", `${share}%`);
      const score = Math.abs(candidate.score) >= 1e6 ? candidate.score.toExponential(2) : number(candidate.score);
      row.append(cell(coordinate(candidate.move)), cell(isMcts ? number(candidate.wins) : score), cell(isMcts ? number(candidate.visits) : "—"), cell(isMcts ? `${(candidate.score * 100).toFixed(1)}%` : "—"));
      $("candidates").append(row);
    });
    if (!candidates.length) $("candidates").append(cell("No candidate data at this position.", "empty-state"));
    $("history").replaceChildren();
    (match?.moves || []).forEach((move, i) => {
      const button = document.createElement("button");
      button.className = `history-row${i + 1 === ply ? " active" : ""}${i + 1 > ply ? " future" : ""}`;
      const pName = sideName(name, move.player);
      button.setAttribute("aria-label", `Position ${i + 1}: ${pName} ${coordinate(move.move)}`);
      if (i + 1 === ply) button.setAttribute("aria-current", "step");
      const position = cell("", "move-position");
      const piece = cell("", `history-stone ${move.player === 1 ? "black" : "white"}`);
      piece.setAttribute("aria-hidden", "true");
      position.append(piece, cell(`${pName} ${coordinate(move.move)}`));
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
      if (item.game.name === name) $("match-select").add(new Option(`Match ${$("match-select").options.length + 1} · seed ${item.seed}`, i));
    });
    if (!selected.length) $("match-select").add(new Option("Board preview", ""));
    $("match-select").disabled = !selected.length;
    match = selected.length ? data.matches[Number($("match-select").value)] : null;
    ply = 0;
    $("summary").replaceChildren();
    const stats = [
      [selected.length, "MATCHES"],
      [selected.filter(m => m.reason === "normal" && (m.result === 1 || m.result === -1)).length, "NORMAL WINS"],
      [selected.filter(m => m.result === 0).length, "DRAWS"],
      [selected.filter(m => m.reason === "technical_loss").length, "BOT ERRORS"],
    ];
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
  $("flip-board")?.addEventListener("click", () => {
    flipped = !flipped;
    render();
  });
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
