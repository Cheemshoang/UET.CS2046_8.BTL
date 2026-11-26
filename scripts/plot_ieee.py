"""Generate IEEE-formatted plots (.pdf / .png) and LaTeX tables (ieee_tables.tex) from a run directory."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def load_run_data(run_dir: Path):
    summary_rows = []
    csv_path = run_dir / "summary.csv"
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            summary_rows = list(reader)

    matches = []
    jsonl_path = run_dir / "games.jsonl"
    if jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    matches.append(json.loads(line))
    return summary_rows, matches


def _canonical_pair(players: list[dict], player_order: list[int] | None):
    if player_order == [1, 0] and len(players) == 2:
        return players[1]["name"], players[0]["name"]
    if len(players) >= 2:
        return players[0]["name"], players[1]["name"]
    name = players[0]["name"] if players else "Bot"
    return name, name


def generate_latex_tables(run_dir: Path, summary_rows: list[dict], matches: list[dict]) -> Path:
    lines = [
        "% Auto-generated IEEE LaTeX Tables from deletemyai run: " + run_dir.name,
        "",
        "% Table 1: Overall Matchup Win / Draw / Loss & Per-Player Search Cost Summary",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\caption{Experimental Matchup Summary}",
        "\\begin{tabular}{llrrrrrrr}",
        "\\hline",
        "Game & Matchup ($P_1$ vs. $P_2$) & Games & $P_1$ Win\\% & Draw\\% & $P_1$ ms/move & $P_2$ ms/move & $P_1$ Nodes/move & $P_2$ Nodes/move \\\\",
        "\\hline",
    ]

    groups = defaultdict(list)
    for m in matches:
        gname = m["game"]["name"]
        p1_name, p2_name = _canonical_pair(m.get("players", []), m.get("player_order"))
        groups[(gname, p1_name, p2_name)].append(m)

    for (gname, p1_label, p2_label), group in sorted(groups.items()):
        total = len(group)
        p1_wins = 0
        draws = 0
        p1_think, p2_think = 0.0, 0.0
        p1_nodes, p2_nodes = 0, 0
        p1_moves, p2_moves = 0, 0

        for m in group:
            res = m.get("result")
            order = m.get("player_order", [0, 1])
            p1_side = 1 if order[0] == 0 else -1
            if res == 0:
                draws += 1
            elif res in (1, -1):
                if res == p1_side:
                    p1_wins += 1

            for turn in m.get("moves", []):
                t_ms = float(turn.get("think_ms", turn.get("elapsed_ms", 0.0)))
                nds = int(turn.get("metrics", {}).get("nodes", 0))
                if turn.get("player") == p1_side:
                    p1_think += t_ms
                    p1_nodes += nds
                    p1_moves += 1
                else:
                    p2_think += t_ms
                    p2_nodes += nds
                    p2_moves += 1

        win_pct = 100.0 * p1_wins / max(1, total)
        draw_pct = 100.0 * draws / max(1, total)
        p1_avg_ms = p1_think / max(1, p1_moves)
        p2_avg_ms = p2_think / max(1, p2_moves)
        p1_avg_nodes = p1_nodes / max(1, p1_moves)
        p2_avg_nodes = p2_nodes / max(1, p2_moves)
        matchup_str = f"{p1_label} vs. {p2_label}".replace("_", "\\_")
        g_str = gname.replace("_", "\\_")
        lines.append(
            f"{g_str} & {matchup_str} & {total} & {win_pct:.1f}\\% & {draw_pct:.1f}\\% & "
            f"{p1_avg_ms:.2f} & {p2_avg_ms:.2f} & {p1_avg_nodes:.1f} & {p2_avg_nodes:.1f} \\\\"
        )

    lines.extend([
        "\\hline",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ])

    # Table 2: Dedicated Minimax vs. Alpha-Beta Search Efficiency per Player
    mm_stats = defaultdict(lambda: {"moves": 0, "nodes": 0, "cutoffs": 0, "think_ms": 0.0})
    for m in matches:
        gname = m["game"]["name"]
        for side_idx, p in enumerate(m.get("players", [])):
            if not p.get("strategy", "").endswith(":MinimaxAgent"):
                continue
            ab = bool(p.get("params", {}).get("alpha_beta", True))
            depth = p.get("budget", {}).get("depth", "")
            key = (gname, p["name"], ab, depth)
            side_sign = 1 if side_idx == 0 else -1
            for turn in m.get("moves", []):
                if turn.get("player") == side_sign:
                    mm_stats[key]["moves"] += 1
                    mm_stats[key]["nodes"] += int(turn.get("metrics", {}).get("nodes", 0))
                    mm_stats[key]["cutoffs"] += int(turn.get("metrics", {}).get("cutoffs", 0))
                    mm_stats[key]["think_ms"] += float(turn.get("think_ms", turn.get("elapsed_ms", 0.0)))

    if mm_stats:
        lines.extend([
            "% Table 2: Minimax vs. Alpha-Beta Per-Move Search Cost Comparison",
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Minimax vs. Alpha-Beta Pruning Search Efficiency}",
            "\\begin{tabular}{llrrrr}",
            "\\hline",
            "Game & Agent & Depth & Nodes/Move & Cutoffs/Move & Think (ms)/Move \\\\",
            "\\hline",
        ])
        for (gname, pname, ab, depth), st in sorted(mm_stats.items()):
            m_cnt = max(1, st["moves"])
            g_str = gname.replace("_", "\\_")
            p_str = pname.replace("_", "\\_")
            lines.append(
                f"{g_str} & {p_str} & {depth} & {st['nodes'] / m_cnt:.1f} & "
                f"{st['cutoffs'] / m_cnt:.1f} & {st['think_ms'] / m_cnt:.2f} \\\\"
            )
        lines.extend([
            "\\hline",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ])

    # Table 3: Root Candidate Statistics (W, N, W/N) from first MCTS turn found
    mcts_turn = None
    for m in matches:
        for turn in m.get("moves", []):
            if "iterations" in turn.get("metrics", {}) and turn["metrics"].get("candidates"):
                mcts_turn = (m["game"]["name"], turn)
                break
        if mcts_turn:
            break

    if mcts_turn:
        gname, turn = mcts_turn
        cands = sorted(turn["metrics"]["candidates"], key=lambda c: -c.get("visits", 0))[:6]
        lines.extend([
            "% Table 3: Root Candidate Statistics (W, N, W/N, UCT)",
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{Root Candidate Statistics on {gname.replace('_', ' ')} (Iterations={turn['metrics']['iterations']}, $c={turn['metrics']['c']:.2f}$)}}",
            "\\begin{tabular}{lrrrr}",
            "\\hline",
            "Move & Wins ($W_i$) & Visits ($N_i$) & Win Rate ($W_i / N_i$) & UCT Score \\\\",
            "\\hline",
        ])
        for c in cands:
            mv = str(tuple(c["move"]))
            w = float(c.get("wins", 0.0))
            n = int(c.get("visits", 0))
            wr = 100.0 * float(c.get("score", 0.0))
            uct = float(c.get("uct", 0.0))
            lines.append(f"{mv} & {w:.1f} & {n} & {wr:.1f}\\% & {uct:.3f} \\\\")
        lines.extend([
            "\\hline",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ])

    tex_path = run_dir / "ieee_tables.tex"
    tex_path.write_text("\n".join(lines), encoding="utf-8")
    return tex_path


def generate_plots(run_dir: Path, matches: list[dict]) -> list[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Notice: matplotlib not installed; skipped PDF/PNG plot generation (ieee_tables.tex was created).")
        return []

    created_files = []
    c_iter_stats = defaultdict(lambda: [0.0, 0])    # (c, iter) -> [mcts_score, count]
    variant_stats = defaultdict(lambda: [0.0, 0])   # variant -> [score, count]
    rollout_stats = defaultdict(lambda: [0.0, 0])   # (policy, iter) -> [score, count]

    for m in matches:
        res = m.get("result")
        if res is None:
            continue
        players = m.get("players", [])
        both_mcts = len(players) == 2 and all(p.get("strategy", "").endswith(":MCTSAgent") for p in players)
        has_baseline_anchor = both_mcts and any("Baseline" in p.get("name", "") for p in players)

        for side_idx, p in enumerate(players):
            if not p.get("strategy", "").endswith(":MCTSAgent"):
                continue
            player_sign = 1 if side_idx == 0 else -1
            score = 0.5 if res == 0 else (1.0 if res == player_sign else 0.0)
            c_val = float(p.get("params", {}).get("c", 1.4))
            iters = int(p.get("budget", {}).get("iterations", 1000))
            variant = p.get("params", {}).get("uct_variant", "standard")
            policy = p.get("params", {}).get("rollout_policy", "random")

            # Avoid pooling the fixed baseline anchor across all challenger sweep runs
            if has_baseline_anchor and "Baseline" in p.get("name", ""):
                continue

            c_iter_stats[(c_val, iters)][0] += score
            c_iter_stats[(c_val, iters)][1] += 1
            variant_stats[variant][0] += score
            variant_stats[variant][1] += 1
            rollout_stats[(policy, iters)][0] += score
            rollout_stats[(policy, iters)][1] += 1

    if c_iter_stats:
        fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
        by_c = defaultdict(list)
        for (c_val, iters), (tot_score, cnt) in sorted(c_iter_stats.items()):
            by_c[c_val].append((iters, 100.0 * tot_score / max(1, cnt)))
        for c_val, pts in sorted(by_c.items()):
            xs = [pt[0] for pt in pts]
            ys = [pt[1] for pt in pts]
            ax.plot(xs, ys, marker="o", linewidth=1.4, markersize=4, label=f"$c = {c_val:g}$")
        ax.set_xlabel("MCTS Iterations per Move", fontsize=8)
        ax.set_ylabel("Score / Win Rate (%)", fontsize=8)
        ax.set_title("Effect of Exploration Constant $c$ & Iterations", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            out = run_dir / f"ieee_c_iterations.{ext}"
            fig.savefig(out, dpi=300)
            created_files.append(out)
        plt.close(fig)

    policies_present = {pol for (pol, _) in rollout_stats.keys()}
    if len(policies_present) > 1:
        fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=300)
        by_pol = defaultdict(list)
        for (pol, iters), (tot_score, cnt) in sorted(rollout_stats.items()):
            by_pol[pol].append((iters, 100.0 * tot_score / max(1, cnt)))
        for pol, pts in sorted(by_pol.items()):
            xs = [pt[0] for pt in pts]
            ys = [pt[1] for pt in pts]
            ax.plot(xs, ys, marker="s", linewidth=1.5, markersize=4, label=f"{pol.capitalize()} rollout")
        ax.set_xlabel("MCTS Iterations per Move", fontsize=8)
        ax.set_ylabel("Score / Win Rate (%)", fontsize=8)
        ax.set_title("Random vs. Heuristic Rollout Convergence", fontsize=9)
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            out = run_dir / f"ieee_rollout_comparison.{ext}"
            fig.savefig(out, dpi=300)
            created_files.append(out)
        plt.close(fig)

    if len(variant_stats) > 1:
        fig, ax = plt.subplots(figsize=(3.5, 2.4), dpi=300)
        names = list(variant_stats.keys())
        vals = [100.0 * variant_stats[k][0] / max(1, variant_stats[k][1]) for k in names]
        ax.bar(names, vals, color="#4c78a8", edgecolor="#1f2d3d")
        ax.set_ylabel("Score Rate vs. Standard (%)", fontsize=8)
        ax.set_title("UCT Formula Variants Comparison", fontsize=9)
        ax.tick_params(axis="x", labelsize=7, rotation=20)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_ylim(0, 105)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            out = run_dir / f"ieee_uct_variants.{ext}"
            fig.savefig(out, dpi=300)
            created_files.append(out)
        plt.close(fig)

    return created_files


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export IEEE LaTeX tables and plots from a run directory")
    parser.add_argument("run_dir", help="Path to runs/<run-id> directory")
    args = parser.parse_args(argv)
    run_path = Path(args.run_dir).resolve()
    if not run_path.is_dir():
        raise SystemExit(f"Run directory not found: {run_path}")
    summary_rows, matches = load_run_data(run_path)
    tex_path = generate_latex_tables(run_path, summary_rows, matches)
    print(f"LaTeX tables written to: {tex_path}")
    for plot_path in generate_plots(run_path, matches):
        print(f"Plot written to: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
