"""Solve all reachable 3x3 positions and audit a fixed-seed MCTS policy."""

import csv
import json
import random
import time
from pathlib import Path

from src.games.connect_n import ConnectN
from src.strategies.mcts import MCTSAgent


LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6),
         (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


def independent_outcome(board):
    for a, b, c in LINES:
        if board[a] and board[a] == board[b] == board[c]:
            return board[a]
    return None if 0 in board else 0


def verify_certificate(path):
    with path.open(encoding='utf-8') as source:
        rows = list(csv.DictReader(source))
    values = {(tuple(map(int, r['board'].split())), int(r['to_move'])): int(r['negamax_value'])
              for r in rows}
    assert len(values) == len(rows)
    for (board, player), value in values.items():
        outcome = independent_outcome(board)
        if outcome is not None:
            assert value == outcome * player
        else:
            children = []
            for index, cell in enumerate(board):
                if cell == 0:
                    child = list(board);child[index] = player
                    children.append(-values[(tuple(child), -player)])
            assert value == max(children)
    assert values[((0,) * 9, 1)] == 0
    return len(values)


def main():
    started = time.perf_counter()
    game = ConnectN()
    values, terminals = {}, {}

    def solve(state):
        key = (state.board, state.to_move)
        if key in values:
            return values[key]
        result = independent_outcome(state.board)
        assert game.outcome(state) == result
        if result is not None:
            terminals[key] = result
            value = result * state.to_move
        else:
            value = max(-solve(game.apply_move(state, move)) for move in game.legal_moves(state))
        values[key] = value
        return value

    root_value = solve(game.initial_state())
    assert root_value == 0
    assert set(values.values()) <= {-1, 0, 1}
    assert independent_outcome((1, 1, 1, -1, -1, 0, 0, 0, 0)) == 1
    assert independent_outcome((1, -1, 1, 1, -1, -1, -1, 1, 1)) == 0

    optimal_audits = []
    for side in (1, -1):
        visited = set()

        def check_optimal(state):
            key = (state.board, state.to_move)
            if key in visited:
                return
            visited.add(key)
            result = game.outcome(state)
            if result is not None:
                assert result != -side
                return
            legal = game.legal_moves(state)
            if state.to_move == side:
                best = max(legal, key=lambda m: -values[(game.apply_move(state, m).board, -state.to_move)])
                check_optimal(game.apply_move(state, best))
            else:
                for move in legal:
                    check_optimal(game.apply_move(state, move))

        check_optimal(game.initial_state())
        optimal_audits.append({"side": side, "states_checked": len(visited), "no_loss": True})

    selection = json.loads(Path('paper/data/selected_params.json').read_text(encoding='utf-8'))['tic_tac_toe']
    bot = MCTSAgent(game, c=selection['c'], rollout_policy='random', uct_variant='standard')
    audits = []
    for side in (1, -1):
        visited, counterexample = set(), []
        decisions = 0
        deadline = time.perf_counter() + 120

        def check_mcts(state, path):
            nonlocal decisions
            if time.perf_counter() > deadline:
                raise TimeoutError
            if state in visited:
                return True
            visited.add(state)
            result = game.outcome(state)
            if result is not None:
                if result == -side:
                    counterexample.extend(path)
                    return False
                return True
            legal = game.legal_moves(state)
            if state.to_move == side:
                decision = bot.select_move(state, legal, {'iterations': selection['iterations']}, random.Random(42))
                decisions += 1
                return check_mcts(game.apply_move(state, decision.move), path + [decision.move])
            for move in legal:
                if not check_mcts(game.apply_move(state, move), path + [move]):
                    return False
            return True

        audit_started = time.perf_counter()
        try:
            passed = check_mcts(game.initial_state(), [])
            status = 'verified_fixed_policy' if passed else 'counterexample'
        except TimeoutError:
            status = 'time_limit'
        if counterexample:
            state = game.initial_state()
            for move in counterexample:
                state = game.apply_move(state, move)
            assert game.outcome(state) == -side
        audits.append({'side': side, 'status': status, 'states_checked': len(visited),
                       'mcts_decisions': decisions, 'counterexample': counterexample,
                       'wall_seconds': time.perf_counter() - audit_started})

    data = Path('paper/data')
    with (data / 'ttt_state_values.csv').open('w', encoding='utf-8', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(['board', 'to_move', 'negamax_value', 'terminal_outcome'])
        for (board, to_move), value in sorted(values.items()):
            writer.writerow([' '.join(map(str, board)), to_move, value, terminals.get((board, to_move), '')])
    certificate_checks = verify_certificate(data / 'ttt_state_values.csv')
    result = {'root_value': root_value, 'reachable_positions_without_symmetry_reduction': len(values),
              'terminal_positions': len(terminals), 'independent_terminal_checks': len(values),
              'saved_certificate_backup_checks': certificate_checks,
              'optimal_policy_audits': optimal_audits,
              'mcts_policy': {'c': selection['c'], 'iterations': selection['iterations'],
                              'variant': 'standard', 'rollout': 'random', 'rng_reset_each_decision': 42},
              'mcts_audits': audits, 'wall_seconds': time.perf_counter() - started}
    (data / 'ttt_verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
