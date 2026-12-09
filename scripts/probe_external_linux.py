import json
import random
from pathlib import Path
from scripts.evaluate_external_elo import GomocupEngineAgent
from scripts.evaluate_external_elo import _LineProcess
from src.games.registry import create_game

for anchor in json.loads(Path('runs/external_linux/anchors.json').read_text()):
    if anchor['game'] != 'gomoku':
        continue
    game = create_game({'name': 'gomoku'})
    bot = GomocupEngineAgent(game, Path(anchor['path']), anchor['rating'], anchor['path'], movetime_ms=200)
    try:
        print(anchor, flush=True)
        proc = _LineProcess(Path(anchor['path']))
        proc.send('START 15')
        print(proc.read_until(lambda s: s.strip().upper().startswith('OK'), timeout_sec=60), flush=True)
        proc.close(quit_cmd='END')
    except Exception as error:
        print(repr(error), flush=True)
    finally:
        bot.close()
