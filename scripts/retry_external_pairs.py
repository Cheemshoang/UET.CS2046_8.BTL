"""Retry failed pairs and append only successful results."""
import argparse
import json
from pathlib import Path
from scripts.run_external_equal_time import play


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    error_path = args.directory / 'errors.jsonl'
    pending = [json.loads(line) for line in error_path.read_text().splitlines()]
    remaining = []
    with (args.directory / 'games.jsonl').open('a') as output:
        for item in pending:
            try:
                rows = play(item['job'])
                for row in rows:
                    output.write(json.dumps(row, allow_nan=False) + '\n')
                output.flush()
                print('Recovered', item['job'], flush=True)
            except Exception as error:
                remaining.append(dict(job=item['job'], error=repr(error)))
    history = args.directory / 'retry_history.jsonl'
    with history.open('a') as log:
        for item in pending:
            log.write(json.dumps(item) + '\n')
    error_path.write_text(''.join(json.dumps(item) + '\n' for item in remaining))
    if remaining:
        raise RuntimeError('Some external pairs still failed')


if __name__ == '__main__':
    main()
