"""Refresh interim reports when the publisher archives a completed stage.

The existing sync process publishes the generated files. Stop before the
final postprocessor starts so its final report cannot be overwritten.
"""
import json
import os
import subprocess
import time
from pathlib import Path

D = Path('experiments/llm_backbone_generalization')
R = Path('/tmp/beatllm-backbone-study')
S = Path('research/llm-backbone-generalization')
PYTHON = '/home/sogang/mnt/db_1/anaconda3/envs/qwen/bin/python'


def finished():
    log = R / 'logs/campaign.jsonl'
    if not log.exists():
        return False
    for line in log.read_text().splitlines():
        try:
            if json.loads(line).get('event') == 'campaign_finished':
                return True
        except json.JSONDecodeError:
            continue
    return False


def main():
    os.environ['PYTHONPATH'] = str(Path.cwd()) + os.pathsep + os.environ.get('PYTHONPATH', '')
    previous = None
    while not finished():
        summaries = tuple(sorted(p.name for p in D.glob('stage_*_summary.json')))
        if summaries and summaries != previous:
            try:
                if json.loads((D / 'STATUS.json').read_text())['status'] != 'running':
                    return
                subprocess.run([PYTHON, str(S / 'stage_compare.py')], check=True)
                if finished():
                    return
                subprocess.run([PYTHON, str(S / 'interim_report.py')], check=True)
                previous = summaries
                print('Refreshed reports:', len(summaries), 'stages', flush=True)
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                print('Report refresh deferred:', repr(exc), flush=True)
        time.sleep(60)


if __name__ == '__main__':
    main()
