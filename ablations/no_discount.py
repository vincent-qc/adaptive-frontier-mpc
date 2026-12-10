from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
import json
import sys
from zoneinfo import ZoneInfo

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runner import summarize_trials
from runners.mountaincar_3p import MountainCar3PeakRunner
from src.learner_agent import LearnerAgent


def save(path, record):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False))
    temporary.replace(path)


def main():
    output = ROOT / 'ablations/output'
    checkpoints = output / 'no_discount_seeds'
    checkpoints.mkdir(parents=True, exist_ok=True)
    original = json.loads((output / 'afmpc.json').read_text())
    params = {**original['params'], 'novelty_discount': 1.0}
    spec = dict(name='AFMPC no discount', label='afmpc_no_discount',
                factory=LearnerAgent, params=params)
    runner = MountainCar3PeakRunner([spec], 30000, 30, 10, 5000, output)
    pending = [seed for seed in range(30) if not (checkpoints / f'{seed}.json').exists()]
    with ProcessPoolExecutor(10, mp_context=get_context('spawn'),
                             initializer=torch.set_num_threads, initargs=(1,)) as pool:
        futures = {pool.submit(runner.run_seed, spec, seed): seed for seed in pending}
        for future in as_completed(futures):
            seed = futures[future]
            trial = future.result()
            assert trial['seed'] == seed and trial['steps'] == 30000
            assert trial['frozen']['steps'] == 5000
            save(checkpoints / f'{seed}.json', trial)
            print(f'Saved seed {seed}: {trial["elapsed_seconds"]:.1f}s', flush=True)
    trials = [json.loads((checkpoints / f'{seed}.json').read_text()) for seed in range(30)]
    record = {**original, 'agent': spec['label'], 'method': spec['name'], 'params': params,
              'num_seeds': 30, 'seed_start': 0, 'threads': 10, 'trials': trials,
              'created_at': datetime.now(ZoneInfo('America/New_York')).isoformat(),
              'stats': {'training': summarize_trials(trials),
                        'frozen': summarize_trials([t['frozen'] for t in trials])}}
    record.pop('seed_batches', None)
    save(output / 'afmpc_no_discount.json', record)
    print('Completed 30 seeds.', flush=True)


if __name__ == '__main__':
    main()
