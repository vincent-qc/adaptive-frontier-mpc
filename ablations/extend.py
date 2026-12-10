"""Append seeds 30–59 to the existing ablations, checkpointing each new trial."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
from multiprocessing import get_context
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runner import append_trials, summarize_trials
from runners.mountaincar_3p import MountainCar3PeakRunner
from src.agent import Agent
from src.learner_agent import LearnerAgent
from src.learner_scorer import LearnerScorer

OUTPUT = ROOT / 'ablations' / 'output'
BATCH = OUTPUT / 'seeds_30_59'
NAMES = ['afmpc', 'afmpc_no_adaptation', 'afmpc_no_frontier', 'afmpc_no_residual']


class FixedWeightAgent(Agent):
    def __init__(self, env, seed=0, progress=None):
        scorer = LearnerScorer(env.observation_space.shape[0],
                               env.action_space.shape[0], seed=seed)
        super().__init__(env, scorer, progress=progress)


def atomic_json(path, record):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False))
    temporary.replace(path)


def main():
    BATCH.mkdir(parents=True, exist_ok=True)
    # Keep an immutable copy of all original trials before starting any work.
    for name in NAMES:
        backup = BATCH / f'{name}.original.json'
        if not backup.exists():
            original = json.loads((OUTPUT / f'{name}.json').read_text())
            assert sorted(t['seed'] for t in original['trials']) == list(range(30))
            shutil.copy2(OUTPUT / f'{name}.json', backup)

    context = get_context('spawn')
    with ProcessPoolExecutor(10, mp_context=context,
                             initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for name in NAMES:
            original = json.loads((BATCH / f'{name}.original.json').read_text())
            spec = dict(name=original['method'], label=name,
                        factory=FixedWeightAgent if name == 'afmpc_no_adaptation' else LearnerAgent,
                        params=original['params'])
            runner = MountainCar3PeakRunner([spec], original['max_steps'], 30, 10,
                                            original['frozen_steps'], BATCH, seed_start=30)
            pending = [seed for seed in range(30, 60)
                       if not (BATCH / f'{name}.{seed}.json').exists()]
            print(f'{name}: running {len(pending)} new seeds', flush=True)
            futures = {pool.submit(runner.run_seed, spec, seed): seed for seed in pending}
            for future in as_completed(futures):
                seed = futures[future]
                trial = future.result()
                assert trial['seed'] == seed and trial['steps'] == original['max_steps']
                assert trial['frozen']['steps'] == original['frozen_steps']
                atomic_json(BATCH / f'{name}.{seed}.json', trial)
                print(f'{name}: saved seed {seed} ({trial["elapsed_seconds"]:.1f}s)', flush=True)
            trials = [json.loads((BATCH / f'{name}.{seed}.json').read_text())
                      for seed in range(30, 60)]
            addition = {**original, 'num_seeds': 30, 'seed_start': 30,
                        'created_at': datetime.now(ZoneInfo('America/New_York')).isoformat(),
                        'trials': trials}
            addition.pop('seed_batches', None)
            addition['stats'] = {'training': summarize_trials(trials),
                                 'frozen': summarize_trials([t['frozen'] for t in trials])}
            atomic_json(BATCH / f'{name}.json', addition)
            merged = append_trials(original, addition)
            assert merged['trials'][:30] == original['trials']
            assert [t['seed'] for t in merged['trials']] == list(range(60))
            atomic_json(OUTPUT / f'{name}.json', merged)
            print(f'{name}: merged 60 seeds; original 30 unchanged', flush=True)


if __name__ == '__main__':
    main()
