"""Run the whole study. Safe to start again: finished stages are skipped.

    python passk/run.py --smoke    # a few minutes on a GPU, to see that it works
    python passk/run.py            # the full run
    python passk/run.py --part grpo    # one arm; the RL arms need the pool first
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from common import MODEL

HERE = Path(__file__).parent
FULL = {'pool': 3000, 'pool_samples': 8, 'steps': 600, 'batch': 2, 'accumulation': 12,
        'generations': 8, 'new_tokens': 1024, 'save_steps': 24,
        'eval': {'math500': (None, 64), 'gsm8k': (None, 8), 'gsmsym': (None, 8)}}
SMOKE = {'pool': 40, 'pool_samples': 8, 'steps': 8, 'batch': 2, 'accumulation': 12,
         'generations': 8, 'new_tokens': 1024, 'save_steps': 4,
         'eval': {'math500': (10, 8), 'gsm8k': (10, 4), 'gsmsym': (10, 4)}}


def stages(settings, out, model, backend):
    """(name, file that marks it done, command) for every stage, in order."""
    def sample(problems, samples, output, limit=None, adapter=None):
        command = ['sample.py', '--problems', problems, '--samples', samples, '--output', output,
                   '--model', model, '--backend', backend]
        if backend == 'hf':
            command += ['--max-new-tokens', settings['new_tokens']]
        if limit:
            command += ['--limit', limit]
        if adapter:
            command += ['--adapter', adapter]
        return command

    pool = out / 'pool.jsonl'
    yield 'sample pool', pool, sample('pool', settings['pool_samples'], pool, settings['pool'])
    for arm in ('grpo', 'gspo'):
        directory = out / arm
        yield f'train {arm}', directory / 'adapter' / 'adapter_config.json', [
            'train.py', '--arm', arm, '--pool-samples', pool, '--output', directory, '--model', model,
            '--max-steps', settings['steps'], '--batch', settings['batch'],
            '--accumulation', settings['accumulation'], '--generations', settings['generations'],
            '--max-new-tokens', settings['new_tokens'], '--save-steps', settings['save_steps'],
            '--backend', backend]
    for arm in ('base', 'grpo', 'gspo'):
        adapter = None if arm == 'base' else out / arm / 'adapter'
        for problems, (limit, samples) in settings['eval'].items():
            output = out / 'eval' / f'{arm}-{problems}.jsonl'
            yield f'eval {arm} {problems}', output, sample(problems, samples, output, limit, adapter)
    yield 'report', out / 'report.md', ['report.py', out]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--backend', choices=('vllm', 'hf'), default='vllm')
    parser.add_argument('--part', choices=('pool', 'base', 'grpo', 'gspo', 'report'), help='default: everything')
    parser.add_argument('--output', type=Path, help='default: runs/passk or runs/passk-smoke')
    args = parser.parse_args()
    out = args.output or Path('runs') / ('passk-smoke' if args.smoke else 'passk')

    for name, done, command in stages(SMOKE if args.smoke else FULL, out, args.model, args.backend):
        if args.part and args.part not in name.split():
            continue
        if done.exists():
            print(f'== {name}: already done')
            continue
        print(f'== {name}', flush=True)
        started = time.time()
        # A process per stage releases the GPU between vLLM and training.
        subprocess.run([sys.executable, str(HERE / command[0]), *map(str, command[1:])], check=True)
        print(f'== {name}: {(time.time() - started) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
