"""pass@k for base, GRPO and GSPO, with paired bootstrap intervals against the base model."""

import argparse
from pathlib import Path

from common import bootstrap_difference, pass_at_k, read_jsonl

ARMS = ('base', 'grpo', 'gspo')


def scores(rows, k):
    return [pass_at_k(sum(r['correct']), len(r['correct']), k) for r in rows]


def table(by_arm):
    """Markdown table for one test set; `by_arm` maps arm name to sampled rows."""
    ids = [r['id'] for r in by_arm['base']]
    for arm, rows in by_arm.items():
        if [r['id'] for r in rows] != ids:
            raise ValueError(f'{arm} was sampled on different problems than base')
    samples = min(len(r['correct']) for rows in by_arm.values() for r in rows)
    arms = [a for a in by_arm if a != 'base']
    lines = ['| k | base | ' + ' | '.join(f'{a} | {a} - base (95% CI)' for a in arms) + ' |',
             '|---' * (2 + 2 * len(arms)) + '|']
    for k in (1 << p for p in range(samples.bit_length())):
        base = scores(by_arm['base'], k)
        cells = [str(k), f'{sum(base) / len(base):.1%}']
        for arm in arms:
            new = scores(by_arm[arm], k)
            low, high = bootstrap_difference(base, new)
            cells += [f'{sum(new) / len(new):.1%}', f'{100 * low:+.1f} to {100 * high:+.1f}']
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='run directory written by run.py')
    args = parser.parse_args()

    sections = []
    for name in ('math500', 'gsm8k', 'gsmsym'):
        files = {arm: args.run / 'eval' / f'{arm}-{name}.jsonl' for arm in ARMS}
        missing = [str(p) for p in files.values() if not p.exists()]
        if missing:
            raise SystemExit(f'Missing samples: {", ".join(missing)}')
        by_arm = {arm: read_jsonl(path) for arm, path in files.items()}
        sections.append(f'### {name} ({len(by_arm["base"])} problems)\n\n{table(by_arm)}\n')
    text = '\n'.join(sections)
    (args.run / 'report.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
