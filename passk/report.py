"""pass@k for base, GRPO and GSPO, with paired bootstrap intervals for their differences."""

import argparse
from pathlib import Path

from common import bootstrap_difference, pass_at_k, read_jsonl

ARMS = ('base', 'grpo', 'gspo')
PAIRS = (('grpo', 'base'), ('gspo', 'base'), ('gspo', 'grpo'))
# GSM-Symbolic lists five variants of each template in a row; they are not independent problems.
VARIANTS = {'gsmsym': 5}


def scores(rows, k, variants=1):
    """pass@k per problem, averaged over each run of `variants` rows."""
    each = [pass_at_k(sum(r['correct']), len(r['correct']), k) for r in rows]
    if len(each) % variants:
        raise ValueError(f'{len(each)} rows do not divide into groups of {variants}')
    return [sum(each[i:i + variants]) / variants for i in range(0, len(each), variants)]


def table(by_arm, variants=1):
    """Markdown table for one test set; `by_arm` maps arm name to sampled rows."""
    ids = [r['id'] for r in by_arm['base']]
    for arm, rows in by_arm.items():
        if [r['id'] for r in rows] != ids:
            raise ValueError(f'{arm} was sampled on different problems than base')
    samples = min(len(r['correct']) for rows in by_arm.values() for r in rows)
    pairs = [(a, b) for a, b in PAIRS if a in by_arm and b in by_arm]
    lines = ['| ' + ' | '.join(['k', *by_arm, *(f'{a} - {b} (95% CI)' for a, b in pairs)]) + ' |',
             '|---' * (1 + len(by_arm) + len(pairs)) + '|']
    for k in (1 << p for p in range(samples.bit_length())):
        means = {arm: scores(rows, k, variants) for arm, rows in by_arm.items()}
        cells = [str(k), *(f'{sum(m) / len(m):.1%}' for m in means.values())]
        for a, b in pairs:
            low, high = bootstrap_difference(means[b], means[a])
            difference = (sum(means[a]) - sum(means[b])) / len(means[a])
            cells.append(f'{100 * difference:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})')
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
        sections.append(f'### {name} ({len(by_arm["base"])} problems)\n\n'
                        f'{table(by_arm, VARIANTS.get(name, 1))}\n')
    text = '\n'.join(sections)
    (args.run / 'report.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
