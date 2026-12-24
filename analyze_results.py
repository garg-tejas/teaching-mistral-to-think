"""Rebuild results/ from the outputs stored in the notebooks (stdlib only).

    python analyze_results.py          # write results/
    python analyze_results.py --check  # fail if results/ is out of date
"""

import argparse
import csv
import io
import json
from math import fsum
from pathlib import Path
import re
import sys

from rewards import MAX_CORRECTNESS_REWARD, MAX_FORMAT_REWARD
from significance import difference, wilson

ROOT = Path(__file__).parent
RESULTS = ROOT / 'results'
WINDOW = 20  # logged points; one point is 5 optimizer steps


def outputs(notebook):
    cells = json.loads((ROOT / notebook).read_text(encoding='utf-8'))['cells']
    for cell in cells:
        for output in cell.get('outputs', []):
            yield ''.join(output.get('text', [])), ''.join(output.get('data', {}).get('text/html', []))


def printed(notebook, pattern):
    """The single value a notebook printed for `pattern`."""
    found = {m for text, _ in outputs(notebook) for m in re.findall(pattern, text)}
    if len(found) != 1:
        raise ValueError(f'{notebook}: expected one match for {pattern!r}, found {sorted(found)}')
    return found.pop()


def training_table(notebook):
    """The Trainer progress table, as (header, rows of strings)."""
    for _, html in outputs(notebook):
        if '<th>Training Loss</th>' in html:
            rows = [re.findall(r'<td>(.*?)</td>', row, re.S) for row in re.findall(r'<tr>(.*?)</tr>', html, re.S)]
            return re.findall(r'<th>(.*?)</th>', html), [row for row in rows if row]
    raise ValueError(f'{notebook}: no training table')


def count_from_percent(percent, total):
    """Correct count behind a printed percentage; fails if it is ambiguous."""
    matches = [k for k in range(total + 1) if f'{100 * k / total:.2f}' == percent]
    if len(matches) != 1:
        raise ValueError(f'{percent}% of {total} does not identify one count')
    return matches[0]


def accuracy(percent, total):
    correct = count_from_percent(percent, total)
    low, high = wilson(correct, total)
    return {'correct': correct, 'total': total, 'reported_percent': percent,
            'ci95_percent': [round(100 * low, 2), round(100 * high, 2)]}


def compare(a, b):
    result = difference(a['correct'], b['correct'], a['total'], b['total'])
    return {'points': round(100 * result['difference'], 2),
            'ci95_points': [round(100 * result['low'], 2), round(100 * result['high'], 2)],
            'p_value': float(f"{result['p_value']:.2g}")}


def mean(values):
    return fsum(values) / len(values)  # sum() rounds differently before Python 3.12


def summarise(grpo):
    total = int(printed('eval-gsm8k.ipynb', r'Total test examples: (\d+)'))
    test = {label: accuracy(printed('eval-gsm8k.ipynb', rf'{name} accuracy: +([\d.]+)%'), total)
            for label, name in (('zero_shot', 'Base'), ('sft', 'SFT'), ('grpo', 'RL'))}
    internal = {
        'zero_shot': printed('sft-gsm8k.ipynb', r'Zero-shot accuracy \(n=500\): ([\d.]+)'),
        'sft': printed('sft-gsm8k.ipynb', r'SFT accuracy \(n=500\): ([\d.]+)')}
    internal = {name: accuracy(f'{100 * float(value):.2f}', 500) for name, value in internal.items()}
    internal['grpo'] = accuracy(printed('rl-gsm8k.ipynb', r'RL Model Accuracy: ([\d.]+)%'), 500)
    header, rows = grpo
    column = {name: [float(row[i]) for row in rows] for i, name in enumerate(header) if 'sampling' not in name}
    windows = {}
    for name, part in (('first_200_steps', slice(None, 40)), ('last_200_steps', slice(-40, None))):
        windows[name] = {
            'correctness_reward_percent_of_max':
                round(100 * mean(column['rewards / correctness_reward_func / mean'][part]) / MAX_CORRECTNESS_REWARD, 1),
            'format_reward_percent_of_max':
                round(100 * mean(column['rewards / format_reward_func / mean'][part]) / MAX_FORMAT_REWARD, 1),
            'mean_completion_tokens': round(mean(column['completions / mean_length'][part]), 1)}
    return {
        'source': 'Derived from stored notebook outputs by analyze_results.py; nothing was re-run.',
        'gsm8k_test': test,
        'gsm8k_test_differences': {
            'note': 'Tests treat the runs as independent samples: per-example predictions were not kept.',
            'sft_minus_zero_shot': compare(test['zero_shot'], test['sft']),
            'grpo_minus_sft': compare(test['sft'], test['grpo']),
            'grpo_minus_zero_shot': compare(test['zero_shot'], test['grpo'])},
        'internal_eval': internal,
        'grpo_training': windows}


def to_csv(header, rows):
    keep = [i for i, name in enumerate(header) if 'sampling' not in name]  # empty in this run
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator='\n')
    writer.writerow([header[i].replace(' / ', '/').lower().replace(' ', '_') for i in keep])
    writer.writerows([row[i] for i in keep] for row in rows)
    return buffer.getvalue()


def reward_chart(header, rows):
    """Two stacked panels: correctness and format reward as a share of the maximum."""
    ink, muted, grid = '#191919', '#666666', '#e4e4e4'
    left, right, height = 60, 700, 150
    steps = [int(row[0]) for row in rows]
    x = lambda step: left + (right - left) * step / 800
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 490" font-family="system-ui, sans-serif" role="img">',
             '<title>GRPO training rewards over 800 steps</title>',
             '<rect width="780" height="490" fill="#ffffff"/>',
             f'<text x="{left}" y="28" font-size="17" font-weight="600" fill="{ink}">GRPO training reward, share of maximum</text>',
             f'<text x="{left}" y="48" font-size="12" fill="{muted}">Bold line: trailing 100-step mean. '
             'Thin line: each logged 5-step window (40 completions).</text>']
    panels = (('Correct answer', 'rewards / correctness_reward_func / mean', MAX_CORRECTNESS_REWARD, '#257de0', 88),
              ('XML format', 'rewards / format_reward_func / mean', MAX_FORMAT_REWARD, '#f47230', 288))
    for title, name, maximum, colour, top in panels:
        y = lambda share, top=top: top + height * (1 - share)
        share = [float(row[header.index(name)]) / maximum for row in rows]
        smooth = [mean(share[max(0, i - WINDOW + 1):i + 1]) for i in range(len(share))]
        parts.append(f'<text x="{left}" y="{top - 10}" font-size="13" font-weight="600" fill="{ink}">{title}</text>')
        for tick in (0, 0.5, 1):
            parts.append(f'<line x1="{left}" x2="{right}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="{grid}"/>'
                         f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" font-size="11" text-anchor="end" fill="{muted}">{tick:.0%}</text>')
        for values, first, style in ((share, 0, 'stroke-width="1" stroke-opacity="0.3"'),
                                     (smooth, WINDOW - 1, 'stroke-width="2.5"')):
            points = ' '.join(f'{x(s):.1f},{y(v):.1f}' for s, v in list(zip(steps, values))[first:])
            parts.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-linejoin="round" {style}/>')
        parts.append(f'<circle cx="{x(800):.1f}" cy="{y(smooth[-1]):.1f}" r="4" fill="{colour}"/>'
                     f'<text x="{x(800) + 10:.1f}" y="{y(smooth[-1]) + 4:.1f}" font-size="12" fill="{ink}">{smooth[-1]:.0%}</text>')
    for tick in range(0, 801, 200):
        parts.append(f'<text x="{x(tick):.1f}" y="458" font-size="11" text-anchor="middle" fill="{muted}">{tick}</text>')
    parts.append(f'<text x="{(left + right) / 2}" y="478" font-size="12" text-anchor="middle" fill="{muted}">Training step</text></svg>')
    return '\n'.join(parts) + '\n'


def build():
    grpo, sft = training_table('rl-gsm8k.ipynb'), training_table('sft-gsm8k.ipynb')
    return {'summary.json': json.dumps(summarise(grpo), indent=2) + '\n',
            'grpo_training_log.csv': to_csv(*grpo),
            'sft_training_log.csv': to_csv(*sft),
            'grpo_rewards.svg': reward_chart(*grpo)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='compare with results/ instead of writing')
    args = parser.parse_args()
    files = build()
    if args.check:
        stale = [name for name, text in files.items()
                 if not (RESULTS / name).exists() or (RESULTS / name).read_text(encoding='utf-8') != text]
        if stale:
            sys.exit(f'Out of date: {", ".join(stale)}. Run python analyze_results.py')
        print('results/ matches the notebooks')
        return
    RESULTS.mkdir(exist_ok=True)
    for name, text in files.items():
        (RESULTS / name).write_text(text, encoding='utf-8')
        print(f'Wrote results/{name}')


if __name__ == '__main__':
    main()
