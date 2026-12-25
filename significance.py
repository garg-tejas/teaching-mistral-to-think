"""Interval estimates and significance tests for accuracy counts (stdlib only).

`python significance.py a.json b.json` compares two evaluate_saved.py reports
with an exact McNemar test, which uses the per-example pairing.
"""

import argparse
import json
from math import comb, erfc, sqrt
from pathlib import Path

Z95 = 1.959963984540054


def wilson(correct, total, z=Z95):
    """Wilson score interval for a proportion."""
    p = correct / total
    centre = p + z * z / (2 * total)
    margin = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return (centre - margin) / scale, (centre + margin) / scale


def difference(correct_a, correct_b, total_a, total_b):
    """B minus A for independent samples: Newcombe interval and pooled z-test."""
    a, b = correct_a / total_a, correct_b / total_b
    (low_a, high_a), (low_b, high_b) = wilson(correct_a, total_a), wilson(correct_b, total_b)
    pooled = (correct_a + correct_b) / (total_a + total_b)
    z = (b - a) / sqrt(pooled * (1 - pooled) * (1 / total_a + 1 / total_b))
    return {'difference': b - a,
            'low': b - a - sqrt((b - low_b) ** 2 + (high_a - a) ** 2),
            'high': b - a + sqrt((high_b - b) ** 2 + (a - low_a) ** 2),
            'z': z, 'p_value': erfc(abs(z) / sqrt(2))}


def mcnemar(only_a, only_b):
    """Two-sided exact McNemar p-value from the two discordant counts."""
    total, smaller = only_a + only_b, min(only_a, only_b)
    return min(1.0, 2 * sum(comb(total, k) for k in range(smaller + 1)) / 2 ** total)


def compare_reports(a, b):
    left = {row['id']: row['correct'] for row in a['per_example']}
    right = {row['id']: row['correct'] for row in b['per_example']}
    if a['provenance']['split_sha256'] != b['provenance']['split_sha256'] or left.keys() != right.keys():
        raise ValueError('Reports cover different examples')
    if (a['protocol'], a['tolerance']) != (b['protocol'], b['tolerance']):
        raise ValueError('Reports were scored under different rules')
    only_a = sum(left[i] and not right[i] for i in left)
    only_b = sum(right[i] and not left[i] for i in left)
    return {'count': len(left), 'accuracy_a': a['accuracy'], 'accuracy_b': b['accuracy'],
            'only_a_correct': only_a, 'only_b_correct': only_b, 'p_value': mcnemar(only_a, only_b)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report_a', type=Path)
    parser.add_argument('report_b', type=Path)
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding='utf-8')) for path in (args.report_a, args.report_b)]
    print(json.dumps(compare_reports(*reports), indent=2))


if __name__ == '__main__':
    main()
