"""Data, prompt, scorer and metrics shared by every stage of the pass@k study."""

import json
import random
from math import comb
from pathlib import Path

MODEL = 'Qwen/Qwen3-0.6B-Base'
SEED = 42
MAX_NEW_TOKENS = 1024
MATH_SUBJECTS = ('algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra',
                 'number_theory', 'prealgebra', 'precalculus')


def prompt(question):
    """Plain text on purpose: this base model derails under its chat template."""
    return f'{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n'


def boxed(text):
    """Contents of the first complete \\boxed{...}, or None.

    The first one, because a base model can ramble past its answer.
    """
    start = text.find('\\boxed{')
    if start < 0:
        return None
    begin, depth = start + len('\\boxed{'), 1
    for i in range(begin, len(text)):
        depth += {'{': 1, '}': -1}.get(text[i], 0)
        if depth == 0:
            return text[begin:i]
    return None


def is_correct(completion, gold):
    from math_verify import parse, verify
    answer = boxed(completion)
    if answer is None:
        return False
    return bool(verify(parse(f'$\\boxed{{{gold}}}$'), parse(f'$\\boxed{{{answer}}}$')))


def _rows(name, pairs):
    return [{'id': f'{name}-{i}', 'question': q, 'gold': g} for i, (q, g) in enumerate(pairs)]


def load_problems(name, limit=None):
    """`pool` is MATH train (for RL); `math500`, `gsm8k` and `gsmsym` are test sets."""
    from datasets import load_dataset
    if name == 'pool':
        pairs = []
        for subject in MATH_SUBJECTS:
            for row in load_dataset('EleutherAI/hendrycks_math', subject, split='train'):
                gold = boxed(row['solution'])
                if gold is not None:
                    pairs.append((row['problem'], gold))
        random.Random(SEED).shuffle(pairs)
    elif name == 'math500':
        rows = load_dataset('HuggingFaceH4/MATH-500', split='test')
        pairs = [(r['problem'], r['answer']) for r in rows]
    elif name in ('gsm8k', 'gsmsym'):
        if name == 'gsm8k':
            rows = load_dataset('openai/gsm8k', 'main', split='test')
        else:  # five reworded instances of each of the 100 templates
            rows = load_dataset('apple/GSM-Symbolic', 'main', split='test')
            rows = rows.filter(lambda r: r['instance'] < 5)
        pairs = [(r['question'], r['answer'].split('####')[-1].strip().replace(',', '')) for r in rows]
    else:
        raise ValueError(f'unknown problem set: {name}')
    return _rows(name, pairs[:limit])


def pass_at_k(correct, samples, k):
    """Unbiased chance that at least one of k samples is right, given `correct` of `samples`."""
    if not 0 < k <= samples:
        raise ValueError('k must be between 1 and the number of samples')
    return 1 - comb(samples - correct, k) / comb(samples, k)


def bootstrap_difference(a, b, rounds=10000, seed=SEED):
    """95% interval for mean(b - a), resampling problems (a and b are paired)."""
    if len(a) != len(b) or not a:
        raise ValueError('need two equally long, non-empty score lists')
    diffs = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def is_mixed(row):
    """GRPO gets no gradient from a group that always passes or always fails."""
    return 0 < sum(row['correct']) < len(row['correct'])


def read_jsonl(path):
    # Not splitlines(): it also breaks on U+2028 and U+0085, which completions may contain.
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').split('\n') if line]


def write_jsonl(path, rows):
    """Write through a temporary file, so an interrupted stage is never taken as done."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.partial')
    partial.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    partial.replace(path)
