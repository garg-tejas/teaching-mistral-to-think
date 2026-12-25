"""Prompts, data splits and anchors shared by every stage of the experiment.

`python experiment.py` rebuilds the splits from Hugging Face and checks them
against results/splits.json (needs `datasets`; no GPU).
"""

import hashlib
import json
from pathlib import Path
import re
import sys

BASE_MODEL = 'unsloth/mistral-7b-instruct-v0.3'
SEED = 42
EVAL_SIZE, SFT_SIZE, RL_SIZE = 500, 4000, 2900
SPLITS_FILE = Path(__file__).with_name('results') / 'splits.json'

SFT_SYSTEM_PROMPT = (
    'You are a math reasoning tutor. '
    'Solve the problem and give the final numeric answer after ####.'
)
GRPO_SYSTEM_PROMPT = """Respond in the following format:
<reasoning>
...
</reasoning>
<answer>
...
</answer>"""
PROMPTS = {'sft': SFT_SYSTEM_PROMPT, 'grpo': GRPO_SYSTEM_PROMPT}


def user_turn(question, style):
    """Instruction and question in one user turn.

    Mistral v0.3's chat template only emits a system message when the *last*
    message is from the user, so it silently drops it from SFT transcripts that
    end with an assistant turn. Folding it into the user turn keeps the training
    and inference prompts identical.
    """
    return f'{PROMPTS[style]}\n\n{question}'


def render_prompt(question, style):
    """Mistral v0.3 prompt text, without <s>: the tokenizer adds that itself."""
    return f'[INST] {user_turn(question, style)}[/INST]'


def render_sft_example(question, answer, eos='</s>'):
    return f'{render_prompt(question, "sft")} {answer}{eos}'


def split_indices():
    """Positions in the seed-42 shuffle of the GSM8K train split."""
    sft_end = EVAL_SIZE + SFT_SIZE
    return {'eval': range(EVAL_SIZE), 'sft': range(EVAL_SIZE, sft_end),
            'rl': range(sft_end, sft_end + RL_SIZE)}


def load_splits(revision=None):
    from datasets import load_dataset
    gsm = load_dataset('openai/gsm8k', 'main', revision=revision)
    train = gsm['train'].shuffle(seed=SEED)
    splits = {name: train.select(rows) for name, rows in split_indices().items()}
    return {**splits, 'test': gsm['test']}


def normalise(question):
    return re.sub(r'\W+', ' ', question.lower()).strip()


def describe_splits(questions):
    """Size, first question and ordered digest per split, plus pairwise overlap."""
    keys = {name: {normalise(q) for q in rows} for name, rows in questions.items()}
    names = list(questions)
    return {
        'splits': {name: {
            'count': len(rows), 'unique': len(keys[name]), 'first_question': rows[0],
            'questions_sha256': hashlib.sha256('\n'.join(rows).encode('utf-8')).hexdigest(),
        } for name, rows in questions.items()},
        'overlap': {f'{a}/{b}': len(keys[a] & keys[b])
                    for i, a in enumerate(names) for b in names[i + 1:]},
    }


def main():
    found = describe_splits({name: list(rows['question']) for name, rows in load_splits().items()})
    if not SPLITS_FILE.exists():
        SPLITS_FILE.write_text(json.dumps(found, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'Wrote {SPLITS_FILE}')
    elif found != json.loads(SPLITS_FILE.read_text(encoding='utf-8')):
        sys.exit('Rebuilt splits differ from results/splits.json')
    for name, info in found['splits'].items():
        print(f"{name:5} {info['count']:5} questions, {info['unique']} unique")
    print('overlap:', found['overlap'])


if __name__ == '__main__':
    main()
