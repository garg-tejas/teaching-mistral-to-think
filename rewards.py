"""GRPO reward functions.

`format_reward_func` and `correctness_reward_func` are the functions the recorded
run was trained with, copied from rl-gsm8k.ipynb (a test checks that they still
agree with the notebook). `exact_correctness_reward_func` is the replacement for
new runs: it uses the shared scorer, so "$1,200" earns credit against "1,200".
"""

import re

from gsm8k_scoring import score_answer

MAX_FORMAT_REWARD = 0.6
MAX_CORRECTNESS_REWARD = 1.5


def format_reward_func(completions, **kwargs):
    """0.3 for a <reasoning> pair plus 0.3 for an <answer> pair."""
    rewards = []
    for completion in completions:
        text = completion[0]['content']
        reward = 0.0
        if '<reasoning>' in text and '</reasoning>' in text:
            reward += 0.3
        if '<answer>' in text and '</answer>' in text:
            reward += 0.3
        rewards.append(reward)
    return rewards


def correctness_reward_func(prompts, completions, answer, **kwargs):
    """1.5 for the right number, 0.5 within 0.01, else 0.

    Known limitation, kept because the recorded run used it: the regex splits
    "28,800" into "28" and "800", so for a gold answer of 28,800 a completion
    that writes 28800 earns nothing.
    """
    rewards = []
    for completion, gold in zip(completions, answer):
        try:
            text = completion[0]['content'].split('<answer>')[-1].split('</answer>')[0]
            predicted = float(re.findall(r'-?\d+\.?\d*', text)[-1])
            expected = float(re.findall(r'-?\d+\.?\d*', gold)[-1])
        except (IndexError, ValueError):
            rewards.append(0.0)
            continue
        difference = abs(predicted - expected)
        rewards.append(1.5 if difference < 1e-5 else 0.5 if difference < 1e-2 else 0.0)
    return rewards


def exact_correctness_reward_func(prompts, completions, answer, **kwargs):
    """1.5 when the shared scorer accepts the completion, else 0."""
    return [MAX_CORRECTNESS_REWARD if score_answer(completion[0]['content'], gold)['correct'] else 0.0
            for completion, gold in zip(completions, answer)]
