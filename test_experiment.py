"""Tests for rewards, splits, statistics and results derived from the notebooks."""

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import analyze_results
from evaluate_saved import build_report
from experiment import (GRPO_SYSTEM_PROMPT, SFT_SYSTEM_PROMPT, SPLITS_FILE, describe_splits,
                        render_prompt, render_sft_example, split_indices)
import generate_predictions
from generate_predictions import write_run
import rewards
from significance import compare_reports, difference, mcnemar, wilson

ROOT = Path(__file__).parent


def cell_source(notebook, marker):
    cells = json.loads((ROOT / notebook).read_text(encoding='utf-8'))['cells']
    return next(''.join(cell['source']) for cell in cells if marker in ''.join(cell['source']))


def completions(*texts):
    return [[{'role': 'assistant', 'content': text}] for text in texts]


class RewardTests(unittest.TestCase):
    CASES = [
        ('<reasoning>x</reasoning><answer>5</answer>', '#### 5'),
        ('<answer>5</answer>', '#### 5'),
        ('the total is 5', '#### 5'),
        ('<answer>5', '#### 5'),
        ('<answer>5.005</answer>', '#### 5'),
        ('<answer>six</answer>', '#### 6'),
        ('', '#### 6'),
        ('<answer>28800</answer>', '#### 28,800'),
        ('<answer>$28,800</answer>', '#### 28,800'),
        ('<answer>-3</answer>', '#### -3'),
    ]

    def test_recorded_rewards_match_the_notebook(self):
        notebook = {'re': re}
        exec(cell_source('rl-gsm8k.ipynb', 'def format_reward_func'), notebook)
        texts, golds = completions(*(c for c, _ in self.CASES)), [g for _, g in self.CASES]
        self.assertEqual(rewards.format_reward_func(texts), notebook['format_reward_func'](texts))
        self.assertEqual(rewards.correctness_reward_func(None, texts, golds),
                         notebook['correctness_reward_func'](None, texts, golds))

    def test_values(self):
        texts = completions('<reasoning>x</reasoning><answer>5</answer>', '<answer>5.005</answer>', 'no number')
        self.assertEqual(rewards.format_reward_func(texts), [0.6, 0.3, 0.0])
        self.assertEqual(rewards.correctness_reward_func(None, texts, ['#### 5'] * 3), [1.5, 0.5, 0.0])

    def test_thousands_separator_only_breaks_the_recorded_reward(self):
        texts = completions('<answer>28800</answer>')
        self.assertEqual(rewards.correctness_reward_func(None, texts, ['#### 28,800']), [0.0])
        self.assertEqual(rewards.exact_correctness_reward_func(None, texts, ['#### 28,800']), [1.5])


class InternalEvalTests(unittest.TestCase):
    """Why the recorded 45.40% internal GRPO score is not comparable with 58.00%."""

    def setUp(self):
        source = cell_source('rl-gsm8k.ipynb', 'def extract_answer_number')
        self.generate_source = source[source.index('def generate_batch'):source.index('def score_model')]
        namespace = {'re': re}
        exec(source[:source.index('def generate_batch')], namespace)
        self.extract = namespace['extract_answer_number']

    def test_echoed_prompt_makes_answer_tags_mandatory(self):
        echo = GRPO_SYSTEM_PROMPT + '\nUser: What is 8 + 8?\n'
        self.assertEqual(self.extract('The total is 16'), 16)
        self.assertIsNone(self.extract(echo + 'The total is 16'))
        self.assertIsNone(self.extract(echo + '#### 16'))
        self.assertEqual(self.extract(echo + '<answer>16</answer>'), 16)

    def test_prompt_skipped_the_chat_template(self):
        self.assertIn('User: {q}', self.generate_source)
        self.assertNotIn('apply_chat_template', self.generate_source)


class ExperimentTests(unittest.TestCase):
    def test_prompts_match_the_notebooks(self):
        namespace = {}
        exec(cell_source('eval-gsm8k.ipynb', 'RL_SYSTEM_PROMPT = '), namespace)
        self.assertEqual(namespace['SFT_SYSTEM_PROMPT'], SFT_SYSTEM_PROMPT)
        self.assertEqual(namespace['RL_SYSTEM_PROMPT'], GRPO_SYSTEM_PROMPT)

    def test_training_example_extends_the_inference_prompt(self):
        prompt = render_prompt('Q?', 'sft')
        self.assertEqual(prompt, f'[INST] {SFT_SYSTEM_PROMPT}\n\nQ?[/INST]')
        self.assertEqual(render_sft_example('Q?', '#### 1'), prompt + ' #### 1</s>')

    def test_recorded_sft_text_lacks_the_system_prompt(self):
        shown = next(text for text, _ in analyze_results.outputs('sft-gsm8k.ipynb') if 'Example formatted text' in text)
        self.assertIn('<s>[INST] The number of math problems', shown)
        self.assertNotIn('math reasoning tutor', shown)

    def test_splits_are_disjoint(self):
        rows = [i for indices in split_indices().values() for i in indices]
        self.assertEqual(len(rows), 7400)
        self.assertEqual(len(set(rows)), 7400)
        recorded = json.loads(SPLITS_FILE.read_text(encoding='utf-8'))
        self.assertEqual({k: v['count'] for k, v in recorded['splits'].items()},
                         {'eval': 500, 'sft': 4000, 'rl': 2900, 'test': 1319})
        self.assertEqual(set(recorded['overlap'].values()), {0})

    def test_recorded_splits_match_questions_shown_in_the_notebooks(self):
        splits = json.loads(SPLITS_FILE.read_text(encoding='utf-8'))['splits']
        for notebook, name in (('sft-gsm8k.ipynb', 'sft'), ('rl-gsm8k.ipynb', 'rl'), ('rl-gsm8k.ipynb', 'eval')):
            with self.subTest(split=name):
                text = ''.join(text for text, _ in analyze_results.outputs(notebook))
                self.assertIn(splits[name]['first_question'], text)

    def test_overlap_ignores_case_and_punctuation(self):
        self.assertEqual(describe_splits({'a': ['Two, plus two?'], 'b': ['two plus TWO']})['overlap'], {'a/b': 1})


class StatisticsTests(unittest.TestCase):
    def test_wilson(self):
        low, high = wilson(5, 10)
        self.assertAlmostEqual(low, 0.2366, places=4)
        self.assertAlmostEqual(high, 0.7634, places=4)

    def test_difference(self):
        self.assertAlmostEqual(difference(50, 50, 100, 100)['p_value'], 1)
        # Newcombe (1998), example a: 56/70 - 48/80 has 95% interval 0.0524 to 0.3339.
        result = difference(48, 56, 80, 70)
        self.assertAlmostEqual(result['low'], 0.0524, places=4)
        self.assertAlmostEqual(result['high'], 0.3339, places=4)

    def test_mcnemar(self):
        self.assertEqual(mcnemar(0, 0), 1)
        self.assertEqual(mcnemar(3, 3), 1)
        self.assertEqual(mcnemar(0, 5), 0.0625)


class ResultTests(unittest.TestCase):
    def test_results_match_the_notebooks(self):
        subprocess.run([sys.executable, str(ROOT / 'analyze_results.py'), '--check'], check=True, capture_output=True)

    def test_reported_accuracies_identify_exact_counts(self):
        self.assertEqual([analyze_results.count_from_percent(p, 1319) for p in ('41.17', '44.50', '52.46')],
                         [543, 587, 692])
        with self.assertRaises(ValueError):
            analyze_results.count_from_percent('41.20', 1319)

    def test_generated_run_scores_and_compares(self):
        golds = ['#### 1,200', '#### 2', '#### 3']
        reports = []
        with tempfile.TemporaryDirectory() as root:
            for name, texts in (('a', ['1200', None, '4']), ('b', ['$1,200', '2', '3'])):
                output = Path(root) / name
                write_run(output, golds, texts, 'grpo', 'fixture', 'fixture-v1', None, 'fixture-v1')
                reports.append(build_report((output / 'predictions.jsonl').read_bytes(),
                                            (output / 'run.json').read_bytes()))
            with self.assertRaises(FileExistsError):
                write_run(output, golds, texts, 'grpo', 'fixture', 'fixture-v1', None, 'fixture-v1')
        self.assertEqual([r['correct'] for r in reports], [1, 3])
        result = compare_reports(*reports)
        self.assertEqual((result['only_a_correct'], result['only_b_correct'], result['p_value']), (0, 2, 0.5))
        for key, value in (('protocol', 'other'), ('tolerance', '1')):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'different rules'):
                compare_reports(reports[0], {**reports[1], key: value})

    def test_unicode_line_separators_survive_scoring(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / 'run'
            write_run(output, ['#### 2'], ['one\u2028two\x85 2'], 'grpo', 'fixture', 'fixture-v1', None, 'fixture-v1')
            report = build_report((output / 'predictions.jsonl').read_bytes(), (output / 'run.json').read_bytes())
        self.assertEqual((report['count'], report['correct']), (1, 1))

    def test_recorded_revisions_are_the_ones_loaded(self):
        vllm, datasets = MagicMock(), MagicMock()
        vllm.LLM.return_value.generate.return_value = [SimpleNamespace(outputs=[SimpleNamespace(text='2')])]
        test = {'question': ['Q?'], 'answer': ['#### 2']}
        datasets.load_dataset.return_value = {'train': MagicMock(), 'test': test}
        modules = {'vllm': vllm, 'vllm.lora': vllm.lora, 'vllm.lora.request': vllm.lora.request, 'datasets': datasets}
        with tempfile.TemporaryDirectory() as root, patch.dict(sys.modules, modules):
            for model, loaded in (('org/model', 'MODEL'), (root, None)):
                output = Path(root) / f'run-{loaded}'
                argv = ['generate_predictions.py', '--model', model, '--model-revision', 'MODEL',
                        '--dataset-revision', 'DATA', '--prompt', 'sft', '--output', str(output)]
                with self.subTest(model=model), patch.object(sys, 'argv', argv):
                    generate_predictions.main()
                    metadata = json.loads((output / 'run.json').read_text(encoding='utf-8'))
                    self.assertEqual((metadata['model_revision'], metadata['dataset_revision']), ('MODEL', 'DATA'))
                    self.assertEqual(datasets.load_dataset.call_args.kwargs['revision'], 'DATA')
                    self.assertEqual(vllm.LLM.call_args.kwargs['revision'], loaded)
                    self.assertEqual(vllm.LLM.call_args.kwargs['tokenizer_revision'], loaded)


if __name__ == '__main__':
    unittest.main()
