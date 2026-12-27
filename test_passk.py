import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).with_name('passk')))

import common
import report
import run
import train


class MetricTests(unittest.TestCase):
    def test_pass_at_k(self):
        self.assertEqual(common.pass_at_k(2, 8, 1), 0.25)
        self.assertAlmostEqual(common.pass_at_k(1, 4, 2), 0.5)
        self.assertEqual(common.pass_at_k(0, 8, 8), 0)
        self.assertEqual(common.pass_at_k(1, 8, 8), 1)
        with self.assertRaises(ValueError):
            common.pass_at_k(1, 8, 9)

    def test_bootstrap_interval_follows_the_sign_of_the_difference(self):
        low, high = common.bootstrap_difference([0, 0, 1, 0] * 10, [1, 0, 1, 1] * 10, rounds=500)
        self.assertGreater(low, 0)
        self.assertLessEqual(high, 1)

    def test_only_mixed_problems_are_trained_on(self):
        self.assertTrue(common.is_mixed({'correct': [True, False]}))
        self.assertFalse(common.is_mixed({'correct': [True, True]}))
        self.assertFalse(common.is_mixed({'correct': [False, False]}))

    def test_training_leaves_out_solved_and_overlong_problems(self):
        problems = [{'id': i, 'question': q} for i, q in (('a', 'short'), ('b', 'long ' * 600), ('c', 'short'))]
        samples = [{'id': 'a', 'correct': [True, False]}, {'id': 'b', 'correct': [True, False]},
                   {'id': 'c', 'correct': [True, True]}]
        with mock.patch.object(train, 'load_problems', return_value=problems), \
                mock.patch.object(train, 'read_jsonl', return_value=samples):
            rows = train.training_rows('pool.jsonl', lambda text: len(text.split()))
        self.assertEqual([row['id'] for row in rows], ['a'])

    def test_report_rejects_arms_sampled_on_different_problems(self):
        with self.assertRaises(ValueError):
            report.table({'base': [{'id': 'a', 'correct': [True]}],
                          'grpo': [{'id': 'b', 'correct': [True]}]})

    def test_report_groups_variants_of_one_template(self):
        rows = [{'correct': [c]} for c in (True, False, True, True)]
        self.assertEqual(report.scores(rows, 1, variants=2), [0.5, 1])
        with self.assertRaises(ValueError):
            report.scores(rows, 1, variants=3)

    def test_report_compares_the_arms_with_base_and_each_other(self):
        rows = {arm: [{'id': 'a', 'correct': [c]}] for arm, c in (('base', False), ('grpo', True), ('gspo', False))}
        self.assertEqual(report.table(rows).splitlines()[-1],
                         '| 1 | 0.0% | 100.0% | 0.0% | +100.0 (+100.0 to +100.0) | +0.0 (+0.0 to +0.0) | '
                         '-100.0 (-100.0 to -100.0) |')

    def test_equal_finishing_ignores_unfinished_answers(self):
        right, wrong, cut = r'\boxed{1}', r'\boxed{2}', 'and then'
        base = [{'completions': [right, wrong, cut, cut], 'correct': [True, False, False, False]}]
        new = [{'completions': [right, right, wrong, wrong], 'correct': [True, True, False, False]}]
        a, b = report.equal_finishing(base, new)
        self.assertAlmostEqual(a[0], 1)  # both of its two finished answers
        self.assertAlmostEqual(b[0], 5 / 6)  # two drawn from four, half of them right


class AnswerTests(unittest.TestCase):
    def test_first_boxed_answer_with_nested_braces(self):
        text = r'so \boxed{\frac{1}{2}} and later \boxed{7}'
        self.assertEqual(common.boxed(text), r'\frac{1}{2}')

    def test_missing_or_unclosed_box(self):
        self.assertIsNone(common.boxed('the answer is 7'))
        self.assertIsNone(common.boxed(r'\boxed{\frac{1}{2}'))

    @unittest.skipUnless(importlib.util.find_spec('math_verify'), 'needs math-verify')
    def test_equivalent_forms_count_as_correct(self):
        self.assertTrue(common.is_correct(r'\boxed{0.5}', r'\frac{1}{2}'))
        self.assertTrue(common.is_correct(r'\boxed{(3, \frac{\pi}{2})}', r'\left( 3, \frac{\pi}{2} \right)'))
        self.assertFalse(common.is_correct(r'\boxed{2}', r'\frac{1}{2}'))
        self.assertFalse(common.is_correct('0.5', r'\frac{1}{2}'))


class PipelineTests(unittest.TestCase):
    def test_stage_order_and_resume_markers(self):
        names = [name for name, _, _ in run.stages(run.SMOKE, Path('out'), 'm', 'vllm')]
        self.assertEqual(names[:3], ['sample pool', 'train grpo', 'train gspo'])
        self.assertEqual(names[-1], 'report')
        self.assertEqual(len(names), 3 + 3 * 3 + 1)

    def test_the_parts_cover_every_stage_once(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(run.subprocess, 'run') as started:
            def commands(*arguments):
                started.reset_mock()
                with mock.patch.object(sys, 'argv', ['run.py', '--output', directory, *arguments]), \
                        mock.patch('builtins.print'):
                    run.main()
                return [call.args[0] for call in started.call_args_list]
            split = [c for part in ('pool', 'base', 'grpo', 'gspo', 'report') for c in commands('--part', part)]
            self.assertEqual(len(split), 13)
            self.assertCountEqual(split, commands())

    def test_interrupted_write_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'out.jsonl'
            with self.assertRaises(TypeError):
                common.write_jsonl(target, [object()])
            self.assertFalse(target.exists())

    def test_unicode_line_separators_survive_a_round_trip(self):
        rows = [{'text': 'a\u2028b\x85c\nd'}, {'text': 'e'}]
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'out.jsonl'
            common.write_jsonl(target, rows)
            self.assertEqual(common.read_jsonl(target), rows)

    def test_resume_skips_a_partly_written_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIsNone(train.latest_checkpoint(root / 'missing'))
            for step in (8, 24, 48):
                (root / f'checkpoint-{step}').mkdir()
            for step in (8, 24):
                (root / f'checkpoint-{step}' / 'trainer_state.json').write_text('{}')
            self.assertEqual(train.latest_checkpoint(root), str(root / 'checkpoint-24'))
            self.assertFalse((root / 'checkpoint-48').exists())


if __name__ == '__main__':
    unittest.main()
