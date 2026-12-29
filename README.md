# Does RL let a small model solve new problems, or just solve the same ones more often?

**Mostly the same ones, more often.** On Qwen3-0.6B, GRPO raised MATH-500 accuracy on a single try from
27.6% to 46.4%. The share of problems solved within 64 tries rose far less, and by an amount that
depends on how long answers may be: from 81.0% to 88.0% with 1,024 tokens, and from 86.2% to 89.4%
with 2,048. Part of even that small gain comes from finishing more answers. GSPO shows the same pattern
and ended close to GRPO, slightly behind it on a single try.

Write-up: [Does RL teach new problems, or find known answers more often?](https://www.tejasgarg.in/work/mistral-grpo/)

This repository holds two studies:

- **GRPO and GSPO on Qwen3-0.6B, measured with pass@k** ([`passk/`](passk)): the main study, described first.
- **GRPO on Mistral-7B with GSM8K** (the notebooks): the [earlier attempt](#earlier-study-teaching-mistral-7b-to-think) that the repository is named after.

## Setup

| | |
| --- | --- |
| Model | `Qwen/Qwen3-0.6B-Base`, no supervised stage |
| Arms | untrained base, GRPO (clips each token's ratio), GSPO (clips each completion's ratio) |
| Training data | 1,667 MATH train problems the base model solves in some of 8 attempts, but not all; prompts up to 512 tokens |
| Training | 600 updates per arm, rank-64 LoRA, same seed and settings except the clipping |
| Test sets | MATH-500 (500 problems, 64 samples each), GSM8K (1,319 × 8), reworded GSM-Symbolic problems (500 × 8) |
| Metric | pass@k: the chance that at least one of k samples is right |
| Compute | 10.6 hours on one A10G for all three arms, 2.8 of them for each training run; 5.0 more for the three runs with longer answers below |

## Results

Differences are in percentage points, with 95% paired bootstrap intervals over problems (over the 100
templates for GSM-Symbolic, which has five variants of each).

| Test set | k | Base | GRPO | GSPO | GRPO − base | GSPO − base | GSPO − GRPO |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MATH-500 | 1 | 27.6% | 46.4% | 44.5% | +18.8 (17.3 to 20.2) | +16.9 (15.6 to 18.3) | −1.8 (−2.5 to −1.1) |
| MATH-500 | 8 | 59.2% | 72.9% | 71.4% | +13.7 (11.8 to 15.5) | +12.2 (10.5 to 13.9) | −1.5 (−2.6 to −0.4) |
| MATH-500 | 64 | 81.0% | 88.0% | 87.8% | +7.0 (4.2 to 9.8) | +6.8 (4.0 to 9.6) | −0.2 (−2.6 to 2.2) |
| GSM8K | 1 | 47.8% | 63.5% | 61.5% | +15.7 (14.6 to 16.9) | +13.7 (12.6 to 14.9) | −2.0 (−3.0 to −1.1) |
| GSM8K | 8 | 85.6% | 88.2% | 88.2% | +2.7 (0.8 to 4.5) | +2.7 (0.9 to 4.4) | 0.0 (−1.6 to 1.6) |
| GSM-Symbolic | 1 | 39.1% | 57.9% | 54.5% | +18.7 (16.0 to 21.4) | +15.4 (12.8 to 17.9) | −3.3 (−5.2 to −1.5) |
| GSM-Symbolic | 8 | 79.6% | 88.8% | 85.2% | +9.2 (5.4 to 13.2) | +5.6 (1.6 to 9.6) | −3.6 (−7.4 to −0.2) |

- **No narrowing within the samples taken (64 on MATH-500, 8 on the GSM sets).**
  [Yue et al. (2025)](https://arxiv.org/abs/2504.13837) report that RL raises pass@1 while lowering
  pass@k at large k. Here, at the same 1,024-token limit, the gain shrinks as k grows but stays above
  zero on all three sets. The curves could still cross at larger k.
- **Part of the gain is finishing the answer.** On MATH-500, 71% of base completions reach a
  `\boxed{}` answer within the 1,024-token limit, against 92% for GRPO and 89% for GSPO. Among those
  that do, accuracy still rises from 39% to 50% for both. The next section measures how much this
  matters.
- **GSPO did not beat GRPO.** It is 2 to 3 points behind on a single try on all three sets. Its clipping
  range was not tuned.
- **It carries over from competition maths to word problems.** Training used MATH only, and both GSM
  sets improved.

### Better reasoning, or just finishing?

Two checks on MATH-500 reduce the trained models' advantage in finishing answers. The first doubles the
limit to 2,048 new tokens, so that 84% of base completions, 99% of GRPO's and 98% of GSPO's finish:

| k | Base | GRPO | GSPO | GRPO − base | GSPO − base | GSPO − GRPO |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 30.1% | 47.1% | 45.4% | +17.1 (15.8 to 18.4) | +15.3 (14.1 to 16.6) | −1.7 (−2.4 to −1.1) |
| 8 | 63.5% | 74.4% | 73.1% | +10.8 (9.3 to 12.4) | +9.5 (8.1 to 11.0) | −1.3 (−2.3 to −0.3) |
| 32 | 79.7% | 86.1% | 85.4% | +6.4 (4.5 to 8.4) | +5.8 (4.0 to 7.6) | −0.6 (−2.1 to 0.8) |
| 64 | 86.2% | 89.4% | 90.2% | +3.2 (0.8 to 5.8) | +4.0 (1.6 to 6.4) | +0.8 (−1.2 to 2.8) |

The second also draws the same number of finished answers per problem from both models, and compares
the share of problems solved at least once:

| Gain over base | 1,024 tokens | 2,048 tokens |
| --- | --- | --- |
| GRPO | +4.2 (1.6 to 6.8) | +1.4 (−0.8 to 3.7) |
| GSPO | +4.2 (1.6 to 6.7) | +1.2 (−0.9 to 3.4) |

So the gain in reliability is large and holds up at the longer limit. The gain in problems solved at all
is small, and once finishing is taken out at that limit it cannot be told apart from zero. Neither check
shows RL narrowing what the model can solve. GRPO's small single-try lead over GSPO also stays at the
longer limit, where both finish nearly every answer.

The intervals cover the choice of problems, not the randomness of training: each arm is one run with
one seed on one small model, so the small GRPO–GSPO gaps may not repeat. Whether the test problems
appeared in Qwen's pretraining data is unknown.

TRL 1.6.0 merges and unmerges the LoRA in place at every vLLM sync, which makes the frozen base
weights drift ([huggingface/trl#7423](https://github.com/huggingface/trl/issues/7423), fixed in
1.19.0). This study loads the adapter into vLLM directly instead, so the base weights never change.

## Run it

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements/passk.txt
python passk/run.py --smoke   # short check that every stage works on your GPU
python passk/run.py           # full run; start it again after an interruption to resume
```

Results are written to `runs/passk/report.md`. The runs with longer answers are separate:

```bash
python passk/sample.py --problems math500 --samples 64 --max-new-tokens 2048 \
    --output runs/passk/long/base-math500.jsonl
python passk/sample.py --problems math500 --samples 64 --max-new-tokens 2048 \
    --adapter runs/passk/grpo/adapter --output runs/passk/long/grpo-math500.jsonl
python passk/sample.py --problems math500 --samples 64 --max-new-tokens 2048 \
    --adapter runs/passk/gspo/adapter --output runs/passk/long/gspo-math500.jsonl
```

## On Modal

[`modal_app.py`](modal_app.py) runs each arm on its own A10G, up to three at once. The base model's
evaluation starts straight away, alongside the pool sampling; GRPO and GSPO start when the pool is
ready. Results, checkpoints and the Hugging Face cache are kept on Modal Volumes. A call that loses
its container or reaches Modal's 24-hour limit is retried up to three times and resumes from the
volume. An error in the study itself is not retried; `start` resumes it once the cause is fixed.

Once, on Modal: add a payment method (Modal requires one) and set a budget and a spend limit on
[Usage & Billing](https://modal.com/settings/usage)
([how they differ](https://modal.com/docs/guide/budgets)). The A10G rate is on the
[pricing page](https://modal.com/pricing).

```bash
uv venv --allow-existing --python 3.12 && source .venv/bin/activate
uv pip install modal==1.7.1
modal token new                        # or set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET
python modal_app.py start --smoke      # deploys and starts; the computer can then go offline
python modal_app.py status --smoke     # state, timings, log; copies results to runs/passk-smoke/
python modal_app.py start              # full run
python modal_app.py status
modal app logs passk -f                # live log
python modal_app.py stop               # cancel a run, to stop paying for it
modal volume get passk-runs passk      # everything, including adapters and checkpoints
```

## Trained adapters and sampled answers

LoRA adapters on Hugging Face. Load each one directly on its base model.

| Adapter | Base model | Test accuracy |
| --- | --- | --- |
| [Qwen3-0.6B GRPO](https://huggingface.co/ggtejas/qwen3-0.6b-math-grpo-lora) | `Qwen/Qwen3-0.6B-Base` | 46.4% pass@1 on MATH-500 |
| [Qwen3-0.6B GSPO](https://huggingface.co/ggtejas/qwen3-0.6b-math-gspo-lora) | `Qwen/Qwen3-0.6B-Base` | 44.5% pass@1 on MATH-500 |
| [Mistral-7B SFT](https://huggingface.co/ggtejas/mistral-7b-gsm8k-sft-lora) | `unsloth/mistral-7b-instruct-v0.3` | 44.50% on GSM8K |
| [Mistral-7B GRPO](https://huggingface.co/ggtejas/mistral-7b-gsm8k-grpo-lora) | `unsloth/mistral-7b-instruct-v0.3` | 52.46% on GSM8K |

The Qwen models' sampled answers, with their scores, are in the
[`qwen3-0.6b-math-rl-samples`](https://huggingface.co/datasets/ggtejas/qwen3-0.6b-math-rl-samples) dataset.
GSM-Symbolic answers are left out because its licence does not allow sharing adapted versions.

---

## Earlier study: teaching Mistral-7B to “think”

**GRPO took Mistral-7B from 41.17% to 52.46% on the full GSM8K test set (1,319 unseen problems), 7.96 points above supervised fine-tuning, on a single 24GB GPU.**

Part of that gain may come from the prompt: GRPO was evaluated with its own XML prompt, the other two with the SFT prompt. The run has not been reproduced under the new scoring protocol.

| | |
| --- | --- |
| **Result** | 692 / 1,319 solved after GRPO, against 587 for SFT and 543 zero-shot |
| **Significance** | GRPO over SFT: +7.96 points, 95% CI 4.15 to 11.74, p = 4 × 10⁻⁵ |
| **Training** | 800 GRPO steps in under 11 hours, two reward functions, rank-64 LoRA |
| **Data hygiene** | Zero question overlap between the SFT, RL, internal-eval and test splits |
| **Tooling** | Exact-arithmetic answer scorer, provenance-checked reports, 50 tests across both studies that run without a GPU |

I wanted to experiment with **GRPO (Group Relative Policy Optimization)** to see whether I could induce _explicit reasoning behavior_, similar in spirit to DeepSeek-R1, on a smaller open model.

The setup is intentionally simple:

- Start with **Mistral-7B Instruct v0.3**
- Warm it up with **SFT on GSM8K**
- Apply **GRPO** to encourage structured reasoning via XML-style `<reasoning>` traces
- Measure whether this _actually improves math accuracy_, not just verbosity

### Experiment Setup

#### Model & Dataset

- **Model:** [unsloth/mistral-7b-instruct-v0.3](https://huggingface.co/unsloth/mistral-7b-instruct-v0.3)
- **Dataset:** [GSM8K](https://huggingface.co/datasets/openai/gsm8k)

To keep evaluation clean and avoid leakage, the GSM8K _training_ split was subdivided as follows:

| Split Source | Usage         | Count |
| ------------ | ------------- | ----- |
| Train        | SFT           | 4,000 |
| Train        | RL (GRPO)     | 2,900 |
| Train        | Internal Eval | 500   |
| Test         | Final Eval    | 1,319 |

No question appears in more than one split. `experiment.py` rebuilds all four from seed 42 and checks them against [`results/splits.json`](results/splits.json); the first SFT, RL and eval questions match the ones printed in the notebooks.

#### Training

| | SFT | GRPO |
| --- | --- | --- |
| LoRA rank / alpha | 16 / 16 | 64 / 32 |
| Optimizer steps | 1,200 | 800 |
| Learning rate | 2e-4, linear | 2e-6, cosine |
| Batch | 8 examples | 2 questions × 4 sampled completions |
| Wall time | 1 h 47 min | 10 h 39 min |

GRPO samples four answers per question and pushes the policy toward the ones that beat their group's average. Two rewards are summed:

| Reward | Value |
| --- | --- |
| Format | 0.3 for a `<reasoning>` pair, plus 0.3 for an `<answer>` pair |
| Correctness | 1.5 for the right number, 0.5 if within 0.01 |

Correctness is worth 2.5 times as much as format, so a well-formatted wrong answer never beats a right one.

#### Hardware

Different stages had very different memory profiles:

- **Zero-shot baseline & SFT**
  Kaggle - _2× T4 (15GB VRAM each)_

- **RL (GRPO) & Final Evaluation**
  LightningAI Studio - _1× L4 (24GB VRAM)_
  vLLM was used during evaluation for faster generation.

---

### Results

These are historical notebook outputs. They were not rerun during the offline evaluation work, and final-test per-example completions are not present locally.

#### 1. GSM8K Test Set (Unseen, Final Numbers)

The final evaluation notebook records the following results on the 1,319-row test split.

| Stage         | Accuracy   | Notes                       |
| ------------- | ---------- | --------------------------- |
| Zero-Shot     | 41.17%     | Mistral-7B Instruct v0.3    |
| SFT           | 44.50%     | 4k supervised examples      |
| **RL (GRPO)** | **52.46%** | Structured reasoning via RL |

**GRPO gains 7.96 percentage points over SFT and 11.30 over zero-shot.** The printed percentages identify the exact counts, which give these intervals:

| Stage     | Correct | 95% CI (Wilson)  |
| --------- | ------- | ---------------- |
| Zero-Shot | 543     | 38.54% to 43.85% |
| SFT       | 587     | 41.84% to 47.20% |
| **GRPO**  | **692** | **49.77% to 55.15%** |

| Comparison          | Difference | 95% CI         | p-value |
| ------------------- | ---------- | -------------- | ------- |
| GRPO over SFT       | +7.96 pts  | 4.15 to 11.74  | 4.3e-05 |
| GRPO over zero-shot | +11.30 pts | 7.49 to 15.05  | 6.1e-09 |
| SFT over zero-shot  | +3.34 pts  | −0.44 to 7.10  | 0.083   |

The GRPO gains are well outside sampling noise; the SFT gain on its own is not. These tests treat the runs as independent samples, because per-example predictions were not kept. GRPO was evaluated with its own XML prompt and the other two with the SFT prompt, so part of the gain may come from the prompt.

The GRPO row was measured with the GRPO adapter loaded directly on the base model, without the SFT adapter. [`adapter_stacking.py`](adapter_stacking.py) shows that, in plain PEFT, the notebook's calls also switch the SFT adapter off when the GRPO one is added. The training run used Unsloth's wrapper, which the demo does not cover, so whether SFT was active during GRPO training is not established.

This is a historical result under the notebook's prompts, decoding, and extraction rules, not a newly reproduced gain.

---

##### The training curve agrees

![Correctness and format reward over 800 GRPO steps](results/grpo_rewards.svg)

Comparing the first and last 200 steps, the correctness reward rose from 41.0% to 49.1% of its maximum and the format reward from 90.2% to 95.2%, while completions got shorter (256 to 230 tokens on average). The model got more accurate, not more verbose.

---

#### 2. Internal Train-Eval Split (500 examples)

| Stage     | Accuracy |
| --------- | -------- |
| Zero-Shot | 41.20%   |
| SFT       | 58.00%   |
| RL        | 45.40%\* |

- Different evaluation paths make this an uncontrolled comparison. The parser alone does not establish whether model quality regressed.

---

### Why Does RL Look Worse on the Train-Eval Split?

At first glance, RL appears to _hurt_ performance on the 500-example internal eval split (58.00% → 45.40%).
This initially raised concerns.

The notebooks used different extraction and comparison functions. SFT internal evaluation compared the last extracted numeric string; RL internal evaluation used numeric comparison, removed commas, and decoded the input prompt together with the completion. The code does not require well-formed XML to award correctness when tags are missing, so missing tags alone do not explain the discrepancy.

Tracing that code path turned up two handicaps that applied only to the GRPO model:

- **The echoed prompt made tags mandatory.** The prompt itself contains a placeholder `<answer>...</answer>` block. When a completion had no tags, the parser read the placeholder instead and found no number, so a correct answer scored zero.
- **The chat template was skipped.** The model trained on Mistral's `[INST]` format but was tested on a bare `User: ...` string.

SFT and zero-shot had neither handicap, though their string comparison had its own flaw: it could never match the 5 reference answers written with a comma, such as `4,000`. The test suite reproduces the tag behaviour from the notebook's own code. How many points each effect cost is unknown without the saved completions.

The final evaluation notebook used a common extraction function for all three models, preferring XML answer tags, then `####`, then the last numeric token. Its regex still mishandles thousands separators and fractions, and RL used a different system prompt from the other stages. Equal parsing helps comparability but does not isolate the effect of training. The separator issue is small on the reference side: 14 of the 1,319 test answers contain a comma, about 1% of the score.

---

### Experiment Flow

The project follows a standard alignment pipeline:

1. **`sft-gsm8k.ipynb` - Supervised Fine-Tuning**

   - Teaches the base model GSM8K-style answering
   - Establishes a strong baseline

2. **`rl-gsm8k.ipynb` - Reinforcement Learning (GRPO)**

   - Encourages explicit reasoning traces using XML tags
   - Rewards correctness of the final numeric answer
   - Trades some formatting stability for better reasoning

3. **`eval-gsm8k.ipynb` - Final Evaluation**

   - Uses vLLM for fast generation
   - Applies a unified, format-agnostic correctness function

---

### Reproduce

Everything that does not need a GPU uses only the Python 3.10+ standard library:

```bash
python -m unittest -v               # 50 tests, covering both studies
python analyze_results.py --check   # results/ still matches the notebook outputs
python experiment.py                # rebuild and verify the splits (needs `datasets`)
```

On a GPU, with the versions recorded in [`requirements/`](requirements):

```bash
python train_sft.py                 # adapter + merged SFT weights
python train_grpo.py                # GRPO on top of the merged weights
python generate_predictions.py --model mistral_sft_merged --model-revision <digest> \
    --adapter mistral_grpo_final_lora --dataset-revision <commit> --prompt grpo --output runs/grpo
python evaluate_saved.py --predictions runs/grpo/predictions.jsonl \
    --metadata runs/grpo/run.json --output runs/grpo/report.json
python significance.py runs/sft/report.json runs/grpo/report.json   # exact paired McNemar test
```

| File | Purpose |
| --- | --- |
| `*-gsm8k.ipynb` | The original experiment with its recorded outputs |
| `experiment.py` | Prompts and splits shared by every stage |
| `rewards.py` | GRPO rewards: the recorded pair and the corrected correctness reward |
| `gsm8k_scoring.py`, `evaluate_saved.py` | Exact-arithmetic scorer and provenance-checked reports |
| `analyze_results.py`, `significance.py` | Counts, confidence intervals, training logs and the chart |
| `train_sft.py`, `train_grpo.py`, `generate_predictions.py` | GPU pipeline |

---

### What this experiment establishes

The stored notebooks document an SFT-to-GRPO experiment and report a higher final-test accuracy after GRPO. The strongest engineering lesson is the need to version correctness rules, preserve completion-only predictions, and separate format compliance from mathematical correctness. In RL for language models, evaluation consistency matters as much as the training algorithm. A controlled rerun or complete saved final-test predictions are still needed to verify the historical comparison under the new scoring protocol.
