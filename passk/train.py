"""RL on the MATH problems the base model sometimes, but not always, solves.

GRPO clips one probability ratio per token; GSPO clips one per completion,
inside a far tighter range. Everything else is shared between the arms.

Each batch of completions is spread over UPDATES_PER_GENERATION optimizer
updates, so the policy has moved by the later ones. With TRL's default of one,
the ratios are always 1 and the two algorithms compute the same gradient.
"""

import argparse
import shutil
import tempfile
from pathlib import Path

from common import (
    MAX_NEW_TOKENS,
    MODEL,
    SEED,
    is_correct,
    is_mixed,
    load_problems,
    prompt,
    read_jsonl,
)

UPDATES_PER_GENERATION = 4
MAX_PROMPT_TOKENS = 512  # a generation batch is padded to its longest prompt; the few above this exhaust 24 GB
VLLM_MEMORY = 0.45  # share of the GPU for sampling; the update needs most of the rest
ARMS = {
    'grpo': {'importance_sampling_level': 'token', 'epsilon': 0.2},
    # Clipping bounds from section 5.1 of the GSPO paper (arXiv 2507.18071).
    'gspo': {'importance_sampling_level': 'sequence', 'epsilon': 3e-4, 'epsilon_high': 4e-4},
}


def correct_reward(completions, gold, **kwargs):
    return [float(is_correct(text, g)) for text, g in zip(completions, gold)]


def training_rows(pool_samples, count_tokens):
    keep = {row['id'] for row in read_jsonl(pool_samples) if is_mixed(row)}
    return [p for p in load_problems('pool')
            if p['id'] in keep and count_tokens(prompt(p['question'])) <= MAX_PROMPT_TOKENS]


def vllm_rollouts(model, tokenizer, max_new_tokens):
    """Sample with the current adapter through vLLM, as the evaluation does.

    TRL's own vLLM mode merges the adapter into the bf16 base weights and back
    before every batch, and the rounding errors pile up in the base weights.
    """
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(model=model, dtype='bfloat16', max_model_len=MAX_PROMPT_TOKENS + max_new_tokens, seed=SEED,
              enable_lora=True, max_lora_rank=64, gpu_memory_utilization=VLLM_MEMORY)
    params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=max_new_tokens)
    adapter = tempfile.mkdtemp()

    def rollout(prompts, trainer):
        step = trainer.state.global_step
        trainer.model.save_pretrained(adapter)
        ids = tokenizer(prompts)['input_ids']
        # A new name and id each time, or vLLM would keep using the adapter it has loaded.
        results = llm.generate([{'prompt_token_ids': i} for i in ids], params, use_tqdm=False,
                               lora_request=LoRARequest(f'step-{step}', step + 1, adapter))
        return {'prompt_ids': ids, 'completion_ids': [list(r.outputs[0].token_ids) for r in results],
                'logprobs': None}
    return rollout


def latest_checkpoint(directory):
    """Newest complete checkpoint. Partly written ones, left by a crash, are deleted."""
    complete = []
    for path in directory.glob('checkpoint-*'):
        # The trainer writes this file after the weights, optimizer and RNG state.
        if (path / 'trainer_state.json').exists():
            complete.append(path)
        else:
            shutil.rmtree(path)
    return str(max(complete, key=lambda p: int(p.name.split('-')[1]))) if complete else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--pool-samples', required=True, help='base-model samples of the pool')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--max-steps', type=int, default=600)
    parser.add_argument('--batch', type=int, default=2, help='completions per micro-batch')
    parser.add_argument('--accumulation', type=int, default=12)
    parser.add_argument('--generations', type=int, default=8, help='completions per problem')
    parser.add_argument('--max-new-tokens', type=int, default=MAX_NEW_TOKENS)
    parser.add_argument('--save-steps', type=int, default=24)
    parser.add_argument('--backend', choices=('vllm', 'hf'), default='vllm', help='what samples completions')
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, set_seed
    from trl import GRPOConfig, GRPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rows = training_rows(args.pool_samples, lambda text: len(tokenizer(text)['input_ids']))
    if not rows:
        raise SystemExit('No problem has both a right and a wrong sample; sample more of the pool.')
    print(f'{len(rows)} training problems')
    dataset = Dataset.from_list([{'prompt': prompt(r['question']), 'gold': r['gold']} for r in rows])

    # Started before the model is loaded, because vLLM measures free GPU memory first.
    rollout = vllm_rollouts(args.model, tokenizer, args.max_new_tokens) if args.backend == 'vllm' else None

    # One generation batch is batch x accumulation x UPDATES_PER_GENERATION completions. If the
    # GPU runs out of memory, lower batch and raise accumulation: the update stays the same.
    gpu = torch.cuda.is_available()
    checkpoints = args.output / 'checkpoints'
    set_seed(SEED)  # the trainer draws the adapter before it sets its own seed; both arms must start alike
    trainer = GRPOTrainer(
        model=args.model, processing_class=tokenizer,
        train_dataset=dataset, reward_funcs=[correct_reward], rollout_func=rollout,
        peft_config=LoraConfig(r=64, lora_alpha=64, target_modules='all-linear', task_type='CAUSAL_LM'),
        args=GRPOConfig(
            model_init_kwargs={'dtype': torch.bfloat16}, loss_type='grpo', beta=0.0, **ARMS[args.arm],
            steps_per_generation=UPDATES_PER_GENERATION * args.accumulation,
            learning_rate=1e-5, max_steps=args.max_steps, temperature=1.0,
            per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accumulation,
            num_generations=args.generations, max_completion_length=args.max_new_tokens,
            gradient_checkpointing=True, bf16=gpu, use_cpu=not gpu,
            logging_steps=1, save_steps=args.save_steps, save_total_limit=1,
            output_dir=str(checkpoints), report_to='none', seed=SEED))
    last = latest_checkpoint(checkpoints)
    if last:
        print(f'Resuming from {last}')
    trainer.train(resume_from_checkpoint=last)
    trainer.save_model(str(args.output / 'adapter'))
    if gpu:
        print(f'Peak GPU memory: {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB')


if __name__ == '__main__':
    main()
