"""Stage 2: GRPO on the 2,900-question RL split (needs a GPU).

Same hyperparameters as rl-gsm8k.ipynb. Two changes: the policy starts from the
*merged* SFT weights with a single new LoRA adapter (see adapter_stacking.py for
why), and correctness is rewarded with the scorer used for evaluation.
"""

import argparse

from experiment import SEED, load_splits, user_turn
from rewards import exact_correctness_reward_func, format_reward_func
from train_sft import LORA_TARGETS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='mistral_sft_merged',
                        help='merged SFT weights; pass the base model ID for a no-SFT ablation')
    parser.add_argument('--adapter-dir', default='mistral_grpo_final_lora')
    parser.add_argument('--max-steps', type=int, default=800)
    args = parser.parse_args()

    from unsloth import FastLanguageModel, PatchFastRL  # must precede trl
    PatchFastRL('GRPO', FastLanguageModel)
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(args.model, max_seq_length=2048, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(
        model, r=64, lora_alpha=32, target_modules=LORA_TARGETS,
        use_gradient_checkpointing='unsloth', random_state=SEED)
    rows = load_splits()['rl']
    dataset = Dataset.from_dict({
        'prompt': [[{'role': 'user', 'content': user_turn(q, 'grpo')}] for q in rows['question']],
        'answer': list(rows['answer'])})
    trainer = GRPOTrainer(
        model=model, processing_class=tokenizer, train_dataset=dataset,
        reward_funcs=[format_reward_func, exact_correctness_reward_func],
        args=GRPOConfig(
            learning_rate=2e-6, adam_beta1=0.9, adam_beta2=0.95, weight_decay=0.05, warmup_ratio=0.05,
            lr_scheduler_type='cosine', optim='adamw_8bit', max_grad_norm=1.0, bf16=True, fp16=False,
            per_device_train_batch_size=2, gradient_accumulation_steps=4, num_generations=4,
            max_prompt_length=512, max_completion_length=512, max_steps=args.max_steps,
            logging_steps=5, save_strategy='steps', save_steps=100, save_total_limit=1,
            output_dir='mistral_grpo_rl', report_to='none', seed=SEED))
    trainer.train()
    model.save_pretrained(args.adapter_dir)
    tokenizer.save_pretrained(args.adapter_dir)


if __name__ == '__main__':
    main()
