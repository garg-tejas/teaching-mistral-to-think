"""Stage 1: LoRA fine-tuning on the 4,000-question SFT split (needs a GPU).

Same hyperparameters as sft-gsm8k.ipynb, with two changes: the system prompt is
folded into the user turn so the chat template cannot drop it, and the adapter is
also merged into the base weights so that GRPO really starts from the SFT model.
"""

import argparse

from experiment import BASE_MODEL, SEED, load_splits, render_sft_example

LORA_TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter-dir', default='mistral_sft_final')
    parser.add_argument('--merged-dir', default='mistral_sft_merged')
    parser.add_argument('--max-steps', type=int, default=1200)
    args = parser.parse_args()

    from unsloth import FastLanguageModel, is_bfloat16_supported  # must precede trl
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(BASE_MODEL, max_seq_length=2048, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=16, lora_dropout=0, bias='none', target_modules=LORA_TARGETS,
        use_gradient_checkpointing='unsloth', random_state=SEED)
    rows = load_splits()['sft']
    dataset = Dataset.from_dict({'text': [
        render_sft_example(q, a, tokenizer.eos_token) for q, a in zip(rows['question'], rows['answer'])]})
    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer, train_dataset=dataset,
        args=SFTConfig(
            dataset_text_field='text', max_seq_length=2048, packing=False, dataset_num_proc=2,
            per_device_train_batch_size=2, gradient_accumulation_steps=4, max_steps=args.max_steps,
            learning_rate=2e-4, warmup_steps=10, lr_scheduler_type='linear', weight_decay=0.01,
            optim='adamw_8bit', fp16=not is_bfloat16_supported(), bf16=is_bfloat16_supported(),
            logging_steps=25, save_strategy='steps', save_steps=200, save_total_limit=1,
            output_dir='mistral_sft_lora', report_to='none', seed=SEED))
    trainer.train()
    model.save_pretrained(args.adapter_dir)
    tokenizer.save_pretrained(args.adapter_dir)
    model.save_pretrained_merged(args.merged_dir, tokenizer, save_method='merged_16bit')


if __name__ == '__main__':
    main()
