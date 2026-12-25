"""Stage 3: greedy GSM8K test completions with vLLM (needs a GPU).

Writes <output>/predictions.jsonl and <output>/run.json, the two inputs that
evaluate_saved.py needs. Keeping every completion is what makes later rescoring
and paired significance tests possible.
"""

import argparse
import hashlib
import json
from pathlib import Path

from experiment import load_splits, render_prompt

DECODING = {'temperature': 0.0, 'max_new_tokens': 512, 'seed': 0}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_run(output, golds, completions, style, model, model_revision, adapter_revision,
              dataset_revision, split='test'):
    """Save completions with the provenance fields evaluate_saved.py checks."""
    if len(golds) != len(completions):
        raise ValueError('Every example needs a completion (or None)')
    rows = [{'id': f'{split}-{i}', 'prediction': text, 'gold': gold}
            for i, (text, gold) in enumerate(zip(completions, golds))]
    manifest = [{'id': row['id'], 'gold': row['gold']} for row in rows]
    template = render_prompt('{question}', style)
    metadata = {
        'dataset': 'openai/gsm8k', 'dataset_revision': dataset_revision, 'split': split,
        'split_sha256': digest(json.dumps(manifest, ensure_ascii=False, sort_keys=True,
                                          separators=(',', ':')).encode('utf-8')),
        'model': model, 'model_revision': model_revision, 'adapter_revision': adapter_revision,
        'decoding': DECODING, 'prompt_sha256': digest(template.encode('utf-8')),
        'completion_scope': 'completion_only', 'expected_count': len(rows)}
    output = Path(output)
    output.mkdir(parents=True)  # never overwrite an earlier run
    (output / 'prompt.txt').write_bytes(template.encode('utf-8'))
    (output / 'predictions.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    (output / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='base model ID, or the merged SFT directory')
    parser.add_argument('--model-revision', required=True, 
                        help='commit hash to load, or the weights digest of a local directory')
    parser.add_argument('--adapter', type=Path, help='LoRA directory to apply on top of --model')
    parser.add_argument('--dataset-revision', required=True, help='openai/gsm8k commit hash')
    parser.add_argument('--prompt', choices=('sft', 'grpo'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'{args.output} already exists')

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    test = load_splits(args.dataset_revision)['test']
    hub_revision = None if Path(args.model).is_dir() else args.model_revision
    llm = LLM(model=args.model, revision=hub_revision, tokenizer_revision=hub_revision,
              dtype='bfloat16', max_model_len=2048, gpu_memory_utilization=0.75,
              enable_lora=args.adapter is not None, max_lora_rank=64, seed=DECODING['seed'])
    results = llm.generate(
        [render_prompt(q, args.prompt) for q in test['question']],
        SamplingParams(temperature=DECODING['temperature'], max_tokens=DECODING['max_new_tokens']),
        lora_request=LoRARequest('adapter', 1, str(args.adapter)) if args.adapter else None)
    adapter_revision = None
    if args.adapter:
        adapter_revision = 'sha256:' + digest((args.adapter / 'adapter_model.safetensors').read_bytes())
    write_run(args.output, test['answer'], [r.outputs[0].text if r.outputs else None for r in results],
              args.prompt, args.model, args.model_revision, adapter_revision, args.dataset_revision)


if __name__ == '__main__':
    main()
