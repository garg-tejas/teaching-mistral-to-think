"""Draw n completions per problem from the base model or an adapter, and score them."""

import argparse

from common import (
    MAX_NEW_TOKENS,
    MODEL,
    SEED,
    is_correct,
    load_problems,
    prompt,
    write_jsonl,
)

CHUNK = 100  # problems per generation call


def vllm_generator(model, adapter, samples, max_new_tokens):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(model=model, dtype='bfloat16', max_model_len=4096, seed=SEED,
              enable_lora=adapter is not None, max_lora_rank=64)
    params = SamplingParams(n=samples, temperature=1.0, top_p=1.0, max_tokens=max_new_tokens)
    lora = LoRARequest('adapter', 1, str(adapter)) if adapter else None

    def generate(prompts):
        results = llm.generate(prompts, params, lora_request=lora)
        return [[o.text for o in r.outputs] for r in results]
    return generate


def hf_generator(model, adapter, samples, max_new_tokens):
    """Much slower than vLLM; for smoke tests and machines without it."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(model, padding_side='left')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    lm = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16).to(device)
    if adapter:
        from peft import PeftModel
        lm = PeftModel.from_pretrained(lm, adapter)
    lm.eval()

    def generate(prompts):
        out = []
        for text in prompts:  # one problem at a time keeps memory flat
            inputs = tokenizer(text, return_tensors='pt').to(device)
            ids = lm.generate(**inputs, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                              num_return_sequences=samples, max_new_tokens=max_new_tokens,
                              pad_token_id=tokenizer.pad_token_id)
            out.append(tokenizer.batch_decode(ids[:, inputs['input_ids'].shape[1]:],
                                              skip_special_tokens=True))
        return out
    return generate


def sample(problems, generate):
    rows = []
    for start in range(0, len(problems), CHUNK):
        chunk = problems[start:start + CHUNK]
        for problem, texts in zip(chunk, generate([prompt(p['question']) for p in chunk])):
            rows.append({'id': problem['id'], 'gold': problem['gold'], 'completions': texts,
                         'correct': [is_correct(t, problem['gold']) for t in texts]})
        print(f'{len(rows)}/{len(problems)} problems sampled', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--problems', choices=('pool', 'math500', 'gsm8k', 'gsmsym'), required=True)
    parser.add_argument('--samples', type=int, required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--adapter')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--backend', choices=('vllm', 'hf'), default='vllm')
    parser.add_argument('--max-new-tokens', type=int, default=MAX_NEW_TOKENS)
    args = parser.parse_args()

    if args.backend == 'vllm':
        generate = vllm_generator(args.model, args.adapter, args.samples, args.max_new_tokens)
    else:
        generate = hf_generator(args.model, args.adapter, args.samples, args.max_new_tokens)
    write_jsonl(args.output, sample(load_problems(args.problems, args.limit), generate))


if __name__ == '__main__':
    main()
