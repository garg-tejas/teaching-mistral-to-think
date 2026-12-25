"""CPU demo: what happens to a loaded adapter when get_peft_model adds another.

rl-gsm8k.ipynb loads the SFT adapter with load_adapter() and then calls
get_peft_model() for the GRPO adapter. This repeats those calls on a tiny random
Mistral using plain PEFT. The recorded run used Unsloth's wrapper around the same
calls, which this does not exercise.

    uv pip install torch transformers==4.57.3 peft==0.18.0
    python adapter_stacking.py
"""

import tempfile

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import MistralConfig, MistralForCausalLM

TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def main():
    torch.manual_seed(0)
    tokens = torch.randint(0, 64, (1, 8))
    logits = lambda model: model.eval()(tokens).logits.detach()
    same = lambda a, b: torch.allclose(a, b, atol=1e-5)
    with tempfile.TemporaryDirectory() as root:
        base = MistralForCausalLM(MistralConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2))
        base.save_pretrained(f'{root}/base')
        base_logits = logits(base)

        sft = get_peft_model(base, LoraConfig(r=4, lora_alpha=4, target_modules=TARGETS))
        for name, parameter in sft.named_parameters():
            if 'lora_B' in name:  # stand-in for SFT training
                torch.nn.init.normal_(parameter, std=0.3)
        sft_logits = logits(sft)
        sft.save_pretrained(f'{root}/sft')

        stacked = MistralForCausalLM.from_pretrained(f'{root}/base')
        stacked.load_adapter(f'{root}/sft', adapter_name='sft')
        print('after load_adapter:   matches SFT model:', same(logits(stacked), sft_logits))
        stacked = get_peft_model(stacked, LoraConfig(r=16, lora_alpha=8, target_modules=TARGETS))
        print('after get_peft_model: matches SFT model:', same(logits(stacked), sft_logits),
              '| matches base model:', same(logits(stacked), base_logits),
              '| active:', stacked.active_adapters)

        merged = PeftModel.from_pretrained(
            MistralForCausalLM.from_pretrained(f'{root}/base'), f'{root}/sft').merge_and_unload()
        merged = get_peft_model(merged, LoraConfig(r=16, lora_alpha=8, target_modules=TARGETS))
        print('merge SFT first:      matches SFT model:', same(logits(merged), sft_logits))


if __name__ == '__main__':
    main()
