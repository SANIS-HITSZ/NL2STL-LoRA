"""Translate one English navigation instruction into STL."""
import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instruction")
    parser.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    base = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=dtype, attn_implementation="sdpa"
    )
    merged = PeftModel.from_pretrained(base, str(ROOT / "sft")).merge_and_unload()
    model = PeftModel.from_pretrained(merged, str(ROOT / "grpo")).to(device).eval()
    messages = [
        {"role": "system", "content": (ROOT / "prompt.txt").read_text(encoding="utf-8")},
        {"role": "user", "content": args.instruction},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    tokens = tokenizer(prompt, return_tensors="pt").to(device)
    if tokens.input_ids.shape[1] > 1024:
        parser.error("Prompt exceeds 1024 tokens")
    output = model.generate(
        **tokens, max_new_tokens=1024, do_sample=False, temperature=None,
        top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    print(tokenizer.decode(output[0, tokens.input_ids.shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
