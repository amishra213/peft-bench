#!/usr/bin/env python3
"""Fine-tune an open-weight chat model with LoRA or a relative of it, saving versions along the way.

    pip install torch transformers peft datasets accelerate
    pip install bitsandbytes            # only for --4bit (QLoRA, NVIDIA GPU)

    python train_lora.py --model BASE_MODEL --data train.jsonl --out runs/v1 --4bit

train.jsonl has one conversation per line, ending with the answer to learn:
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

Only that last answer is trained on. 10% of the lines are held back to watch
for overfitting. Versions are saved in OUT/checkpoint-<step>.
Then run track_versions.py to compare them.
"""
import argparse
import json
import math
import random

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)


METHODS = {"lora": "small add-on matrices", "rslora": "LoRA scaled to stay stable at high rank",
           "dora": "LoRA that learns size and direction separately, slower",
           "lora+": "LoRA with a faster learning rate for one of its two matrices"}


def encode(tok, messages, max_len):
    """Token ids plus labels; everything before the final answer is masked."""
    if messages[-1]["role"] != "assistant":
        raise SystemExit("Every training line must end with an assistant message")
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(messages[-1]["content"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    if len(p) + len(a) > max_len:
        return None
    return {"input_ids": p + a, "labels": [-100] * len(p) + a}


def collate(pad):
    def run(rows):
        n = max(len(r["input_ids"]) for r in rows)
        fill = lambda key, v: torch.tensor([r[key] + [v] * (n - len(r[key])) for r in rows])
        mask = torch.tensor([[1] * len(r["input_ids"]) + [0] * (n - len(r["input_ids"]))
                             for r in rows])
        return {"input_ids": fill("input_ids", pad), "labels": fill("labels", -100),
                "attention_mask": mask}
    return run


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Hugging Face name or local folder")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--versions", type=int, default=6, help="how many versions to save")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--method", choices=METHODS, default="lora", help="; ".join(f"{k}: {v}" for k, v in METHODS.items()))
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accumulate", type=int, default=4)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--4bit", dest="four_bit", action="store_true",
                   help="QLoRA: load the base model in 4-bit to save GPU memory")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    with open(a.data, encoding="utf-8") as f:
        lines = [json.loads(x)["messages"] for x in f if x.strip()]
    rows = [encode(tok, m, a.max_len) for m in lines]
    kept = [r for r in rows if r]
    if len(kept) < len(rows):
        print(f"Warning: skipped {len(rows) - len(kept)} lines longer than {a.max_len} tokens")
    if len(kept) < 10:
        raise SystemExit("Need at least 10 usable training lines")
    random.Random(a.seed).shuffle(kept)
    n_val = max(1, len(kept) // 10)
    val, train = kept[:n_val], kept[n_val:]

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    half = torch.bfloat16 if bf16 else torch.float16
    extra = {}
    if a.four_bit:
        from transformers import BitsAndBytesConfig
        extra["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=half)
    if cuda:
        extra["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=half if cuda else torch.float32, **extra)
    model.config.use_cache = False
    if a.four_bit:
        model = prepare_model_for_kbit_training(model)
    elif cuda:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    torch.manual_seed(a.seed)
    # Plain LoRA multiplies its change by alpha / rank, so alpha grows with rank to keep
    # that at 2. rsLoRA divides by the square root of rank instead, with a fixed alpha.
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=a.rank, lora_alpha=8 if a.method == "rslora" else 2 * a.rank,
        lora_dropout=0.05, target_modules="all-linear", use_rslora=a.method == "rslora",
        use_dora=a.method == "dora"))
    model.print_trainable_parameters()

    steps = math.ceil(math.ceil(len(train) / a.batch) / a.accumulate * a.epochs)
    every = max(1, steps // a.versions)
    more = {}
    if a.method == "lora+":
        from peft.optimizers import create_loraplus_optimizer
        more["optimizers"] = (create_loraplus_optimizer(
            model, torch.optim.AdamW, lr=a.lr, loraplus_lr_ratio=16), None)
    trainer = Trainer(
        **more,
        model=model, train_dataset=train, eval_dataset=val,
        data_collator=collate(tok.pad_token_id if tok.pad_token_id is not None
                              else tok.eos_token_id),
        args=TrainingArguments(
            output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr,
            per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
            gradient_accumulation_steps=a.accumulate, warmup_steps=max(1, steps // 20),
            bf16=bf16, fp16=cuda and not bf16, use_cpu=not cuda,
            logging_steps=max(1, every // 5), eval_strategy="steps", eval_steps=every,
            save_strategy="steps", save_steps=every, save_only_model=True,
            remove_unused_columns=False, report_to="none", seed=a.seed))
    trainer.train()

    print(f"\nVersions saved in {a.out}. Held-back loss (lower is better):")
    for h in trainer.state.log_history:
        if "eval_loss" in h:
            print(f"  checkpoint-{h['step']}: {h['eval_loss']:.3f}")


if __name__ == "__main__":
    main()
