"""Builds notebooks/capstone_lora_eval.ipynb (run: python notebooks/build_notebook.py).

Benchmarks fine-tuning methods for query -> spec on Qwen2.5-3B-Instruct (4-bit base) on a
free Colab T4:
    base_zero_shot, base_few_shot                     (no training)
    qlora_r16, qlora_r64, dora_r16, ia3, prompt_tuning (PEFT methods)
Every trained arm uses the same data, prompt format, epochs and greedy decoding. Learning
rates follow each method's usual defaults (IA3 and prompt tuning need far higher ones).

The notebook is resumable: pick the arms to run in the CONFIG cell. Each arm's predictions
and stats are written to its own files as soon as it finishes (and to Google Drive when
mounted), so a disconnected session loses at most one arm. Scoring happens locally:
    python -m pinnal.llm.evaluate data/llm/test.jsonl results/llm
"""

import json
from pathlib import Path

MD, CODE = "markdown", "code"
cells = [
    (MD, """# Pinnal V0: fine-tuning method benchmark for query → spec (Qwen2.5-3B-Instruct)

**Setup:** Runtime → Change runtime type → **T4 GPU**. Edit `RUN_ARMS` in the CONFIG cell, then Runtime → Run all.

**Two sittings recommended** (a free T4 session may stop after a few hours):
- Sitting 1: `["base_zero_shot", "base_few_shot", "qlora_r16", "qlora_r64"]` (~75 min)
- Sitting 2: `["dora_r16", "ia3", "prompt_tuning"]` (~75 min)

Upload the 4 files from `Pinnal.ai/data/llm/` when asked. Each finished arm writes `pred_<arm>.jsonl` and `stats_<arm>.json`. With Drive mounted they are also copied to `MyDrive/pinnal_llm/`. The last cell zips everything for download. Put all `pred_*.jsonl` and `stats_*.json` files in `Pinnal.ai/results/llm/` and score locally:
```
.venv\\Scripts\\python.exe -m pinnal.llm.evaluate data/llm/test.jsonl results/llm
```"""),
    (CODE, """# CONFIG
RUN_ARMS = ["base_zero_shot", "base_few_shot", "qlora_r16", "qlora_r64"]   # sitting 1
# RUN_ARMS = ["dora_r16", "ia3", "prompt_tuning"]                       # sitting 2
USE_DRIVE = True      # copy each finished arm to MyDrive/pinnal_llm (survives disconnects)
EPOCHS = 2            # same for every trained arm
SEED = 2026
METHODS = {
    # name: (peft kind, kwargs, learning rate)
    "qlora_r16":     ("lora", {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05}, 2e-4),
    "qlora_r64":     ("lora", {"r": 64, "lora_alpha": 128, "lora_dropout": 0.05}, 1e-4),
    "dora_r16":      ("lora", {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "use_dora": True}, 2e-4),
    "ia3":           ("ia3", {}, 3e-3),
    "prompt_tuning": ("prompt", {"num_virtual_tokens": 20}, 3e-2),
}"""),
    (CODE, """!pip -q install -U transformers peft accelerate bitsandbytes
import torch, transformers, peft, accelerate, bitsandbytes, platform, json, time, random, os, shutil, gc
import numpy as np
assert torch.cuda.is_available(), "No GPU: set Runtime -> Change runtime type -> T4 GPU"
VERSIONS = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "peft": peft.__version__, "accelerate": accelerate.__version__, "bitsandbytes": bitsandbytes.__version__,
            "gpu": torch.cuda.get_device_name(0)}
print(VERSIONS)
OUT = "/content/drive/MyDrive/pinnal_llm" if USE_DRIVE else None
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs(OUT, exist_ok=True)"""),
    (CODE, """from google.colab import files
up = files.upload()  # select train.jsonl, val.jsonl, test.jsonl, prompt.json
need = {"train.jsonl", "val.jsonl", "test.jsonl", "prompt.json"}
assert need <= set(os.listdir(".")), f"missing: {need - set(os.listdir('.'))}"
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
train, val, test = load("train.jsonl"), load("val.jsonl"), load("test.jsonl")
P = json.load(open("prompt.json", encoding="utf-8"))
print(len(train), len(val), len(test))"""),
    (CODE, """from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments
from peft import (LoraConfig, IA3Config, PromptTuningConfig, PromptTuningInit, get_peft_model,
                  prepare_model_for_kbit_training)
MODEL = "Qwen/Qwen2.5-3B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
BNB = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                         bnb_4bit_use_double_quant=True)

def fresh_model():
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=BNB, device_map="auto", torch_dtype=torch.float16)
    m.eval()
    return m

def messages(query, few_shot=False):
    # identical to pinnal.llm.prompt.messages
    m = [{"role": "system", "content": P["system"]}]
    if few_shot:
        for ex in P["few_shot"]:
            m.append({"role": "user", "content": ex["query"]})
            m.append({"role": "assistant", "content": json.dumps(ex["spec"], sort_keys=True)})
    m.append({"role": "user", "content": query[:1000]})
    return m

def prompt_text(q, few_shot=False):
    return tok.apply_chat_template(messages(q, few_shot), tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def generate(m, rows, few_shot, arm, batch=16, max_new=256):
    out = []
    prompts = [prompt_text(r["query"], few_shot) for r in rows]
    for i in range(0, len(rows), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True).to("cuda")
        g = m.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        out += [{"id": r["id"], "arm": arm, "output": t} for r, t in zip(rows[i:i + batch], texts)]
        print(arm, i + len(texts), "/", len(rows))
    return out

@torch.no_grad()
def single_latency(m, rows, few_shot, n=10):
    ts = []
    for r in rows[:n]:
        enc = tok(prompt_text(r["query"], few_shot), return_tensors="pt").to("cuda")
        t0 = time.time()
        m.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id)
        ts.append(time.time() - t0)
    return ts

def save_arm(arm, preds, stats):
    lat = float(np.median(stats["latency_single_query_s"]))
    for p in preds:
        p["latency_s"] = lat
    with open(f"pred_{arm}.jsonl", "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p) + "\\n")
    stats.update({"arm": arm, "versions": VERSIONS, "model": MODEL, "seed": SEED, "decoding": "greedy, max_new_tokens=256",
                  "n_train": len(train), "n_test": len(test)})
    json.dump(stats, open(f"stats_{arm}.json", "w"), indent=2)
    if OUT:
        shutil.copy(f"pred_{arm}.jsonl", OUT); shutil.copy(f"stats_{arm}.json", OUT)
    print("saved", arm)"""),
    (MD, """## Baselines (no training)"""),
    (CODE, """for arm, fs in (("base_zero_shot", False), ("base_few_shot", True)):
    if arm not in RUN_ARMS:
        continue
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    model = fresh_model()
    preds = generate(model, test, fs, arm)
    stats = {"method": "none", "trainable_params": 0, "total_params": sum(p.numel() for p in model.parameters()),
             "train_minutes": 0.0, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
             "latency_single_query_s": single_latency(model, test, fs), "adapter_mb": 0.0}
    save_arm(arm, preds, stats)
    del model"""),
    (MD, """## PEFT methods
Each method trains on the **zero-shot** prompt format and is evaluated the same way. The loss covers the answer tokens only."""),
    (CODE, """def encode(r):
    p_ids = tok(prompt_text(r["query"]), add_special_tokens=False)["input_ids"]
    a_ids = tok(json.dumps(r["spec"], sort_keys=True) + tok.eos_token, add_special_tokens=False)["input_ids"]
    return {"input_ids": p_ids + a_ids, "labels": [-100] * len(p_ids) + a_ids}

train_enc, val_enc = [encode(r) for r in train], [encode(r) for r in val]

def collate(batch):
    L = max(len(b["input_ids"]) for b in batch)
    ids = [[tok.pad_token_id] * (L - len(b["input_ids"])) + b["input_ids"] for b in batch]
    lab = [[-100] * (L - len(b["labels"])) + b["labels"] for b in batch]
    att = [[0] * (L - len(b["input_ids"])) + [1] * len(b["input_ids"]) for b in batch]
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab), "attention_mask": torch.tensor(att)}

LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

def peft_config(kind, kw):
    if kind == "lora":
        return LoraConfig(bias="none", task_type="CAUSAL_LM", target_modules=LINEAR, **kw)
    if kind == "ia3":
        return IA3Config(task_type="CAUSAL_LM", target_modules=["k_proj", "v_proj", "down_proj"],
                         feedforward_modules=["down_proj"])
    if kind == "prompt":
        return PromptTuningConfig(task_type="CAUSAL_LM", prompt_tuning_init=PromptTuningInit.TEXT,
                                  prompt_tuning_init_text="Convert the fabric request into the JSON spec.",
                                  tokenizer_name_or_path=MODEL, **kw)
    raise ValueError(kind)

for arm, (kind, kw, lr) in METHODS.items():
    if arm not in RUN_ARMS:
        continue
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    model = fresh_model()
    model.train()
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, peft_config(kind, kw))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(arm, f"trainable {trainable:,} / {total:,}")
    args = TrainingArguments(output_dir=f"out_{arm}", per_device_train_batch_size=4, gradient_accumulation_steps=4,
                             num_train_epochs=EPOCHS, learning_rate=lr, lr_scheduler_type="cosine", warmup_ratio=0.05,
                             logging_steps=10, eval_strategy="epoch", save_strategy="no", fp16=True,
                             per_device_eval_batch_size=8, report_to=[], seed=SEED, remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=train_enc, eval_dataset=val_enc, data_collator=collate)
    t0 = time.time()
    trainer.train()
    train_min = (time.time() - t0) / 60
    model.eval()
    model.config.use_cache = True  # training turned it off (gradient checkpointing)
    preds = generate(model, test, False, arm)
    model.save_pretrained(f"adapter_{arm}")
    adapter_mb = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(f"adapter_{arm}") for f in fs) / 1e6
    stats = {"method": kind, "hyperparams": {**kw, "lr": lr, "epochs": EPOCHS}, "trainable_params": trainable,
             "total_params": total, "train_minutes": train_min, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
             "latency_single_query_s": single_latency(model, test, False), "adapter_mb": adapter_mb,
             "log_history": trainer.state.log_history}
    save_arm(arm, preds, stats)
    if OUT:
        shutil.copytree(f"adapter_{arm}", f"{OUT}/adapter_{arm}", dirs_exist_ok=True)
    del model, trainer"""),
    (CODE, """!zip -qr pinnal_llm_results.zip pred_*.jsonl stats_*.json adapter_*
files.download("pinnal_llm_results.zip")"""),
]


def to_nb(cells):
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [
            {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
             **({"outputs": [], "execution_count": None} if t == CODE else {})}
            for t, s in cells
        ],
    }


if __name__ == "__main__":
    out = Path(__file__).with_name("capstone_lora_eval.ipynb")
    out.write_text(json.dumps(to_nb(cells), indent=1), encoding="utf-8")
    print("wrote", out)
