#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_azra_lora_hf.py - complete LoRA training entry point for Azra 1, Azra 2-matched and Azra 2-scaled.

IMPORTANT (provenance): these three models were originally trained in Google Colab notebooks that are no
longer available.  This script is a RECONSTRUCTION that reproduces the configuration recorded in the saved
checkpoints (training_logs/*trainer_state.json, the training arguments parsed from training_args.bin and the
adapter configurations; see training_logs/training_configurations.json).  Values are read from that file, not
typed here.  Azra 2-matched has no surviving log; its configuration is the one documented with the model and
is marked "stated" in training_configurations.json.

What is reproduced exactly: base checkpoint and weight-tying repair, LoRA rank/alpha/dropout/target modules,
optimizer, learning rate, schedule, warm-up, weight decay, gradient clipping, per-device batch size, gradient
accumulation, epochs, evaluation/save interval, best-model metric, early stopping patience, bf16/tf32, seed,
image pixel limits, instruction prompt and prompt-token loss masking.
What may differ: data-loader order, library versions, and (for Azra 2-scaled) the exact CER implementation
used for eval_cer during training.

Usage
  python train_azra_lora_hf.py --regime azra1 --out runs/azra1 \
      --curated-images .../riqa-osmanlıca/images --curated-text .../riqa-osmanlıca/ottoman \
      --curated-manifest splits/riqa_curated_train_1418.txt \
      --pages-root .../page_level_data_set_2317_pages_for_fine-tuning_train_test_val
  python train_azra_lora_hf.py --regime azra2_matched --out runs/a2m --bootstrap-root .../ground_truth_line_based_dataset-arabic
  python train_azra_lora_hf.py --regime azra2_scaled  --out runs/a2s --bootstrap-root .../ground_truth_line_based_dataset-arabic
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "training_and_evaluation", "evaluation"))
from normalization_policy import clean_raw_output  # noqa: E402

PROMPT = open(os.path.join(REPO, "data_pipeline", "prompts", "vlm_instruction_prompt.txt"), encoding="utf-8").read().strip()
TC = json.load(open(os.path.join(REPO, "training_logs", "training_configurations.json"), encoding="utf-8"))
BASE = "sherif1313/Arabic-English-handwritten-OCR-v3"


def regime_config(name):
    if name == "azra2_matched":
        s = TC["azra2_matched"]["stated"]
        return {"lora": {"r": s["lora_r"], "lora_alpha": s["lora_alpha"], "lora_dropout": 0.05,
                         "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "qkv", "fc1", "fc2"]},
                "args": {"per_device_train_batch_size": s["per_device_train_batch_size"], "gradient_accumulation_steps": s["gradient_accumulation_steps"],
                         "learning_rate": s["learning_rate"], "num_train_epochs": s["num_train_epochs"], "lr_scheduler_type": "cosine",
                         "warmup_ratio": 0.05, "weight_decay": 0.01, "optim": "paged_adamw_8bit", "bf16": True,
                         "gradient_checkpointing": True, "seed": 42},
                "best_metric": None, "patience": None}
    c = TC[name]
    a = dict(c["training_args"])
    lora = {k: c["lora"][k] for k in ("r", "lora_alpha", "lora_dropout", "target_modules")}
    keep = ("per_device_train_batch_size", "gradient_accumulation_steps", "learning_rate", "lr_scheduler_type", "warmup_ratio",
            "weight_decay", "num_train_epochs", "optim", "bf16", "tf32", "gradient_checkpointing", "seed", "eval_steps",
            "save_steps", "max_grad_norm", "load_best_model_at_end")
    args = {k: a[k] for k in keep if k in a}
    es = c["trainer_state"]["early_stopping"] or {}
    return {"lora": lora, "args": args, "best_metric": a.get("metric_for_best_model"), "patience": es.get("early_stopping_patience")}


def line_pairs(img_dir, txt_dir, ids=None, txt_ext=(".gt.txt", ".txt")):
    out = []
    for fn in sorted(os.listdir(img_dir)):
        stem, ext = os.path.splitext(fn)
        if ext.lower() not in (".png", ".jpg", ".jpeg") or (ids is not None and stem not in ids):
            continue
        for e in txt_ext:
            tp = os.path.join(txt_dir, stem + e)
            if os.path.exists(tp):
                t = clean_raw_output(open(tp, encoding="utf-8", errors="ignore").read())
                if t:
                    out.append({"image": os.path.join(img_dir, fn), "text": t})
                break
    return out


def build_data(a, regime):
    if regime == "azra1":
        ids = set(x.strip() for x in open(a.curated_manifest, encoding="utf-8") if x.strip())
        cur = line_pairs(a.curated_images, a.curated_text, ids)
        pages = line_pairs(os.path.join(a.pages_root, "train", "images"), os.path.join(a.pages_root, "train", "annotations"))
        val = line_pairs(os.path.join(a.pages_root, "val", "images"), os.path.join(a.pages_root, "val", "annotations"))
        return cur + pages, val
    tr = line_pairs(os.path.join(a.bootstrap_root, "train"), os.path.join(a.bootstrap_root, "train"))
    va = line_pairs(os.path.join(a.bootstrap_root, "val"), os.path.join(a.bootstrap_root, "val"))
    return tr, va


class Collator:
    """Masks every token up to and including '<|im_start|>assistant\\n' (prompt-token loss masking)."""

    def __init__(self, proc):
        self.proc = proc
        self.marker = proc.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def __call__(self, batch):
        from PIL import Image
        imgs, texts = [], []
        for it in batch:
            img = Image.open(it["image"]).convert("RGB")
            imgs.append(img)
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]},
                    {"role": "assistant", "content": [{"type": "text", "text": it["text"]}]}]
            texts.append(self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
        enc = self.proc(text=texts, images=imgs, padding=True, return_tensors="pt")
        labels = enc["input_ids"].clone()
        m = len(self.marker)
        for i in range(labels.size(0)):
            seq = enc["input_ids"][i].tolist()
            start = next((j + m for j in range(len(seq) - m) if seq[j:j + m] == self.marker), None)
            labels[i, : (start if start is not None else labels.size(1))] = -100
            labels[i, enc["attention_mask"][i] == 0] = -100
        enc["labels"] = labels
        return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=["azra1", "azra2_matched", "azra2_scaled"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--curated-images"); ap.add_argument("--curated-text"); ap.add_argument("--curated-manifest")
    ap.add_argument("--pages-root"); ap.add_argument("--bootstrap-root")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved configuration and data sizes only")
    a = ap.parse_args()
    cfg = regime_config(a.regime)
    train, val = build_data(a, a.regime)
    print(json.dumps({"regime": a.regime, "train_items": len(train), "val_items": len(val), **cfg}, indent=1, default=str))
    if a.dry_run:
        return

    import torch
    from peft import LoraConfig, get_peft_model
    from rapidfuzz.distance import Levenshtein
    from transformers import (AutoProcessor, EarlyStoppingCallback, Qwen2_5_VLForConditionalGeneration, Trainer,
                              TrainingArguments)
    proc = AutoProcessor.from_pretrained(a.base, min_pixels=256 * 28 * 28, max_pixels=768 * 28 * 28, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.base, dtype=torch.bfloat16, trust_remote_code=True)
    if not model.config.tie_word_embeddings:  # Section 3.1 weight-tying repair
        model.lm_head.weight = model.get_input_embeddings().weight
        model.config.tie_word_embeddings = True
    model = get_peft_model(model, LoraConfig(bias="none", task_type="CAUSAL_LM", **cfg["lora"]))
    model.print_trainable_parameters()

    targs = dict(cfg["args"])
    targs.update(output_dir=a.out, remove_unused_columns=False, logging_steps=10, report_to=[])
    if cfg["best_metric"]:
        targs.update(eval_strategy="steps", save_strategy="steps", metric_for_best_model=cfg["best_metric"],
                     greater_is_better=False, load_best_model_at_end=True)
    else:
        targs.update(eval_strategy="no", save_strategy="epoch")

    class CERTrainer(Trainer):
        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            res = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
            if cfg["best_metric"] == "eval_cer":
                self.model.eval()
                ed = ln = 0
                for it in (eval_dataset or self.eval_dataset):
                    from PIL import Image
                    img = Image.open(it["image"]).convert("RGB")
                    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
                    t = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    x = proc(text=[t], images=[img], return_tensors="pt").to(self.model.device)
                    with torch.no_grad():
                        y = self.model.generate(**x, max_new_tokens=512, do_sample=False)
                    hyp = clean_raw_output(proc.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)[0])
                    ed += Levenshtein.distance(it["text"], hyp)
                    ln += len(it["text"])
                res["eval_cer"] = ed / max(ln, 1)
                self.log({"eval_cer": res["eval_cer"]})
            return res

    cbs = [EarlyStoppingCallback(early_stopping_patience=cfg["patience"])] if cfg["patience"] else []
    tr = CERTrainer(model=model, args=TrainingArguments(**targs), train_dataset=train, eval_dataset=val or None,
                    data_collator=Collator(proc), callbacks=cbs)
    tr.train()
    tr.save_model(os.path.join(a.out, "final_adapter"))


if __name__ == "__main__":
    main()
