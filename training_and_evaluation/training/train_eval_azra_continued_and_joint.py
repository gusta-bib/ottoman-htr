#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Executed training-and-evaluation script of the Azra 1 -> Continued and Azra Joint regimes (single GPU, bf16).
Launched with: --mode both|joint --epochs_cont 1 --epochs_joint 1 --batch_size 2 --grad_accum 8
(effective batch 16; see training_logs/training_configurations.json).

Experiments:
  1. azra1_continued: Azra 1 LoRA adapter continued on the bootstrapped training lines (LR=5e-6, 1 epoch)
  2. azra_joint     : new LoRA (r=16, alpha=32, LR=1e-5, 1 epoch) trained on the curated training lines
                      plus the bootstrapped training lines (the directory holds 23,071 image/text pairs;
                      the two failed_lines_log*.txt files in it are not images and are not loaded)
The metrics printed during training are for monitoring only; reported values come from
master_evaluation_suite.py applied to the prediction CSVs this script writes.

Both evaluated identically on Riqa-157 (Primary), Riqa-112 (Conditional), and MAKHZAN-142
with greedy decoding (do_sample=False, max_new_tokens=512).
"""

import os
import sys
import gc
import re
import json
import time
import math
import random
import argparse
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFile
import pandas as pd
import numpy as np
import jiwer
import sacrebleu
from tqdm import tqdm
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, PeftModel

ImageFile.LOAD_TRUNCATED_IMAGES = True

PROMPT_TEXT = "Aşağıdaki görselde yer alan Osmanlı Türkçesi (Riqa hattı) el yazısı metnin birebir transkripsiyonunu yazınız:"
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "qkv", "fc1", "fc2",
]

DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")

def clean_raw(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<reasoning>.*?</reasoning>", "", text, flags=re.DOTALL)
    text = text.replace("</think>", "").replace("<think>", "")
    text = text.replace("</reasoning>", "").replace("<reasoning>", "")
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    return " ".join(lines).strip()

def normalize_ottoman(text: str) -> str:
    text = clean_raw(text)
    if not text:
        return ""
    text = text.replace("\u064a", "\u06cc").replace("\u0649", "\u06cc")
    text = text.replace("\u0643", "\u06a9").replace("\u06ad", "\u06a9")
    text = DIACRITICS_RE.sub("", text)
    text = text.replace("\u200c", "").replace("\u200d", "")
    return re.sub(r"\s+", " ", text).strip()

def load_pairs_flat(folder: str):
    """Loads (image, txt) pairs from a flat directory like ground_truth_line_based_dataset/train."""
    pairs = []
    if not os.path.exists(folder):
        return pairs
    entries = sorted(e.name for e in os.scandir(folder) if e.is_file() and e.name.lower().endswith((".png", ".jpg", ".jpeg")))
    for fn in entries:
        img_p = os.path.join(folder, fn)
        base = os.path.splitext(fn)[0]
        txt_p = os.path.join(folder, base + ".txt")
        if os.path.exists(txt_p):
            txt = open(txt_p, "r", encoding="utf-8", errors="ignore").read().strip()
            if txt:
                pairs.append({"image": img_p, "text": txt, "id": base})
    return pairs

def load_pairs_split_dirs(img_dir: str, txt_dir: str, gt_ext=".txt"):
    pairs = []
    entries = sorted(e.name for e in os.scandir(img_dir) if e.is_file() and e.name.lower().endswith((".png", ".jpg", ".jpeg")))
    for fn in entries:
        img_p = os.path.join(img_dir, fn)
        base = os.path.splitext(fn)[0]
        txt_p = os.path.join(txt_dir, base + gt_ext)
        if not os.path.exists(txt_p):
            txt_p = os.path.join(txt_dir, base + ".txt")
        if os.path.exists(txt_p):
            txt = open(txt_p, "r", encoding="utf-8", errors="ignore").read().strip()
            if txt:
                pairs.append({"image": img_p, "text": txt, "id": base, "filename": fn})
    return pairs

class HTRLineDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

class PromptMaskCollator:
    def __init__(self, processor, max_length=512):
        self.processor = processor
        self.max_length = max_length
        # Find assistant header token sequence once
        self.assistant_marker = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def __call__(self, batch):
        images = []
        texts = []
        for item in batch:
            try:
                img = Image.open(item["image"]).convert("RGB")
            except Exception:
                img = Image.new("RGB", (224, 32), (255, 255, 255))
            images.append(img)
            msgs = [
                {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT_TEXT}]},
                {"role": "assistant", "content": [{"type": "text", "text": item["text"]}]},
            ]
            texts.append(self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))

        enc = self.processor(
            text=texts,
            images=images,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        labels = enc["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id
        marker = self.assistant_marker
        mlen = len(marker)

        for i in range(labels.size(0)):
            seq = enc["input_ids"][i].tolist()
            # Mask everything up through "<|im_start|>assistant\n"
            start_idx = -1
            for j in range(len(seq) - mlen):
                if seq[j : j + mlen] == marker:
                    start_idx = j + mlen
                    break
            if start_idx != -1:
                labels[i, :start_idx] = -100
            else:
                labels[i, :] = -100
            if pad_id is not None:
                labels[i, enc["input_ids"][i] == pad_id] = -100

        enc["labels"] = labels
        return enc

def load_base_tied(base_model_path: str):
    processor = AutoProcessor.from_pretrained(
        base_model_path,
        min_pixels=256 * 28 * 28,
        max_pixels=768 * 28 * 28,
        trust_remote_code=True,
    )
    if hasattr(processor, "image_processor"):
        processor.image_processor.min_pixels = 256 * 28 * 28
        processor.image_processor.max_pixels = 768 * 28 * 28

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_model_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    # Apply tie_word_embeddings fix (Section 3.1)
    if not model.config.tie_word_embeddings:
        embed_weight = None
        if hasattr(model.model, "language_model") and hasattr(model.model.language_model, "embed_tokens"):
            embed_weight = model.model.language_model.embed_tokens.weight
        elif hasattr(model.model, "embed_tokens"):
            embed_weight = model.model.embed_tokens.weight
        elif hasattr(model, "get_input_embeddings"):
            embed_weight = model.get_input_embeddings().weight
        if embed_weight is not None and embed_weight.shape == model.lm_head.weight.shape:
            model.lm_head.weight = embed_weight
            model.config.tie_word_embeddings = True
            print("Applied weight-tying fix: lm_head.weight = embed_tokens.weight", flush=True)
    return model, processor

@torch.no_grad()
def evaluate_benchmark(model, processor, pairs, out_csv, meta_112=None, desc="Eval"):
    model.eval()
    rows = []
    tot_raw_ed, tot_raw_len = 0, 0
    tot_norm_ed, tot_norm_len = 0, 0
    t0 = time.time()

    for idx, item in enumerate(pairs):
        try:
            img = Image.open(item["image"]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 32), (255, 255, 255))

        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT_TEXT}]}]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], padding=False, return_tensors="pt").to("cuda")
        gen = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else processor.tokenizer.eos_token_id,
        )
        gen_tok = gen[:, inputs.input_ids.shape[1]:]
        pred = clean_raw(processor.batch_decode(gen_tok, skip_special_tokens=True)[0])
        gt = clean_raw(item["text"])

        ngt, npred = normalize_ottoman(gt), normalize_ottoman(pred)
        r_out = jiwer.process_characters(gt, pred) if gt and pred else None
        r_ed = (r_out.substitutions + r_out.deletions + r_out.insertions) if r_out else len(gt)
        n_out = jiwer.process_characters(ngt, npred) if ngt and npred else None
        n_ed = (n_out.substitutions + n_out.deletions + n_out.insertions) if n_out else len(ngt)

        tot_raw_ed += r_ed
        tot_raw_len += len(gt)
        tot_norm_ed += n_ed
        tot_norm_len += len(ngt)

        raw_cer = r_ed / len(gt) if len(gt) > 0 else 0.0
        norm_cer = n_ed / len(ngt) if len(ngt) > 0 else 0.0
        raw_chrf = float(sacrebleu.sentence_chrf(pred, [gt], word_order=2).score) if gt and pred else 0.0

        row = {
            "sample_id": item["id"],
            "filename": item.get("filename", item["id"] + ".png"),
            "ground_truth": gt,
            "prediction": pred,
            "normalized_gt": ngt,
            "normalized_pred": npred,
            "raw_cer": round(raw_cer, 4),
            "norm_cer": round(norm_cer, 4),
            "raw_chrf": round(raw_chrf, 2),
        }
        if meta_112 is not None:
            row["is_in_112_set"] = bool(meta_112.get(item["id"], False))
        rows.append(row)
        if (idx + 1) % 50 == 0 or (idx + 1) == len(pairs):
            print(f"  [{desc}] {idx+1}/{len(pairs)} | running C-RawCER={tot_raw_ed/max(tot_raw_len,1)*100:.2f}% | C-NormCER={tot_norm_ed/max(tot_norm_len,1)*100:.2f}% | {time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    res = {
        "n": len(pairs),
        "corpus_raw_cer": tot_raw_ed / max(tot_raw_len, 1),
        "corpus_norm_cer": tot_norm_ed / max(tot_norm_len, 1),
        "mean_chrf": float(df["raw_chrf"].mean()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"  DONE [{desc}]: C-RawCER={res['corpus_raw_cer']*100:.2f}%, C-NormCER={res['corpus_norm_cer']*100:.2f}%, chrF++={res['mean_chrf']:.2f}", flush=True)
    return res

def train_loop(model, processor, train_samples, lr, epochs, batch_size, grad_accum, out_dir, riqa_test, makhzan_test, meta_112, tag, seed=42, mid_eval_step=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Disable gradient checkpointing for ~35% faster throughput on the training GPU (uses ~14-16GB of 40GB free)
    model.config.use_cache = False

    ds = HTRLineDataset(train_samples)
    collator = PromptMaskCollator(processor, max_length=512)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, collate_fn=collator, pin_memory=True)

    steps_per_epoch = math.ceil(len(loader) / grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(0.05 * total_steps)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    print(f"\n=== START TRAINING [{tag}] ===", flush=True)
    print(f"  samples={len(train_samples)}, epochs={epochs}, bs={batch_size}, ga={grad_accum}, eff_bs={batch_size*grad_accum}, steps/ep={steps_per_epoch}, total_steps={total_steps}, lr={lr}", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    global_step = 0
    history = []
    t_start = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        model.config.use_cache = False
        optimizer.zero_grad()
        running_loss = 0.0
        loss_count = 0
        ep_t0 = time.time()

        for step_idx, batch in enumerate(loader, 1):
            batch = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(**batch)
                loss = outputs.loss / grad_accum
            loss.backward()
            running_loss += outputs.loss.item()
            loss_count += 1

            if step_idx % grad_accum == 0 or step_idx == len(loader):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 50 == 0 or global_step == 10:
                    elapsed = time.time() - ep_t0
                    avg_l = running_loss / max(loss_count, 1)
                    sp_s = global_step / max(time.time() - t_start, 1e-6)
                    rem_min = (total_steps - global_step) / max(sp_s, 1e-6) / 60.0
                    mem_gb = torch.cuda.max_memory_allocated() / 1e9
                    print(f"  [{tag}] ep {ep}/{epochs} step {global_step}/{total_steps} | loss={avg_l:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | peak_mem={mem_gb:.2f}GB | ETA={rem_min:.1f}m", flush=True)
                    running_loss = 0.0
                    loss_count = 0

                if mid_eval_step and global_step == mid_eval_step:
                    model.config.use_cache = True
                    r_mid = evaluate_benchmark(model, processor, riqa_test, os.path.join(out_dir, f"{tag}_step{global_step}_riqa157.csv"), meta_112=meta_112, desc=f"{tag}_s{global_step}_Riqa157")
                    m_mid = evaluate_benchmark(model, processor, makhzan_test, os.path.join(out_dir, f"{tag}_step{global_step}_makhzan142.csv"), desc=f"{tag}_s{global_step}_MAKHZAN142")
                    history.append({"epoch": round(global_step/steps_per_epoch, 2), "global_step": global_step, "riqa157": r_mid, "makhzan142": m_mid, "elapsed_min": round((time.time()-t_start)/60.0, 2)})
                    with open(os.path.join(out_dir, f"{tag}_history.json"), "w", encoding="utf-8") as f:
                        json.dump(history, f, indent=2, ensure_ascii=False)
                    model.train()
                    model.config.use_cache = False

        # Save adapter & evaluate at end of each epoch
        ep_dir = os.path.join(out_dir, f"epoch_{ep}")
        os.makedirs(ep_dir, exist_ok=True)
        model.save_pretrained(ep_dir)

        model.config.use_cache = True
        r_res = evaluate_benchmark(model, processor, riqa_test, os.path.join(out_dir, f"{tag}_ep{ep}_riqa157.csv"), meta_112=meta_112, desc=f"{tag}_ep{ep}_Riqa157")
        m_res = evaluate_benchmark(model, processor, makhzan_test, os.path.join(out_dir, f"{tag}_ep{ep}_makhzan142.csv"), desc=f"{tag}_ep{ep}_MAKHZAN142")
        history.append({"epoch": ep, "global_step": global_step, "riqa157": r_res, "makhzan142": m_res, "elapsed_min": round((time.time()-t_start)/60.0, 2)})
        with open(os.path.join(out_dir, f"{tag}_history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

    return history

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["continued", "joint", "both"], default="both")
    parser.add_argument("--epochs_cont", type=int, default=1)
    parser.add_argument("--epochs_joint", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--root", default="/home/libai/tmp_ijdar_rev3")
    args = parser.parse_args()

    parser2 = argparse.ArgumentParser(add_help=False)
    parser2.add_argument("--root", default="/home/libai/tmp_ijdar_rev3")
    root = parser2.parse_known_args()[0].root
    base_model_path = f"{root}/models/sherif1313"
    azra1_adapter_path = f"{root}/data/bundle/azra1_adapter"
    bs_train_dir = f"{root}/data/ground_truth_line_based_dataset/train"
    riqa_train_img = f"{root}/data/bundle/riqa_train_1418/images"
    riqa_train_txt = f"{root}/data/bundle/riqa_train_1418/ottoman"
    riqa_test_img = f"{root}/data/bundle/riqa_test_157/images"
    riqa_test_txt = f"{root}/data/bundle/riqa_test_157/ottoman"
    riqa_test_meta = json.load(open(f"{root}/data/bundle/riqa_test_157/meta.json", encoding="utf-8"))
    meta_112 = {x["key"]: x["is_in_112_set"] for x in riqa_test_meta}
    makhzan_img = f"{root}/data/bundle/makhzan_test_142/images"
    makhzan_txt = f"{root}/data/bundle/makhzan_test_142/ground_truth"

    bs_train = load_pairs_flat(bs_train_dir)
    riqa_train = load_pairs_split_dirs(riqa_train_img, riqa_train_txt, ".txt")
    riqa_test = load_pairs_split_dirs(riqa_test_img, riqa_test_txt, ".txt")
    makhzan_test = load_pairs_split_dirs(makhzan_img, makhzan_txt, ".gt.txt")

    print(f"Loaded datasets: bs_train={len(bs_train)}, riqa_train={len(riqa_train)}, riqa_test={len(riqa_test)}, makhzan_test={len(makhzan_test)}", flush=True)

    if args.mode in ("continued", "both"):
        model, processor = load_base_tied(base_model_path)
        model = PeftModel.from_pretrained(model, azra1_adapter_path, is_trainable=True)
        model.print_trainable_parameters()
        train_loop(
            model, processor, bs_train,
            lr=5e-6, epochs=args.epochs_cont, batch_size=args.batch_size, grad_accum=args.grad_accum,
            out_dir=f"{root}/outputs/azra1_continued",
            riqa_test=riqa_test, makhzan_test=makhzan_test, meta_112=meta_112,
            tag="azra1_continued", seed=42, mid_eval_step=721,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    if args.mode in ("joint", "both"):
        model, processor = load_base_tied(base_model_path)
        lora_cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=TARGET_MODULES, bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
        joint_samples = riqa_train + bs_train
        train_loop(
            model, processor, joint_samples,
            lr=1e-5, epochs=args.epochs_joint, batch_size=args.batch_size, grad_accum=args.grad_accum,
            out_dir=f"{root}/outputs/azra_joint",
            riqa_test=riqa_test, makhzan_test=makhzan_test, meta_112=meta_112,
            tag="azra_joint", seed=42, mid_eval_step=1070,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    print("ALL R5.M1 EXPERIMENTS COMPLETED!", flush=True)

if __name__ == "__main__":
    main()
