#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
No-transfer CRNN+CTC controls and the TrOCR-Arabic zero-shot reference, on the same test sets as the VLMs.
Metrics printed here are corpus CER for monitoring only; reported values come from master_evaluation_suite.py.
1. TrOCR-Arabic (RayR1/trocr-base-arabic-handwritten): zero-shot evaluation on Riqa-157 and MAKHZAN-142
2. CRNN + BiLSTM + CTC (8.74M / 8.79M parameters, 7-layer CNN + 2-layer BiLSTM + CTC), trained from scratch:
   - Trained on 1,418 curated Riqa training lines -> evaluated on Riqa-157 & MAKHZAN-142
   - Trained jointly on the curated lines + the bootstrapped training lines -> evaluated on Riqa-157 & MAKHZAN-142

Runs safely in <10 GB VRAM on NVIDIA GB10 without affecting co-hosted services.
Cleans up downloaded HuggingFace TrOCR checkpoint on completion.
"""

import os, re, gc, json, time, math, shutil, random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import jiwer, sacrebleu
from PIL import Image, ImageFile
from huggingface_hub import snapshot_download
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_cosine_schedule_with_warmup

ImageFile.LOAD_TRUNCATED_IMAGES = True
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")

def clean_raw(text: str) -> str:
    if not text:
        return ""
    lines = [l.strip() for l in str(text).split("\n") if l.strip()]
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

def load_pairs_split(img_dir, txt_dir, gt_ext=".txt"):
    pairs = []
    for fn in sorted(os.listdir(img_dir)):
        if not fn.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        base = os.path.splitext(fn)[0]
        tp = os.path.join(txt_dir, base + gt_ext)
        if not os.path.exists(tp):
            tp = os.path.join(txt_dir, base + ".txt")
        if os.path.exists(tp):
            gt = clean_raw(open(tp, encoding="utf-8", errors="ignore").read())
            if gt:
                pairs.append({"id": base, "filename": fn, "image": os.path.join(img_dir, fn), "text": gt})
    return pairs

def load_pairs_flat(folder):
    pairs = []
    if not os.path.exists(folder):
        return pairs
    for e in sorted(os.scandir(folder), key=lambda x: x.name):
        if e.is_file() and e.name.lower().endswith((".png", ".jpg", ".jpeg")):
            base = os.path.splitext(e.name)[0]
            tp = os.path.join(folder, base + ".txt")
            if os.path.exists(tp):
                gt = clean_raw(open(tp, encoding="utf-8", errors="ignore").read())
                if gt:
                    pairs.append({"id": base, "filename": e.name, "image": e.path, "text": gt})
    return pairs

def save_eval_csv(pairs, preds, out_csv, meta_112=None, label=""):
    rows = []
    r_ed_tot, r_len_tot, n_ed_tot, n_len_tot = 0, 0, 0, 0
    for item, pred in zip(pairs, preds):
        gt = item["text"]
        pred = clean_raw(pred)
        ngt, npred = normalize_ottoman(gt), normalize_ottoman(pred)
        r_out = jiwer.process_characters(gt, pred) if gt and pred else None
        r_ed = (r_out.substitutions + r_out.deletions + r_out.insertions) if r_out else len(gt)
        n_out = jiwer.process_characters(ngt, npred) if ngt and npred else None
        n_ed = (n_out.substitutions + n_out.deletions + n_out.insertions) if n_out else len(ngt)
        r_ed_tot += r_ed; r_len_tot += len(gt)
        n_ed_tot += n_ed; n_len_tot += len(ngt)
        chrf = float(sacrebleu.sentence_chrf(pred, [gt], word_order=2).score) if gt and pred else 0.0
        row = {
            "sample_id": item["id"], "filename": item["filename"],
            "ground_truth": gt, "prediction": pred,
            "normalized_gt": ngt, "normalized_pred": npred,
            "raw_cer": round(r_ed/max(len(gt),1), 4),
            "norm_cer": round(n_ed/max(len(ngt),1), 4),
            "raw_chrf": round(chrf, 2),
        }
        if meta_112 is not None:
            row["is_in_112_set"] = bool(meta_112.get(item["id"], False))
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    res = {
        "corpus_raw_cer": r_ed_tot / max(r_len_tot, 1),
        "corpus_norm_cer": n_ed_tot / max(n_len_tot, 1),
        "mean_chrf": float(np.mean([r["raw_chrf"] for r in rows])),
    }
    print(f"  [{label}] C-RawCER={res['corpus_raw_cer']*100:.2f}%, C-NormCER={res['corpus_norm_cer']*100:.2f}%, chrF++={res['mean_chrf']:.2f}", flush=True)
    return res

# =============================================================================
# PART 1: TrOCR-Arabic zero-shot reference
# =============================================================================
@torch.no_grad()
def eval_trocr(model, processor, pairs, batch_size=16):
    model.eval()
    preds = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i : i + batch_size]
        imgs = [Image.open(x["image"]).convert("RGB") for x in chunk]
        pv = processor(images=imgs, return_tensors="pt").pixel_values.to("cuda")
        ids = model.generate(pv, max_new_tokens=160, num_beams=1)
        outs = processor.batch_decode(ids, skip_special_tokens=True)
        preds.extend(outs)
    return preds

def run_trocr_experiments(root, riqa_train, riqa_test, makh_test, meta_112):
    out_dir = f"{root}/outputs/trocr_baseline"
    os.makedirs(out_dir, exist_ok=True)
    m_dir = f"{root}/models/trocr_arabic"
    print("\n=== DOWNLOADING RayR1/trocr-base-arabic-handwritten ===", flush=True)
    snapshot_download("RayR1/trocr-base-arabic-handwritten", local_dir=m_dir)

    processor = TrOCRProcessor.from_pretrained(m_dir)
    model = VisionEncoderDecoderModel.from_pretrained(m_dir).to("cuda")
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id or processor.tokenizer.bos_token_id or 2
    model.config.pad_token_id = processor.tokenizer.pad_token_id or 0
    model.config.eos_token_id = processor.tokenizer.sep_token_id or processor.tokenizer.eos_token_id or 3

    # 1a. Zero-shot
    print("Evaluating TrOCR-Arabic Zero-Shot...", flush=True)
    p_r = eval_trocr(model, processor, riqa_test)
    p_m = eval_trocr(model, processor, makh_test)
    zs_r = save_eval_csv(riqa_test, p_r, f"{out_dir}/trocr_zeroshot_riqa157.csv", meta_112, "TrOCR_ZS_Riqa157")
    zs_m = save_eval_csv(makh_test, p_m, f"{out_dir}/trocr_zeroshot_makhzan142.csv", None, "TrOCR_ZS_MAKHZAN142")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(m_dir, ignore_errors=True)
    return {"zeroshot": {"riqa157": zs_r, "makhzan142": zs_m}}

# =============================================================================
# PART 2: CRNN + BiLSTM + CTC (Standard Arabic/Ottoman Line HTR Architecture)
# =============================================================================
class CRNN(nn.Module):
    """Standard 7-layer CNN + 2-layer BiLSTM + CTC head (~8.4M parameters, RTL input flipped horizontally)."""
    def __init__(self, num_classes: int, hidden_size: int = 256):
        super().__init__()
        # Input: (B, 1, 64, W) -> height reduced to 1, width reduced by /4
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2, 2),  # H=32, W/2
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2, 2),  # H=16, W/4
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),  # H=8, W/4
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),  # H=4, W/4
            nn.Conv2d(512, 512, (4, 1), 1, 0), nn.BatchNorm2d(512), nn.ReLU(True),  # H=1, W/4
        )
        self.rnn = nn.LSTM(512, hidden_size, num_layers=2, bidirectional=True, dropout=0.2, batch_first=False)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        # x: (B, 1, 64, W)
        feat = self.cnn(x).squeeze(2)  # (B, 512, W')
        feat = feat.permute(2, 0, 1)   # (T, B, 512)
        out, _ = self.rnn(feat)
        return self.fc(out)            # (T, B, C)

class CRNNDataset(Dataset):
    def __init__(self, pairs, char2idx, img_h=64, max_w=1024):
        self.pairs = pairs
        self.char2idx = char2idx
        self.img_h = img_h
        self.max_w = max_w

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        item = self.pairs[idx]
        try:
            im = Image.open(item["image"]).convert("L")
        except Exception:
            im = Image.new("L", (128, 64), 255)
        w, h = im.size
        nw = max(32, min(self.max_w, int(round(w * (self.img_h / max(h, 1))))))
        im = im.resize((nw, self.img_h), Image.Resampling.BILINEAR)
        # Flip horizontally so RTL Ottoman script reads left-to-right along time axis!
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        arr = (np.array(im, dtype=np.float32) / 255.0 - 0.5) / 0.5
        tgt = [self.char2idx[c] for c in item["text"] if c in self.char2idx]
        return torch.from_numpy(arr).unsqueeze(0), torch.tensor(tgt, dtype=torch.long)

def crnn_collate(batch):
    imgs, tgts = zip(*batch)
    max_w = max(im.size(2) for im in imgs)
    # Pad width to multiple of 4
    max_w = ((max_w + 3) // 4) * 4
    padded = torch.ones((len(imgs), 1, imgs[0].size(1), max_w), dtype=torch.float32)
    img_ws = []
    for i, im in enumerate(imgs):
        w = im.size(2)
        padded[i, :, :, :w] = im
        img_ws.append(w // 4)
    tgt_lens = torch.tensor([len(t) for t in tgts], dtype=torch.long)
    tgts_cat = torch.cat(tgts) if sum(len(t) for t in tgts) > 0 else torch.zeros(0, dtype=torch.long)
    return padded, tgts_cat, torch.tensor(img_ws, dtype=torch.long), tgt_lens

@torch.no_grad()
def eval_crnn(model, pairs, char2idx, idx2char):
    model.eval()
    ds = CRNNDataset(pairs, char2idx)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2, collate_fn=crnn_collate)
    preds = []
    for imgs, _, in_lens, _ in loader:
        imgs = imgs.to("cuda")
        logits = model(imgs)  # (T, B, C)
        argm = logits.argmax(dim=2).cpu().numpy()  # (T, B)
        for b in range(argm.shape[1]):
            seq = argm[: in_lens[b], b]
            out_chars = []
            prev = 0
            for c in seq:
                if c != 0 and c != prev:
                    out_chars.append(idx2char[int(c)])
                prev = c
            preds.append("".join(out_chars))
    return preds

def train_and_eval_crnn(train_pairs, riqa_test, makh_test, meta_112, out_dir, tag, epochs=25, lr=1e-3, batch_size=32):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    chars = sorted(set(c for p in train_pairs for c in p["text"]))
    char2idx = {c: i + 1 for i, c in enumerate(chars)}  # 0 = CTC blank
    idx2char = {i + 1: c for i, c in enumerate(chars)}

    model = CRNN(num_classes=len(chars) + 1, hidden_size=256).to("cuda")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== TRAINING CRNN+BiLSTM+CTC [{tag}] | samples={len(train_pairs)}, vocab={len(chars)+1}, params={n_params/1e6:.2f}M, epochs={epochs} ===", flush=True)

    ds = CRNNDataset(train_pairs, char2idx)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, collate_fn=crnn_collate, pin_memory=True)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot_l, n_b = 0.0, 0
        for imgs, tgts, in_lens, tgt_lens in loader:
            if (tgt_lens == 0).any():
                continue
            imgs = imgs.to("cuda", non_blocking=True)
            tgts = tgts.to("cuda", non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(imgs)
                log_probs = nn.functional.log_softmax(logits.float(), dim=2)
                loss = ctc(log_probs, tgts, in_lens, tgt_lens)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                tot_l += loss.item()
                n_b += 1
        sched.step()
        if ep in (1, 5, 10, 15, 20, epochs):
            print(f"  [{tag}] ep {ep}/{epochs} | ctc_loss={tot_l/max(n_b,1):.4f} | {time.time()-t0:.1f}s", flush=True)

    p_r = eval_crnn(model, riqa_test, char2idx, idx2char)
    p_m = eval_crnn(model, makh_test, char2idx, idx2char)
    res_r = save_eval_csv(riqa_test, p_r, f"{out_dir}/{tag}_riqa157.csv", meta_112, f"{tag}_Riqa157")
    res_m = save_eval_csv(makh_test, p_m, f"{out_dir}/{tag}_makhzan142.csv", None, f"{tag}_MAKHZAN142")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"params": n_params, "vocab_size": len(chars) + 1, "epochs": epochs, "riqa157": res_r, "makhzan142": res_m}

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/libai/tmp_ijdar_rev3", help="working directory used in the executed run")
    root = ap.parse_args().root
    riqa_train = load_pairs_split(f"{root}/data/bundle/riqa_train_1418/images", f"{root}/data/bundle/riqa_train_1418/ottoman", ".txt")
    riqa_test = load_pairs_split(f"{root}/data/bundle/riqa_test_157/images", f"{root}/data/bundle/riqa_test_157/ottoman", ".txt")
    makh_test = load_pairs_split(f"{root}/data/bundle/makhzan_test_142/images", f"{root}/data/bundle/makhzan_test_142/ground_truth", ".gt.txt")
    meta_112 = {x["key"]: x["is_in_112_set"] for x in json.load(open(f"{root}/data/bundle/riqa_test_157/meta.json", encoding="utf-8"))}
    bs_train = load_pairs_flat(f"{root}/data/ground_truth_line_based_dataset/train")

    summary = {}
    summary["trocr"] = run_trocr_experiments(root, riqa_train, riqa_test, makh_test, meta_112)

    out_crnn = f"{root}/outputs/crnn_baseline"
    summary["crnn_curated"] = train_and_eval_crnn(riqa_train, riqa_test, makh_test, meta_112, out_crnn, "crnn_curated", epochs=40, lr=1e-3, batch_size=32)
    if len(bs_train) > 0:
        summary["crnn_joint"] = train_and_eval_crnn(riqa_train + bs_train, riqa_test, makh_test, meta_112, out_crnn, "crnn_joint", epochs=15, lr=1e-3, batch_size=64)

    with open(f"{root}/outputs/crnn_trocr_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nALL CRNN & TrOCR BASELINES COMPLETE!", json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
