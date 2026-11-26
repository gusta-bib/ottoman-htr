#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Empirical Threshold Sensitivity Sweep (0.50-0.80, R3.6 & R5.M3)
AND Automatic AHDoc + Azra 1 Full-Page Evaluation across 30 YÖK pages (R5.M6 step 3).
"""

import os, re, json, time, difflib
import torch
import numpy as np
import jiwer
from PIL import Image, ImageFile
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

ImageFile.LOAD_TRUNCATED_IMAGES = True
PROMPT_TEXT = "Aşağıdaki görselde yer alan Osmanlı Türkçesi (Riqa hattı) el yazısı metnin birebir transkripsiyonunu yazınız:"
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
GARBAGE_PATTERNS = [r"^[\s\.\,\-\:\;\!\?]*$", r"^(.)\1{4,}$"]

def is_garbage(text: str) -> bool:
    t = text.strip()
    if len(t) < 10:
        return True
    return any(re.match(p, t) for p in GARBAGE_PATTERNS)

def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()

def normalize_ottoman(text: str) -> str:
    t = clean_text(text)
    if not t:
        return ""
    t = t.replace("\u064a", "\u06cc").replace("\u0649", "\u06cc")
    t = t.replace("\u0643", "\u06a9").replace("\u06ad", "\u06a9")
    t = DIACRITICS_RE.sub("", t)
    t = t.replace("\u200c", "").replace("\u200d", "")
    return re.sub(r"\s+", " ", t).strip()

def align_lines_to_page(preds, page_ref, min_ratio=0.60, window_lookahead=40):
    gt_words = clean_text(page_ref).split()
    cur = 0
    results = []
    for idx, pred in enumerate(preds):
        pc = clean_text(pred)
        if not pc or is_garbage(pc):
            results.append({"idx": idx, "status": "GARBAGE", "ratio": 0.0, "matched": None})
            continue
        plen = len(pc.split())
        best_r, best_s, best_l, best_t = 0.0, -1, 0, ""
        lim = min(cur + window_lookahead, len(gt_words))
        for start in range(cur, lim):
            min_l = max(1, plen - 3)
            max_l = plen + 5
            for length in range(min_l, max_l):
                if start + length > len(gt_words):
                    break
                cand = " ".join(gt_words[start : start + length])
                r = difflib.SequenceMatcher(None, pc, cand).ratio()
                if r > best_r:
                    best_r, best_s, best_l, best_t = r, start, length, cand
        if best_r >= min_ratio:
            results.append({"idx": idx, "status": "ACCEPTED", "ratio": round(best_r, 4), "matched": best_t})
            cur = best_s + best_l
        else:
            results.append({"idx": idx, "status": "REJECTED", "ratio": round(best_r, 4), "matched": None})
    return results

@torch.no_grad()
def infer_batch(model, processor, img_paths, batch_size=8):
    preds = []
    for i in range(0, len(img_paths), batch_size):
        chunk = img_paths[i : i + batch_size]
        imgs, texts = [], []
        for p in chunk:
            try:
                im = Image.open(p).convert("RGB")
            except Exception:
                im = Image.new("RGB", (224, 32), (255, 255, 255))
            imgs.append(im)
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT_TEXT}]}]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda")
        gen = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            repetition_penalty=1.15,
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else processor.tokenizer.eos_token_id,
        )
        gen_tok = gen[:, inputs.input_ids.shape[1]:]
        outs = processor.batch_decode(gen_tok, skip_special_tokens=True)
        preds.extend([clean_text(o) for o in outs])
    return preds

def main():
    root = "/home/libai/tmp_ijdar_rev3"
    base_path = f"{root}/models/sherif1313"
    adapter_path = f"{root}/data/bundle/azra1_adapter"
    ta_dir = f"{root}/data/thresh_audit"
    out_dir = f"{root}/outputs/thresh_sensitivity"
    os.makedirs(out_dir, exist_ok=True)

    processor = AutoProcessor.from_pretrained(base_path, min_pixels=256*28*28, max_pixels=768*28*28, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(base_path, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True, attn_implementation="sdpa")
    if not model.config.tie_word_embeddings:
        ew = model.model.language_model.embed_tokens.weight if hasattr(model.model, "language_model") else model.model.embed_tokens.weight
        model.lm_head.weight = ew
        model.config.tie_word_embeddings = True
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    # 1. Run Azra 1 on the 300 audited lines to get each audited pair's alignment ratio
    audit_idx = json.load(open(f"{ta_dir}/audit_300/index.json", encoding="utf-8"))
    audit_imgs = [f"{ta_dir}/audit_300/images/{x['line_id']}.png" for x in audit_idx]
    t0 = time.time()
    print(f"Running Azra 1 on 300 audited lines...", flush=True)
    audit_preds = infer_batch(model, processor, audit_imgs, batch_size=8)
    print(f"Done 300 audit lines in {time.time()-t0:.1f}s", flush=True)

    for x, pred in zip(audit_idx, audit_preds):
        x["azra1_draft"] = pred
        x["ratio_vs_pseudo"] = round(difflib.SequenceMatcher(None, clean_text(pred), clean_text(x["pseudo_label"])).ratio(), 4)

    thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.80]
    audit_strat = {}
    for th in thresholds:
        sub = [x for x in audit_idx if x["ratio_vs_pseudo"] >= th]
        scores = [x["score"] for x in sub if x["score"] is not None]
        audit_strat[str(th)] = {
            "n_retained_of_300": len(sub),
            "pct_of_300": round(len(sub) * 100.0 / len(audit_idx), 2),
            "mean_rubric_score": round(float(np.mean(scores)), 2) if scores else None,
            "pct_ge_75": round(sum(1 for s in scores if s >= 75) * 100.0 / len(scores), 2) if scores else None,
            "pct_100": round(sum(1 for s in scores if s == 100) * 100.0 / len(scores), 2) if scores else None,
            "pct_0_unusable": round(sum(1 for s in scores if s == 0) * 100.0 / len(scores), 2) if scores else None,
        }

    # 2. Run Azra 1 on the 30 sampled YÖK pages' AHDoc crops -> threshold sweep + full-page AHDoc+Azra1 CER (R5.M6 step 3!)
    tp_meta = json.load(open(f"{ta_dir}/thresh_pages_meta.json", encoding="utf-8"))
    all_crop_fns = []
    page_slices = []
    for pid, fns in tp_meta.items():
        start = len(all_crop_fns)
        all_crop_fns.extend(fns)
        page_slices.append((pid, start, len(all_crop_fns)))

    print(f"Running Azra 1 on {len(all_crop_fns)} AHDoc crops across {len(tp_meta)} YÖK pages...", flush=True)
    t1 = time.time()
    crop_paths = [f"{ta_dir}/thresh_crops/{fn}" for fn in all_crop_fns]
    crop_preds = infer_batch(model, processor, crop_paths, batch_size=8)
    print(f"Done {len(all_crop_fns)} crops in {time.time()-t1:.1f}s", flush=True)

    # 2a. Automatic AHDoc + Azra 1 Full-Page Evaluation (R5.M6 step 3)
    page_raw_ed, page_raw_len, page_norm_ed, page_norm_len = 0, 0, 0, 0
    per_page_cers = []
    for pid, s, e in page_slices:
        ref_path = f"{ta_dir}/page_refs/{pid}.txt"
        if not os.path.exists(ref_path):
            continue
        ref_txt = clean_text(open(ref_path, encoding="utf-8", errors="ignore").read())
        # Concatenate non-garbage AHDoc line predictions in reading order
        pred_lines = [p for p in crop_preds[s:e] if p and not is_garbage(p)]
        pred_page = clean_text(" ".join(pred_lines))
        if not ref_txt:
            continue
        r_out = jiwer.process_characters(ref_txt, pred_page) if pred_page else None
        r_ed = (r_out.substitutions + r_out.deletions + r_out.insertions) if r_out else len(ref_txt)
        nref, npred = normalize_ottoman(ref_txt), normalize_ottoman(pred_page)
        n_out = jiwer.process_characters(nref, npred) if npred else None
        n_ed = (n_out.substitutions + n_out.deletions + n_out.insertions) if n_out else len(nref)
        page_raw_ed += r_ed; page_raw_len += len(ref_txt)
        page_norm_ed += n_ed; page_norm_len += len(nref)
        per_page_cers.append({"page_id": pid, "n_crops": e - s, "n_kept_lines": len(pred_lines), "raw_cer": round(r_ed/len(ref_txt), 4), "norm_cer": round(n_ed/len(nref), 4)})

    auto_page_eval = {
        "n_pages": len(per_page_cers),
        "total_crops": len(all_crop_fns),
        "corpus_raw_cer": round(page_raw_ed / max(page_raw_len, 1), 4),
        "corpus_norm_cer": round(page_norm_ed / max(page_norm_len, 1), 4),
        "mean_page_raw_cer": round(float(np.mean([x["raw_cer"] for x in per_page_cers])), 4),
        "median_page_raw_cer": round(float(np.median([x["raw_cer"] for x in per_page_cers])), 4),
        "pages": per_page_cers,
    }
    print("AUTO AHDOC + AZRA 1 FULL-PAGE EVAL (30 pages):", json.dumps({k: v for k, v in auto_page_eval.items() if k != "pages"}, indent=2), flush=True)

    # 2b. Threshold sensitivity sweep 0.50..0.80
    sweep_summary = {}
    for th in thresholds:
        n_tot, n_acc = 0, 0
        acc_ratios = []
        for pid, s, e in page_slices:
            ref_path = f"{ta_dir}/page_refs/{pid}.txt"
            if not os.path.exists(ref_path):
                continue
            ref_txt = open(ref_path, encoding="utf-8", errors="ignore").read()
            res = align_lines_to_page(crop_preds[s:e], ref_txt, min_ratio=th)
            n_tot += len(res)
            n_acc += sum(1 for r in res if r["status"] == "ACCEPTED")
            acc_ratios.extend(r["ratio"] for r in res if r["status"] == "ACCEPTED")
        pct = n_acc * 100.0 / max(n_tot, 1)
        sweep_summary[str(th)] = {
            "sample_total_crops": n_tot,
            "sample_retained": n_acc,
            "sample_pct_retained": round(pct, 2),
            "projected_of_112714": int(round(112714 * pct / 100.0)),
            "mean_accepted_ratio": round(float(np.mean(acc_ratios)), 4) if acc_ratios else None,
        }

    result = {"audit_stratified": audit_strat, "page_sweep_30pages": sweep_summary, "auto_ahdoc_fullpage_30": auto_page_eval}
    with open(f"{out_dir}/threshold_sensitivity_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(f"{out_dir}/audit_300_with_ratios.json", "w", encoding="utf-8") as f:
        json.dump(audit_idx, f, indent=2, ensure_ascii=False)
    print("THRESHOLD SWEEP RESULTS:", json.dumps(sweep_summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
