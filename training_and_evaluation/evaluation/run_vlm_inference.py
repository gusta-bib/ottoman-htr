#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_vlm_inference.py - produce a prediction CSV for one VLM on one test set.

The decoding code is the one executed for Azra 1 -> Continued and Azra Joint
(train_eval_azra_continued_and_joint.py, function evaluate_benchmark): greedy decoding,
max_new_tokens = 512, image min/max pixels 256*28*28 / 768*28*28 by default, and an instruction prompt file
(default data_pipeline/prompts/vlm_instruction_prompt.txt; per-model prompts and pixel limits in
training_logs/training_configurations.json and data_pipeline/prompts/README.md).  The released prediction CSVs of the
earlier runs (Vanilla Qwen, sherif1313 tied/untied, Azra 1, Azra 2-matched, Azra 2-scaled)
were produced by earlier per-model scripts with each model's own prompt and pixel limits (the executed
Azra 1 and Azra 2-scaled evaluation cells are in executed/); their line-averaged printouts are not used.  This script writes predictions ONLY;
every metric is computed by master_evaluation_suite.py (or evaluate_external_gold.py).

Examples
  # Azra 1 on Riqa-157 (base weights + LoRA adapter, weight tying repaired)
  python run_vlm_inference.py --base sherif1313/Arabic-English-handwritten-OCR-v3 --tie \
      --adapter path/to/azra1_adapter --images test_data/Riqa_157_test_set/images \
      --out evaluation_results/riqa_157/azra1_rerun.csv
  # untied control: omit --tie
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from normalization_policy import clean_raw_output  # noqa: E402

PROMPT = open(os.path.join(REPO, "data_pipeline", "prompts", "vlm_instruction_prompt.txt"), encoding="utf-8").read().strip()


def load(base, adapter=None, tie=False, min_pixels=256 * 28 * 28, max_pixels=768 * 28 * 28):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(base, min_pixels=min_pixels, max_pixels=max_pixels, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(base, dtype=torch.bfloat16, device_map={"": 0},
                                                               trust_remote_code=True, attn_implementation="sdpa")
    if tie and not model.config.tie_word_embeddings:
        emb = model.get_input_embeddings().weight
        if emb.shape == model.lm_head.weight.shape:
            model.lm_head.weight = emb
            model.config.tie_word_embeddings = True
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, proc


def predict(model, proc, image_path, max_new_tokens=512, prompt=None):
    import torch
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt or PROMPT}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[img], padding=False, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             eos_token_id=proc.tokenizer.eos_token_id,
                             pad_token_id=proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id)
    return clean_raw_output(proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--tie", action="store_true", help="repair tie_word_embeddings (Section 3.1)")
    ap.add_argument("--images", required=True, help="directory of line images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--prompt-file", default=os.path.join(REPO, "data_pipeline", "prompts", "vlm_instruction_prompt.txt"),
                    help="instruction prompt; Azra 1 and Azra 2-scaled used vlm_instruction_prompt_two_sentence.txt")
    ap.add_argument("--min-pixels", type=int, default=256 * 28 * 28)
    ap.add_argument("--max-pixels", type=int, default=768 * 28 * 28, help="Azra 2-scaled: --min-pixels 3136 --max-pixels 200704")
    a = ap.parse_args()
    prompt = open(a.prompt_file, encoding="utf-8").read().strip()
    model, proc = load(a.base, a.adapter, a.tie, a.min_pixels, a.max_pixels)
    rows = []
    for fn in sorted(f for f in os.listdir(a.images) if f.lower().endswith((".png", ".jpg", ".jpeg"))):
        rows.append({"sample_id": os.path.splitext(fn)[0], "filename": fn,
                     "prediction": predict(model, proc, os.path.join(a.images, fn), a.max_new_tokens, prompt)})
        print(f"{len(rows)}\t{fn}", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
