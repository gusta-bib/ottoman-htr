#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Segmentation quality audit (manuscript Section 3.2.1, Table D3).

Two modes, both computed - nothing is printed from constants:
  --gt GT.json --pred PRED.json   match annotated line boxes with detector boxes page by page
                                  (one-to-one Hungarian matching on IoU, threshold 0.50) and write a
                                  per-page CSV with the same columns as
                                  audit_data/segmentation_20pages_per_page_results.csv
  --per-page CSV                  recompute the corpus precision / recall / F1 from a per-page CSV
                                  (the released CSV reproduces the manuscript values; the detector boxes
                                  of the original audit were not archived, see README)
GT/PRED JSON format: {"page_id": {"boxes": [{"x":..,"y":..,"width":..,"height":..}, ...]}, ...}
(the format of audit_data/segmentation_20pages_ground_truth.json, key "annotations").
"""
import argparse
import csv
import json

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a, b):
    ax2, ay2, bx2, by2 = a["x"] + a["width"], a["y"] + a["height"], b["x"] + b["width"], b["y"] + b["height"]
    iw = max(0.0, min(ax2, bx2) - max(a["x"], b["x"]))
    ih = max(0.0, min(ay2, by2) - max(a["y"], b["y"]))
    inter = iw * ih
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return inter / union if union > 0 else 0.0


def match_page(gt, pred, thr=0.50):
    if not gt or not pred:
        return 0
    m = np.array([[iou(g, p) for p in pred] for g in gt])
    r, c = linear_sum_assignment(-m)
    return int(sum(m[i, j] >= thr for i, j in zip(r, c)))


def summarize(rows):
    gt = sum(int(r["gt_lines"]) for r in rows)
    pr = sum(int(r["pred_boxes"]) for r in rows)
    tp = sum(int(r["tp_iou50"]) for r in rows)
    P, R = tp / pr, tp / gt
    return {"pages": len(rows), "gt_lines": gt, "pred_boxes": pr, "tp": tp, "precision": P, "recall": R, "f1": 2 * P * R / (P + R)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt"); ap.add_argument("--pred"); ap.add_argument("--out")
    ap.add_argument("--per-page")
    a = ap.parse_args()
    if a.per_page:
        rows = list(csv.DictReader(open(a.per_page, encoding="utf-8")))
        print(json.dumps(summarize(rows), indent=1))
        return
    gt = json.load(open(a.gt, encoding="utf-8"))
    gt = gt.get("annotations", gt)
    pred = json.load(open(a.pred, encoding="utf-8"))
    pred = pred.get("annotations", pred)
    rows = []
    for pid, g in gt.items():
        p = pred.get(pid, {"boxes": []})
        tp = match_page(g["boxes"], p["boxes"])
        rows.append({"page_id": pid, "gt_lines": len(g["boxes"]), "pred_boxes": len(p["boxes"]), "tp_iou50": tp,
                     "fp_iou50": len(p["boxes"]) - tp, "fn_iou50": len(g["boxes"]) - tp})
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(summarize(rows), indent=1))


if __name__ == "__main__":
    main()
