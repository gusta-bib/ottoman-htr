#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paleographic Quality Audit Computation Script (300 Bootstrapped Pairs).

Reads `audit_data/audit_pairs.csv` directly and computes:
- Rubric score distribution (0, 25, 50, 75, 100) and mean score
- High-quality (>=75/100) and error-free (=100/100) proportions with 95% bootstrap CIs
- Error tag frequencies
- Character counts of ya (ی, ي, ى) and kaf (ك, ک, ڭ) variants within the audited pseudo-labels
"""

import os
import csv
import argparse
from collections import Counter
import numpy as np


def analyze_audit_csv(csv_path: str, n_boot: int = 10000, seed: int = 42):
    rows = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            r["rubric_score"] = int(r["rubric_score"])
            r["char_len"] = int(r["char_len"])
            rows.append(r)

    n = len(rows)
    scores = np.array([r["rubric_score"] for r in rows], dtype=float)
    total_chars = sum(r["char_len"] for r in rows)
    score_dist = sorted(Counter(scores.astype(int)).items())

    tag_counts = Counter()
    for r in rows:
        tags = [t.strip() for t in r.get("error_tags", "").split(";") if t.strip()]
        for t in tags:
            tag_counts[t] += 1

    # Bootstrap 95% CIs over the 300 audited lines
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_mean = np.mean(scores[idx], axis=1)
    boot_ge75 = np.mean(scores[idx] >= 75, axis=1)
    boot_100 = np.mean(scores[idx] == 100, axis=1)

    all_text = "\n".join(r["pseudo_label"] for r in rows)
    variant_counts = {
        "ya_ottoman_06CC": all_text.count("\u06cc"),
        "ya_arabic_064A": all_text.count("\u064a"),
        "alif_maqsura_0649": all_text.count("\u0649"),
        "kaf_arabic_0643": all_text.count("\u0643"),
        "keheh_06A9": all_text.count("\u06a9"),
        "sagir_kef_06AD": all_text.count("\u06ad"),
    }

    print("=" * 72)
    print(f"Paleographic Audit Summary (computed directly from {os.path.basename(csv_path)})")
    print("=" * 72)
    print(f"Sample size          : {n} pairs ({total_chars:,} pseudo-label characters)")
    print(f"Mean rubric score    : {np.mean(scores):.2f} / 100 [95% CI: {np.percentile(boot_mean, 2.5):.2f}, {np.percentile(boot_mean, 97.5):.2f}]")
    print(f"Error-free (=100)    : {np.mean(scores == 100)*100:.1f}% ({int(np.sum(scores == 100))}/{n}) [95% CI: {np.percentile(boot_100, 2.5)*100:.1f}%, {np.percentile(boot_100, 97.5)*100:.1f}%]")
    print(f"High quality (>=75)  : {np.mean(scores >= 75)*100:.1f}% ({int(np.sum(scores >= 75))}/{n}) [95% CI: {np.percentile(boot_ge75, 2.5)*100:.1f}%, {np.percentile(boot_ge75, 97.5)*100:.1f}%]")
    print(f"Unusable (=0)        : {np.mean(scores == 0)*100:.1f}% ({int(np.sum(scores == 0))}/{n})")
    print(f"Score distribution   : {score_dist}")
    print(f"Error tags           : {dict(tag_counts)}")
    print(f"Orthographic variants: {variant_counts}")
    print("=" * 72)


def main():
    default_csv = os.path.join(os.path.dirname(__file__), "..", "audit_data", "audit_pairs.csv")
    parser = argparse.ArgumentParser(description="Compute audit metrics from audit_pairs.csv")
    parser.add_argument("--audit_csv", type=str, default=default_csv)
    args = parser.parse_args()
    analyze_audit_csv(args.audit_csv)


if __name__ == "__main__":
    main()
