#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
master_evaluation_suite.py - the single source of truth for every number in the
manuscript, the response letter and this repository.

Run from the repository root:
    python training_and_evaluation/evaluation/master_evaluation_suite.py

Inputs (all inside the repository)
  test_data/Riqa_157_test_set/ground_truth/*.txt          fixed references (Riqa-157)
  test_data/Riqa_157_test_set/riqa_157_metadata.json      Riqa-112 membership
  test_data/MAKHZAN_142_test_set/ground_truth/*.gt.txt    fixed references (MAKHZAN-142)
  evaluation_results/riqa_157/*.csv, evaluation_results/makhzan_142/*.csv   system predictions
  audit_data/*                                            audit annotations
  evaluation_results/summary/provenance_overlap.json      (data_pipeline/audit_provenance_overlap.py)
  training_logs/training_configurations.json              (training_logs/collect_training_logs.py)

Outputs (evaluation_results/summary/)
  number_registry.json / .csv          every reported number with its display string and source
  master_summary.json                  per-benchmark, per-system corpus metrics + cluster-bootstrap CIs
  all_pairwise_bootstrap_holm.csv      every pairwise test (Holm families = benchmark x metric)
  sensitivity_makhzan_manuscript_clusters.csv   MAKHZAN tests re-run with manuscript-level clusters
  error_analysis.json                  three-category character error analysis + ya/kaf confusions
  line_level/<benchmark>_line_scores.csv  per-line edit counts and reference lengths for every system
  ../<benchmark>/consolidated_predictions.csv   references + every system's (cleaned) prediction
"""

import csv
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import htr_stats as H  # noqa: E402
from normalization_policy import clean_raw_output, transformation_table  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(REPO, "evaluation_results")
OUT = os.path.join(RES, "summary")
B = H.B_DEFAULT
SEED = H.SEED_DEFAULT
TOST_MARGIN = 0.02  # 2.0 CER percentage points; chosen post hoc (see manuscript Section 4.4)

# ------------------------------------------------------------------------- systems
# key, display name, role in the study
SYSTEMS = [
    ("vanilla_qwen", "Vanilla Qwen2.5-VL-3B", "zero-shot control"),
    ("sherif_untied", "sherif1313 (untied)", "zero-shot control"),
    ("base_tied", "Base Model (sherif1313, tied)", "zero-shot control"),
    ("azra1", "Azra 1", "curated regime"),
    ("azra2_matched", "Azra 2-matched", "bootstrapped regime"),
    ("azra2_scaled", "Azra 2-scaled", "bootstrapped regime"),
    ("azra1_continued", "Azra 1 → Continued", "curated then bootstrapped regime"),
    ("azra_joint", "Azra Joint", "joint curated + bootstrapped regime"),
    ("crnn_curated", "CRNN+CTC (Curated)", "no-transfer control"),
    ("crnn_joint", "CRNN+CTC (Joint)", "no-transfer control"),
    ("trocr_zs", "TrOCR-Arabic (zero-shot)", "external zero-shot reference"),
    ("osmanlica", "Osmanlica.com", "commercial reference"),
]
NAME = {k: n for k, n, _ in SYSTEMS}
ROLE = {k: r for k, _, r in SYSTEMS}

# (file, id column, prediction column) per benchmark
SOURCES = {
    "riqa": {
        "vanilla_qwen": ("Vanilla_Qwen2_5_VL_Riqa_results_20260914_215654.csv", "Dosya Adı", "Model Çıktısı Raw"),
        "sherif_untied": ("Sherif1313_Untied_vs_Tied_Riqa_results_20260914_155555.csv", "Dosya Adı", "Untied Pred Raw"),
        "base_tied": ("Sherif1313_Untied_vs_Tied_Riqa_results_20260914_155555.csv", "Dosya Adı", "Tied Pred Raw"),
        "azra1": ("Azra_1_Riqa_Test_results_20260914_152329.csv", "Dosya Adı", "Model Çıktısı Raw"),
        "azra2_matched": ("Azra_2_matched_Riqa_Test_results_20260913_220738.csv", "Dosya Adı", "Model Çıktısı Raw"),
        "azra2_scaled": ("azra2_riqa_line_level_results_157_not_matched.csv", "Dosya Adı", "Model Çıktısı"),
        "azra1_continued": ("azra1_continued_ep1_riqa157.csv", "sample_id", "prediction"),
        "azra_joint": ("azra_joint_ep1_riqa157.csv", "sample_id", "prediction"),
        "crnn_curated": ("crnn_curated_riqa157.csv", "sample_id", "prediction"),
        "crnn_joint": ("crnn_joint_riqa157.csv", "sample_id", "prediction"),
        "trocr_zs": ("trocr_zeroshot_riqa157.csv", "sample_id", "prediction"),
        "osmanlica": ("osmanlicacom_157_evaluation_results.csv", "sample_id", "prediction"),
    },
    "makhzan": {
        "vanilla_qwen": ("Vanilla_Qwen2_5_VL_MAKHZAN_results_20260914_215654.csv", "Dosya Adı", "Model Çıktısı Raw"),
        "sherif_untied": ("Sherif1313_Untied_vs_Tied_MAKHZAN_results_20260914_155555.csv", "Dosya Adı", "Untied Pred Raw"),
        "base_tied": ("Sherif1313_Untied_vs_Tied_MAKHZAN_results_20260914_155555.csv", "Dosya Adı", "Tied Pred Raw"),
        "azra1": ("azra1_makhzan_line_level_results.csv", "Dosya Adı", "Model Çıktısı"),
        "azra2_matched": ("Azra_2_matched_MAKHZAN_Test_results_20260913_221033.csv", "Dosya Adı", "Model Çıktısı Raw"),
        "azra2_scaled": ("azra2_makhzan_line_level_results_not_matched.csv", "Dosya Adı", "Model Çıktısı"),
        "azra1_continued": ("azra1_continued_ep1_makhzan142.csv", "sample_id", "prediction"),
        "azra_joint": ("azra_joint_ep1_makhzan142.csv", "sample_id", "prediction"),
        "crnn_curated": ("crnn_curated_makhzan142.csv", "sample_id", "prediction"),
        "crnn_joint": ("crnn_joint_makhzan142.csv", "sample_id", "prediction"),
        "trocr_zs": ("trocr_zeroshot_makhzan142.csv", "sample_id", "prediction"),
        "osmanlica": ("osmanlica_com_makhzan_line_level_results.csv", "Dosya Adı", "Model Çıktısı"),
    },
}
PRED_DIR = {"riqa": os.path.join(RES, "riqa_157"), "makhzan": os.path.join(RES, "makhzan_142")}

# Benchmarks: key -> (data source, display name, cluster unit description)
BENCH = {
    "riqa157": ("riqa", "Riqa-157 (primary)", "document image (Osmanlica.com UUID)"),
    "riqa112": ("riqa", "Riqa-112 (conditional subset)", "document image (Osmanlica.com UUID)"),
    "makhzan142": ("makhzan", "MAKHZAN-142 (cross-style)", "manuscript page"),
}
ERR_EXCLUDE = {"vanilla_qwen", "sherif_untied", "trocr_zs"}  # runaway / degenerate outputs


def stem(x):
    return os.path.splitext(os.path.basename(str(x)))[0].strip()


# ------------------------------------------------------------------------- loading
def load_references():
    rq_dir = os.path.join(REPO, "test_data", "Riqa_157_test_set", "ground_truth")
    riqa = {os.path.splitext(f)[0]: clean_raw_output(open(os.path.join(rq_dir, f), encoding="utf-8").read())
            for f in sorted(os.listdir(rq_dir)) if f.endswith(".txt")}
    meta = json.load(open(os.path.join(REPO, "test_data", "Riqa_157_test_set", "riqa_157_metadata.json"), encoding="utf-8"))
    in112 = {m["key"] for m in meta if m["is_in_112_set"]}
    mk_dir = os.path.join(REPO, "test_data", "MAKHZAN_142_test_set", "ground_truth")
    makh = {f[: -len(".gt.txt")]: clean_raw_output(open(os.path.join(mk_dir, f), encoding="utf-8").read())
            for f in sorted(os.listdir(mk_dir)) if f.endswith(".gt.txt")}
    return riqa, in112, makh


def load_predictions(src, ids):
    preds, checks = {}, {}
    for sk, (fn, idc, pc) in SOURCES[src].items():
        df = pd.read_csv(os.path.join(PRED_DIR[src], fn), encoding="utf-8-sig", dtype=str, keep_default_na=False)
        df["_k"] = df[idc].map(stem)
        df = df.set_index("_k")
        missing = [i for i in ids if i not in df.index]
        if missing:
            raise SystemExit(f"{fn}: {len(missing)} test lines missing, e.g. {missing[:3]}")
        preds[sk] = [clean_raw_output(df.loc[i, pc]) for i in ids]
        checks[sk] = fn
    return preds, checks


def gt_consistency(src, ids, refs):
    """Compare the fixed reference files with the reference column stored in each prediction CSV."""
    gt_cols = ["Referans (GT) Raw", "Referans (GT)", "ground_truth"]
    report = {}
    for sk, (fn, idc, _) in SOURCES[src].items():
        df = pd.read_csv(os.path.join(PRED_DIR[src], fn), encoding="utf-8-sig", dtype=str, keep_default_na=False)
        col = next((c for c in gt_cols if c in df.columns), None)
        if col is None:
            report[fn] = "no reference column"
            continue
        df["_k"] = df[idc].map(stem)
        df = df.set_index("_k")
        diff = sum(1 for i, r in zip(ids, refs) if clean_raw_output(df.loc[i, col]) != r)
        report[fn] = diff
    return report


# ------------------------------------------------------------------------- error analysis
YA = {"ی", "ي", "ى"}
KAF = {"ك", "ک", "ڭ"}
ALEF = {"ا", "أ", "إ", "آ", "ٱ"}
HE = {"ه", "ة", "ہ", "ە"}
DIAC = {chr(c) for c in range(0x064B, 0x0660)} | {"ٰ", "ـ"}
ZW = {"‌", "‍"}
PUNCT = set(" \t.,;:!?-،؛؟۔\"'()[]{}«»")
CAT_KEYS = ["systematic_ya_kaf", "orthographic_variation", "recognition_failure"]
CODEPT = {c: f"U+{ord(c):04X}" for c in YA | KAF}


def classify(op, r, h):
    if op == "S":
        if (r in YA and h in YA) or (r in KAF and h in KAF):
            return "systematic_ya_kaf"
        if (r in ALEF and h in ALEF) or (r in HE and h in HE) or (r in PUNCT and h in PUNCT):
            return "orthographic_variation"
        return "recognition_failure"
    ch = r if op == "D" else h
    if ch in DIAC or ch in ZW or ch in PUNCT:
        return "orthographic_variation"
    return "recognition_failure"


def error_analysis(refs, hyps):
    from rapidfuzz.distance import Levenshtein
    cats, conf, ins = Counter(), Counter(), Counter()
    ref_chars = sum(len(r) for r in refs)
    for r, h in zip(refs, hyps):
        for op in Levenshtein.editops(r, h):
            if op.tag == "replace":
                a, b = r[op.src_pos], h[op.dest_pos]
                cats[classify("S", a, b)] += 1
                if (a in YA and b in YA) or (a in KAF and b in KAF):
                    conf[f"{CODEPT[a]}->{CODEPT[b]}"] += 1
            elif op.tag == "delete":
                cats[classify("D", r[op.src_pos], "")] += 1
            else:
                cats[classify("I", "", h[op.dest_pos])] += 1
                ins[h[op.dest_pos]] += 1
    tot = sum(cats.values())
    return {
        "total_edits": tot,
        "ref_chars": ref_chars,
        "categories": {k: {"count": cats[k], "pct_of_edits": 100.0 * cats[k] / tot if tot else 0.0,
                           "per_1000_ref_chars": 1000.0 * cats[k] / ref_chars} for k in CAT_KEYS},
        "ya_kaf_confusions": dict(sorted(conf.items(), key=lambda kv: -kv[1])),
        "inserted_latin_letters": dict(Counter({c: n for c, n in ins.items() if c.isascii() and c.isalpha()}).most_common(10)),
        "inserted_diacritics": {f"U+{ord(c):04X} {__import__('unicodedata').name(c, '?')}": n
                                for c, n in Counter({c: n for c, n in ins.items() if c in DIAC}).most_common(10)},
    }


# ------------------------------------------------------------------------- registry
class Registry:
    def __init__(self):
        self.items = {}

    def add(self, key, value, display, source, desc=""):
        if key in self.items:
            raise KeyError(f"duplicate registry key {key}")
        self.items[key] = {"key": key, "value": value, "display": display, "source": source, "description": desc}

    def dump(self, path_json, path_csv):
        with open(path_json, "w", encoding="utf-8") as f:
            json.dump(self.items, f, ensure_ascii=False, indent=1, default=float)
        with open(path_csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["key", "value", "display", "source", "description"])
            for it in self.items.values():
                w.writerow([it["key"], json.dumps(it["value"], ensure_ascii=False, default=float), it["display"], it["source"], it["description"]])


def pct(x, d=2):
    return H.fmt_pct(x, d)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(OUT, "line_level"), exist_ok=True)
    R = Registry()
    SRC_EVAL = "training_and_evaluation/evaluation/master_evaluation_suite.py"

    riqa_ref, in112, makh_ref = load_references()
    riqa_ids = sorted(riqa_ref)
    makh_ids = sorted(makh_ref)
    data = {}
    gtcheck = {}
    for src, ids, refd in (("riqa", riqa_ids, riqa_ref), ("makhzan", makh_ids, makh_ref)):
        refs = [refd[i] for i in ids]
        preds, _ = load_predictions(src, ids)
        gtcheck[src] = gt_consistency(src, ids, refs)
        data[src] = (ids, refs, preds)

    bench_lines = {
        "riqa157": [i for i in riqa_ids],
        "riqa112": [i for i in riqa_ids if i in in112],
        "makhzan142": makh_ids,
    }
    cluster_fn = {
        "riqa157": lambda i: i.rsplit("-", 1)[0],
        "riqa112": lambda i: i.rsplit("-", 1)[0],
        "makhzan142": lambda i: "_".join(i.split("_")[:2]),
    }

    summary, all_pairs, tables_by_bench, weights = {}, [], {}, {}
    for bk, (src, bname, unit) in BENCH.items():
        ids_all, refs_all, preds_all = data[src]
        pos = {i: n for n, i in enumerate(ids_all)}
        sel = [pos[i] for i in bench_lines[bk]]
        refs = [refs_all[j] for j in sel]
        clusters = [cluster_fn[bk](ids_all[j]) for j in sel]
        W, C = H.cluster_weights(clusters, B, SEED)
        weights[bk] = W
        tables = {sk: H.line_table(refs, [preds_all[sk][j] for j in sel]) for sk, _, _ in SYSTEMS}
        tables_by_bench[bk] = (tables, [ids_all[j] for j in sel], refs, {sk: [preds_all[sk][j] for j in sel] for sk in tables})
        summary[bk] = {"name": bname, "cluster_unit": unit, "n_lines": len(sel), "n_clusters": C,
                       "max_lines_per_cluster": max(Counter(clusters).values()), "systems": {}}
        R.add(f"{bk}.n_lines", len(sel), f"{len(sel):,}", SRC_EVAL, f"{bname}: number of test lines")
        R.add(f"{bk}.n_clusters", C, f"{C:,}", SRC_EVAL, f"{bname}: number of bootstrap clusters ({unit})")
        for sk, _, _ in SYSTEMS:
            s = H.summarize_system(tables[sk], W)
            s["role"] = ROLE[sk]
            summary[bk]["systems"][sk] = s
            for m in ("cer_raw", "cer_norm", "wer_raw", "wer_norm", "cer_trunc"):
                R.add(f"{bk}.{sk}.{m}", s[m], pct(s[m]), SRC_EVAL, f"{NAME[sk]} {m} on {bname}")
                R.add(f"{bk}.{sk}.{m}_ci95", s[m + "_ci95"], H.fmt_ci_pct(s[m + "_ci95"]), SRC_EVAL, "95% cluster-bootstrap percentile CI (%)")
            for m in ("chrf_raw", "chrf_norm"):
                R.add(f"{bk}.{sk}.{m}", s[m], f"{s[m]:.2f}", SRC_EVAL, f"{NAME[sk]} corpus {m} on {bname}")
                R.add(f"{bk}.{sk}.{m}_ci95", s[m + "_ci95"], f"[{s[m + '_ci95'][0]:.1f}, {s[m + '_ci95'][1]:.1f}]", SRC_EVAL, "95% cluster-bootstrap percentile CI")
            for m in ("S", "D", "I", "edits", "empty_outputs", "ref_chars", "ref_words"):
                R.add(f"{bk}.{sk}.{m}", s[m], f"{s[m]:,}", SRC_EVAL, f"{NAME[sk]} {m} on {bname}")
            import re as _re
            nl = sum(1 for x in (preds_all[sk][j] for j in sel) if _re.search(r"[A-Za-z]{3,}", x))
            R.add(f"{bk}.{sk}.latin_lines", nl, f"{nl:,}", SRC_EVAL, "predicted lines containing a Latin-letter word (>= 3 letters)")
            ed = tables[sk]["raw_ed"]
            j = int(np.argmax(ed))
            R.add(f"{bk}.{sk}.maxline_edits", int(ed[j]), f"{int(ed[j]):,}", SRC_EVAL, "raw edits of the worst line")
            R.add(f"{bk}.{sk}.maxline_ref_len", int(tables[sk]["raw_len"][j]), f"{int(tables[sk]['raw_len'][j]):,}", SRC_EVAL, "reference length of the worst line")
            R.add(f"{bk}.{sk}.maxline_share", float(ed[j] / ed.sum()) if ed.sum() else 0.0,
                  f"{100 * ed[j] / ed.sum():.1f}%" if ed.sum() else "0%", SRC_EVAL, "share of all raw edits contributed by the worst line")
        R.add(f"{bk}.ref_chars", summary[bk]["systems"]["azra1"]["ref_chars"], f"{summary[bk]['systems']['azra1']['ref_chars']:,}", SRC_EVAL, "reference characters")
        R.add(f"{bk}.max_lines_per_cluster", summary[bk]["max_lines_per_cluster"], str(summary[bk]["max_lines_per_cluster"]), SRC_EVAL, "")

        for metric, margin in (("cer_raw", TOST_MARGIN), ("cer_norm", TOST_MARGIN), ("chrf_raw", None), ("chrf_norm", None)):
            rows = H.pairwise_family(tables, W, metric, B, tost_margin=margin)
            for r in rows:
                r["benchmark"] = bk
                r["model_a_name"], r["model_b_name"] = NAME[r["model_a"]], NAME[r["model_b"]]
                r["n_clusters"] = C
                all_pairs.append(r)

    # ---------------------------------------------------------- pair registry
    for r in all_pairs:
        bk, met = r["benchmark"], r["metric"]
        is_cer = met.startswith("cer")
        for a, b, sign in ((r["model_a"], r["model_b"], 1.0), (r["model_b"], r["model_a"], -1.0)):
            base = f"pair.{bk}.{met}.{a}__{b}"
            d = sign * r["delta"]
            lo, hi = (r["ci95_low"], r["ci95_high"]) if sign > 0 else (-r["ci95_high"], -r["ci95_low"])
            if is_cer:
                R.add(base + ".delta", d, H.fmt_pp(d), SRC_EVAL, f"{NAME[a]} minus {NAME[b]} ({met}, pp)")
                R.add(base + ".ci95", [lo, hi], f"[{H.fmt_pp(lo)}, {H.fmt_pp(hi)}]", SRC_EVAL, "95% CI of difference (pp)")
            else:
                R.add(base + ".delta", d, f"{d:+.2f}".replace("-", "−"), SRC_EVAL, f"{NAME[a]} minus {NAME[b]} ({met})")
                R.add(base + ".ci95", [lo, hi], f"[{lo:+.2f}, {hi:+.2f}]".replace("-", "−"), SRC_EVAL, "95% CI of difference")
            R.add(base + ".p_raw", r["p_raw"], H.fmt_p(r["p_raw"], r["p_raw_at_floor"], B, "p"), SRC_EVAL, "two-sided cluster-bootstrap p")
            R.add(base + ".p_holm", r["p_holm"], H.fmt_p(r["p_holm"], r["p_raw_at_floor"], B, "p_Holm"), SRC_EVAL,
                  f"Holm-adjusted within {bk} x {met} (m = {r['family_size_m']})")
            R.add(base + ".sig_holm", r["sig_holm_05"], "significant" if r["sig_holm_05"] else "not significant", SRC_EVAL, "")
            if is_cer:
                R.add(base + ".p_tost", r["p_tost"], H.fmt_p(r["p_tost"], r["p_tost_at_floor"], B, "p_TOST"), SRC_EVAL, "post hoc TOST, margin 2.0 pp")
                R.add(base + ".equiv", r["equivalent_tost_05"], "equivalent within ±2.0 pp" if r["equivalent_tost_05"] else "equivalence not shown", SRC_EVAL, "")
    m_family = all_pairs[0]["family_size_m"]
    R.add("stats.family_size_m", m_family, str(m_family), SRC_EVAL, "pairwise tests per Holm family")
    n_fam = len({(r["benchmark"], r["metric"]) for r in all_pairs})
    R.add("stats.n_families", n_fam, str(n_fam), SRC_EVAL, "Holm families (benchmark x metric)")
    R.add("stats.n_tests", len(all_pairs), f"{len(all_pairs):,}", SRC_EVAL, "total pairwise tests")
    n_cer = sum(1 for r in all_pairs if r["metric"].startswith("cer"))
    R.add("stats.n_tests_cer", n_cer, f"{n_cer:,}", SRC_EVAL, "pairwise CER tests")
    R.add("stats.n_systems", len(SYSTEMS), str(len(SYSTEMS)), SRC_EVAL, "evaluated systems")
    R.add("stats.B", B, f"{B:,}", SRC_EVAL, "bootstrap replicates")
    R.add("stats.seed", SEED, str(SEED), SRC_EVAL, "bootstrap seed")
    R.add("stats.p_floor", 1.0 / B, f"{1.0 / B:.4f}", SRC_EVAL, "smallest attainable bootstrap p (1/B)")
    R.add("stats.p_holm_floor", m_family / B, f"{m_family / B:.4f}", SRC_EVAL, "smallest attainable Holm-adjusted p (m/B)")
    R.add("stats.tost_margin_pp", TOST_MARGIN * 100, f"{TOST_MARGIN * 100:.1f}", SRC_EVAL, "post hoc TOST margin (pp)")

    # ------------------------------------------- MAKHZAN manuscript-level sensitivity
    tables, ids, _, _ = tables_by_bench["makhzan142"]
    Wm, Cm = H.cluster_weights([i.split("_")[0] for i in ids], B, SEED)
    sens = []
    for metric in ("cer_raw", "cer_norm"):
        for r in H.pairwise_family(tables, Wm, metric, B, tost_margin=TOST_MARGIN):
            r["benchmark"] = "makhzan142_manuscript_clusters"
            sens.append(r)
            for a, b, sign in ((r["model_a"], r["model_b"], 1.0), (r["model_b"], r["model_a"], -1.0)):
                base = f"sens.makhzan142_ms.{metric}.{a}__{b}"
                lo, hi = (r["ci95_low"], r["ci95_high"]) if sign > 0 else (-r["ci95_high"], -r["ci95_low"])
                R.add(base + ".ci95", [lo, hi], f"[{H.fmt_pp(lo)}, {H.fmt_pp(hi)}]", SRC_EVAL, "manuscript-cluster bootstrap CI")
                R.add(base + ".p_holm", r["p_holm"], H.fmt_p(r["p_holm"], r["p_raw_at_floor"], B, "p_Holm"), SRC_EVAL, "manuscript-cluster bootstrap Holm p")
    R.add("makhzan142.n_manuscripts", Cm, str(Cm), SRC_EVAL, "manuscripts in MAKHZAN-142 (sensitivity clusters)")
    pd.DataFrame(sens).to_csv(os.path.join(OUT, "sensitivity_makhzan_manuscript_clusters.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(all_pairs).to_csv(os.path.join(OUT, "all_pairwise_bootstrap_holm.csv"), index=False, encoding="utf-8-sig")

    # ------------------------------------------- line-level dumps + consolidated predictions
    for bk in ("riqa157", "makhzan142"):
        tables, ids, refs, preds = tables_by_bench[bk]
        rows = []
        for n, i in enumerate(ids):
            row = {"line_id": i, "cluster": cluster_fn[bk](i), "ref_len": int(tables["azra1"]["raw_len"][n]),
                   "ref_len_norm": int(tables["azra1"]["norm_len"][n])}
            for sk, _, _ in SYSTEMS:
                row[f"{sk}.raw_edits"] = int(tables[sk]["raw_ed"][n])
                row[f"{sk}.norm_edits"] = int(tables[sk]["norm_ed"][n])
            rows.append(row)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "line_level", f"{bk}_line_scores.csv"), index=False, encoding="utf-8-sig")
        cons = pd.DataFrame({"line_id": ids, "cluster": [cluster_fn[bk](i) for i in ids], "reference": refs,
                             **{NAME[sk]: preds[sk] for sk, _, _ in SYSTEMS}})
        if bk == "riqa157":
            cons.insert(2, "in_riqa112", [i in in112 for i in ids])
        sub = "riqa_157" if bk == "riqa157" else "makhzan_142"
        cons.to_csv(os.path.join(RES, sub, "consolidated_predictions.csv"), index=False, encoding="utf-8-sig")

    # ------------------------------------------- error analysis (raw strings)
    err = {}
    for bk in ("riqa157", "makhzan142"):
        _, _, refs, preds = tables_by_bench[bk]
        err[bk] = {}
        for sk, _, _ in SYSTEMS:
            if sk in ERR_EXCLUDE:
                continue
            e = error_analysis(refs, preds[sk])
            assert e["total_edits"] == summary[bk]["systems"][sk]["edits"], (bk, sk)
            err[bk][sk] = e
            for c in CAT_KEYS:
                v = e["categories"][c]
                R.add(f"err.{bk}.{sk}.{c}.count", v["count"], f"{v['count']:,}", SRC_EVAL, "error-category count")
                R.add(f"err.{bk}.{sk}.{c}.pct", v["pct_of_edits"], f"{v['pct_of_edits']:.1f}%", SRC_EVAL, "% of system edits")
                R.add(f"err.{bk}.{sk}.{c}.per1k", v["per_1000_ref_chars"], f"{v['per_1000_ref_chars']:.1f}", SRC_EVAL, "per 1,000 reference characters")
            R.add(f"err.{bk}.{sk}.total", e["total_edits"], f"{e['total_edits']:,}", SRC_EVAL, "total character edits")
            for k, v in e["ya_kaf_confusions"].items():
                R.add(f"err.{bk}.{sk}.conf.{k}", v, f"{v:,}", SRC_EVAL, "ya/kaf substitution (reference -> prediction)")
            lat = list(e["inserted_latin_letters"].items())[:5]
            R.add(f"err.{bk}.{sk}.ins_latin_top5", lat, ", ".join(f"{c}: {n}" for c, n in lat) or "none", SRC_EVAL, "most frequently inserted Latin letters")
            R.add(f"err.{bk}.{sk}.ins_latin_total", sum(e["inserted_latin_letters"].values()), f"{sum(e['inserted_latin_letters'].values()):,}", SRC_EVAL, "")
            dia = list(e["inserted_diacritics"].items())[:4]
            R.add(f"err.{bk}.{sk}.ins_diacritic_top4", dia, ", ".join(f"{c.split(' ', 1)[1].replace('ARABIC ', '').lower()}: {n}" for c, n in dia) or "none", SRC_EVAL, "most frequently inserted diacritics")
    with open(os.path.join(OUT, "error_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(err, f, ensure_ascii=False, indent=1)

    # ------------------------------------------- legacy normalisation (for the change log only)
    sys.path.insert(0, os.path.join(HERE, "legacy"))
    from normalization_policy_v1_public import normalize_ottoman_text as norm_v1  # noqa: E402
    from rapidfuzz.distance import Levenshtein
    tables112, ids112, refs112, preds112 = tables_by_bench["riqa112"]
    for sk in ("azra2_matched", "osmanlica", "azra1"):
        ed = sum(Levenshtein.distance(norm_v1(r), norm_v1(h)) for r, h in zip(refs112, preds112[sk]))
        ln = sum(len(norm_v1(r)) for r in refs112)
        R.add(f"legacy_v1.riqa112.{sk}.cer_norm", ed / ln, pct(ed / ln), SRC_EVAL,
              "corpus normalised CER under the previously public (incomplete) normalisation code, for the change log")

    # ------------------------------------------- normalisation table (Appendix B)
    tt = transformation_table()
    R.add("norm.n_mapped", sum(1 for t in tt if t[2] == "map"), str(sum(1 for t in tt if t[2] == "map")), "normalization_policy.py", "")
    R.add("norm.n_deleted", sum(1 for t in tt if t[2] == "delete"), str(sum(1 for t in tt if t[2] == "delete")), "normalization_policy.py", "")

    # ------------------------------------------- provenance / overlap
    prov = json.load(open(os.path.join(OUT, "provenance_overlap.json"), encoding="utf-8"))
    SRC_PROV = "data_pipeline/audit_provenance_overlap.py"

    def flat(prefix, obj):
        for k, v in obj.items():
            if isinstance(v, dict):
                flat(f"{prefix}.{k}", v)
            elif isinstance(v, (int, float)):
                R.add(f"{prefix}.{k}", v, f"{v:,}", SRC_PROV, "")
    flat("prov", prov)
    a1_train = prov["yok"]["azra1_pages"]["train"]
    reused = prov["yok"]["azra1_train_pages_reused_in_bootstrap_train"]
    R.add("prov.yok.reuse_pct_train", 100 * reused / a1_train, f"{100 * reused / a1_train:.2f}%", SRC_PROV, "")
    anyr = prov["yok"]["azra1_train_pages_reused_in_any_bootstrap_split"]
    R.add("prov.yok.reuse_pct_any", 100 * anyr / a1_train, f"{100 * anyr / a1_train:.2f}%", SRC_PROV, "")
    for sp in ("val", "test"):
        seen = prov["yok"][f"bootstrap_{sp}_pages_seen_by_azra1_training"]
        tot = prov["yok"]["bootstrap_pages"][sp]
        R.add(f"prov.yok.bootstrap_{sp}_pages_seen_pct", 100 * seen / tot, f"{100 * seen / tot:.1f}%", SRC_PROV, "")
        sl = prov["yok"][f"bootstrap_{sp}_lines_on_azra1_training_pages"]
        tl = prov["yok"]["bootstrap_lines"][sp]
        R.add(f"prov.yok.bootstrap_{sp}_lines_seen_pct", 100 * sl / tl, f"{100 * sl / tl:.1f}%", SRC_PROV, "")
    n_cur = prov["riqa"]["train_lines"]
    n_bs = prov["yok"]["bootstrap_lines"]["train"]
    R.add("data.joint_total_lines", n_cur + n_bs, f"{n_cur + n_bs:,}", SRC_PROV, "curated + bootstrapped training lines")
    R.add("data.joint_curated_share_pct", 100 * n_cur / (n_cur + n_bs), f"{100 * n_cur / (n_cur + n_bs):.1f}%", SRC_PROV, "")
    R.add("data.joint_ratio_bs_to_cur", n_bs / n_cur, f"{n_bs / n_cur:.1f}", SRC_PROV, "")
    rp = prov["riqa"]
    R.add("prov.riqa.test_shared_pct", 100 * rp["test_doc_images_shared_with_train"] / rp["test_doc_images"],
          f"{100 * rp['test_doc_images_shared_with_train'] / rp['test_doc_images']:.0f}%", SRC_PROV, "")

    # ------------------------------------------- audits
    SRC_AUD = "audit_data/* via master_evaluation_suite.py"
    aud = pd.read_csv(os.path.join(REPO, "audit_data", "audit_pairs.csv"), encoding="utf-8-sig", keep_default_na=False)
    sc = aud["rubric_score"].astype(int).to_numpy()
    n = len(sc)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(B, n))
    R.add("audit.n", n, f"{n}", SRC_AUD, "audited pairs")
    R.add("audit.chars", int(aud["char_len"].astype(int).sum()), f"{int(aud['char_len'].astype(int).sum()):,}", SRC_AUD, "")
    R.add("audit.mean", float(sc.mean()), f"{sc.mean():.2f}", SRC_AUD, "")
    bm = sc[idx].mean(axis=1)
    R.add("audit.mean_ci95", H.ci(bm), f"[{H.ci(bm)[0]:.2f}, {H.ci(bm)[1]:.2f}]", SRC_AUD, "line bootstrap")
    for lbl, mask in (("ge75", sc >= 75), ("eq100", sc == 100), ("eq0", sc == 0)):
        R.add(f"audit.{lbl}_n", int(mask.sum()), f"{int(mask.sum())}", SRC_AUD, "")
        R.add(f"audit.{lbl}_pct", 100 * mask.mean(), f"{100 * mask.mean():.1f}%", SRC_AUD, "")
    bg = (sc[idx] >= 75).mean(axis=1)
    R.add("audit.ge75_ci95", H.ci(bg), f"[{100 * H.ci(bg)[0]:.1f}%, {100 * H.ci(bg)[1]:.1f}%]", SRC_AUD, "")
    for t in (100, 75, 50, 25, 0):
        k = int((sc == t).sum())
        R.add(f"audit.tier{t}_n", k, f"{k}", SRC_AUD, "")
        R.add(f"audit.tier{t}_pct", 100 * k / n, f"{100 * k / n:.1f}%", SRC_AUD, "")
    tags = Counter()
    for v in aud["error_tags"]:
        for tg in [x.strip() for x in str(v).split(";") if x.strip()]:
            tags[tg] += 1
    for tg, c in tags.items():
        R.add(f"audit.tag.{tg}", c, f"{c}", SRC_AUD, "error tag (Turkish label as annotated)")
    notes = int((aud["annotator_note"].astype(str).str.strip() != "").sum())
    R.add("audit.notes", notes, str(notes), SRC_AUD, "")
    txt = "".join(aud["pseudo_label"].astype(str))
    inv = {"064A": txt.count("ي"), "0649": txt.count("ى"), "06CC": txt.count("ی"),
           "0643": txt.count("ك"), "06AD": txt.count("ڭ"), "06A9": txt.count("ک")}
    ya_tot = inv["064A"] + inv["0649"] + inv["06CC"]
    kaf_tot = inv["0643"] + inv["06AD"] + inv["06A9"]
    for cp, c in inv.items():
        tot = ya_tot if cp in ("064A", "0649", "06CC") else kaf_tot
        R.add(f"audit.inv.{cp}", c, f"{c:,}", SRC_AUD, "")
        R.add(f"audit.inv.{cp}_pct", 100 * c / tot, f"{100 * c / tot:.1f}%", SRC_AUD, "")

    rej = pd.read_csv(os.path.join(REPO, "audit_data", "rejected_100_audit.csv"), encoding="utf-8-sig")
    rc = rej["category"].value_counts()
    R.add("rej.n", len(rej), str(len(rej)), SRC_AUD, "")
    for cat, key in (("broken_box", "noise"), ("partial_line", "partial"), ("valid_line", "valid")):
        c = int(rc.get(cat, 0))
        R.add(f"rej.{key}_n", c, str(c), SRC_AUD, "")
        R.add(f"rej.{key}_pct", 100 * c / len(rej), f"{100 * c / len(rej):.0f}%", SRC_AUD, "")

    thr = json.load(open(os.path.join(REPO, "audit_data", "threshold_sensitivity_results.json"), encoding="utf-8"))
    for t, v in thr["page_sweep_30pages"].items():
        tk = f"{float(t):.2f}"
        R.add(f"thr.{tk}.retained", v["sample_retained"], f"{v['sample_retained']:,}", SRC_AUD, "")
        R.add(f"thr.{tk}.total", v["sample_total_crops"], f"{v['sample_total_crops']:,}", SRC_AUD, "")
        R.add(f"thr.{tk}.pct", v["sample_pct_retained"], f"{v['sample_pct_retained']:.2f}%", SRC_AUD, "")
        R.add(f"thr.{tk}.projected", v["projected_of_112714"], f"{v['projected_of_112714']:,}", SRC_AUD, "")
        R.add(f"thr.{tk}.mean_ratio", v["mean_accepted_ratio"], f"{v['mean_accepted_ratio']:.3f}", SRC_AUD, "")
        a = thr["audit_stratified"][t]
        R.add(f"thr.{tk}.audit_n", a["n_retained_of_300"], f"{a['n_retained_of_300']}", SRC_AUD, "")
        R.add(f"thr.{tk}.audit_mean", a["mean_rubric_score"], f"{a['mean_rubric_score']:.2f}", SRC_AUD, "")
        R.add(f"thr.{tk}.audit_ge75", a["pct_ge_75"], f"{a['pct_ge_75']:.1f}%", SRC_AUD, "")
        R.add(f"thr.{tk}.audit_eq0", a["pct_0_unusable"], f"{a['pct_0_unusable']:.2f}%", SRC_AUD, "")
    fp = thr["auto_ahdoc_fullpage_30"]
    for k in ("n_pages", "total_crops"):
        R.add(f"fullpage.{k}", fp[k], f"{fp[k]:,}", SRC_AUD, "")
    for k in ("corpus_raw_cer", "corpus_norm_cer", "mean_page_raw_cer", "median_page_raw_cer"):
        R.add(f"fullpage.{k}", fp[k], pct(fp[k]), SRC_AUD, "")
    worst = max(fp["pages"], key=lambda p: p["raw_cer"])
    R.add("fullpage.worst_page_id", worst["page_id"], worst["page_id"], SRC_AUD, "")
    R.add("fullpage.worst_page_cer", worst["raw_cer"], pct(worst["raw_cer"], 1), SRC_AUD, "")

    seg = pd.read_csv(os.path.join(REPO, "audit_data", "segmentation_20pages_per_page_results.csv"))
    segs = json.load(open(os.path.join(REPO, "audit_data", "segmentation_20pages_summary_from_report.json"), encoding="utf-8"))
    gt, pr, tp = int(seg["gt_lines"].sum()), int(seg["pred_boxes"].sum()), int(seg["tp_iou50"].sum())
    P, Rc = tp / pr, tp / gt
    F = 2 * P * Rc / (P + Rc)
    SRC_SEG = "audit_data/segmentation_20pages_per_page_results.csv (+ summary_from_report.json)"
    for k, v in (("pages", len(seg)), ("gt_lines", gt), ("pred_boxes", pr), ("tp", tp), ("fn", gt - tp),
                 ("over_n", segs["oversegmented_gt_lines"]), ("under_n", segs["undersegmenting_pred_boxes"])):
        R.add(f"seg.{k}", v, f"{v:,}", SRC_SEG, "")
    for k, v in (("precision", P), ("recall", Rc), ("f1", F), ("over_pct", segs["oversegmented_gt_lines"] / gt),
                 ("under_pct", segs["undersegmenting_pred_boxes"] / pr), ("missed_pct", (gt - tp) / gt)):
        R.add(f"seg.{k}", v, pct(v), SRC_SEG, "")
    # corpus-level bootstrapping yield (candidate total from the executed bootstrapping run)
    pipe = json.load(open(os.path.join(REPO, "audit_data", "bootstrapping_pipeline_counts.json"), encoding="utf-8"))
    SRC_PIPE = "audit_data/bootstrapping_pipeline_counts.json (candidate total from the executed run) + provenance_overlap.json"
    cand = pipe["counts"]["candidate_crops"]
    kept = sum(prov["yok"]["bootstrap_lines"].values())
    rejd = cand - kept
    for k, v in (("candidate_crops", cand), ("retained_pairs", kept), ("rejected_crops", rejd),
                 ("pages", prov["yok"]["bootstrap_unique_pages_all_splits"]), ("theses", prov["yok"]["bootstrap_theses_all_splits"])):
        R.add(f"pipe.{k}", v, f"{v:,}", SRC_PIPE, "")
    R.add("pipe.retained_pct", 100 * kept / cand, f"{100 * kept / cand:.2f}%", SRC_PIPE, "")
    R.add("pipe.rejected_pct", 100 * rejd / cand, f"{100 * rejd / cand:.2f}%", SRC_PIPE, "")

    # ------------------------------------------- training configurations
    tc = json.load(open(os.path.join(REPO, "training_logs", "training_configurations.json"), encoding="utf-8"))
    SRC_TR = "training_logs/training_configurations.json"
    a1 = tc["azra1"]
    R.add("train.azra1.lr", a1["training_args"]["learning_rate"], f"{a1['training_args']['learning_rate']:.0e}".replace("e-0", "e-"), SRC_TR, "")
    R.add("train.azra1.steps", a1["trainer_state"]["global_step"], f"{a1['trainer_state']['global_step']:,}", SRC_TR, "")
    R.add("train.azra1.epochs", a1["trainer_state"]["num_train_epochs"], str(a1["trainer_state"]["num_train_epochs"]), SRC_TR, "")
    a2 = tc["azra2_scaled"]
    R.add("train.azra2_scaled.lr", a2["training_args"]["learning_rate"], f"{a2['training_args']['learning_rate']:.0e}".replace("e-0", "e-"), SRC_TR, "")
    R.add("train.azra2_scaled.steps", a2["trainer_state"]["global_step"], f"{a2['trainer_state']['global_step']:,}", SRC_TR, "")
    R.add("train.azra2_scaled.best_step", a2["trainer_state"]["best_checkpoint_step"], f"{a2['trainer_state']['best_checkpoint_step']:,}", SRC_TR, "")
    evh = [x for x in a2["trainer_state"]["eval_history"] if "eval_cer" in x]
    R.add("train.azra2_scaled.val_cer_first", evh[0]["eval_cer"], f"{evh[0]['eval_cer']:.3f}", SRC_TR, "validation CER (pseudo-labels) at first evaluation")
    R.add("train.azra2_scaled.val_cer_first_step", evh[0]["step"], f"{evh[0]['step']:,}", SRC_TR, "")
    bst = min(evh, key=lambda x: x["eval_cer"])
    R.add("train.azra2_scaled.val_cer_best", bst["eval_cer"], f"{bst['eval_cer']:.3f}", SRC_TR, "best validation CER (pseudo-labels)")
    R.add("train.azra2_scaled.max_steps", a2["trainer_state"]["max_steps"], f"{a2['trainer_state']['max_steps']:,}", SRC_TR, "")
    R.add("train.azra2_scaled.epoch_stop", a2["trainer_state"]["epoch"], f"{a2['trainer_state']['epoch']:.2f}", SRC_TR, "")
    for k in ("azra1_continued", "azra_joint"):
        run = tc[k]["run"]
        R.add(f"train.{k}.lr", run["learning_rate"], f"{run['learning_rate']:.0e}".replace("e-0", "e-"), SRC_TR, "")
        R.add(f"train.{k}.steps", tc[k]["history_final"]["global_step"], f"{tc[k]['history_final']['global_step']:,}", SRC_TR, "")
        R.add(f"train.{k}.epochs", run["num_train_epochs"], str(run["num_train_epochs"]), SRC_TR, "")
    for k in ("azra1", "azra2_scaled", "azra1_continued", "azra_joint"):
        ap = tc[k]["adapter_params"]
        R.add(f"train.{k}.adapter_params", ap, f"{ap / 1e6:.1f}M", SRC_TR, "LoRA parameters in the saved adapter file")
    for k in ("crnn_curated", "crnn_joint"):
        run = tc[k]["run"]
        R.add(f"train.{k}.params", run["params"], f"{run['params'] / 1e6:.2f}M", SRC_TR, "")
        R.add(f"train.{k}.epochs", run["epochs"], str(run["epochs"]), SRC_TR, "")
        R.add(f"train.{k}.batch", run["batch_size"], str(run["batch_size"]), SRC_TR, "")
        R.add(f"train.{k}.vocab", run["vocab_size_incl_blank"], str(run["vocab_size_incl_blank"]), SRC_TR, "")

    # ------------------------------------------- write
    meta = {"B": B, "seed": SEED, "tost_margin": TOST_MARGIN, "systems": SYSTEMS, "reference_consistency": gtcheck,
            "p_value_rule": "two-sided percentile bootstrap p bounded below by 1/B; Holm within benchmark x metric"}
    with open(os.path.join(OUT, "master_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "benchmarks": summary}, f, ensure_ascii=False, indent=1, default=float)
    R.dump(os.path.join(OUT, "number_registry.json"), os.path.join(OUT, "number_registry.csv"))
    print(f"registry entries: {len(R.items):,}; pairwise tests: {len(all_pairs):,}; reference consistency: {gtcheck}")
    for bk in BENCH:
        print(f"\n== {summary[bk]['name']} n={summary[bk]['n_lines']} clusters={summary[bk]['n_clusters']}")
        for sk, s in summary[bk]["systems"].items():
            print(f"  {NAME[sk]:<32} CER {100 * s['cer_raw']:7.2f} {H.fmt_ci_pct(s['cer_raw_ci95'])} | nCER {100 * s['cer_norm']:7.2f} | "
                  f"chrF {s['chrf_raw']:6.2f}/{s['chrf_norm']:6.2f} | WER {100 * s['wer_raw']:6.2f} | empty {s['empty_outputs']}")


if __name__ == "__main__":
    main()
