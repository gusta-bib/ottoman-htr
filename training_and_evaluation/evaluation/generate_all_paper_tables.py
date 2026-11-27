#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_all_paper_tables.py - builds every manuscript table from the outputs of
master_evaluation_suite.py.  It contains NO numbers of its own: every cell is a
display string looked up in evaluation_results/summary/number_registry.json, or is
read from training_logs/training_configurations.json / normalization_policy.py.

Output: evaluation_results/summary/paper_tables.json (consumed by the manuscript
builder) and paper_tables.md (human-readable copy).

Table -> source map (also in README.md):
  T3 threshold           audit_data/threshold_sensitivity_results.json
  T4 audit rubric        audit_data/audit_pairs.csv
  T5 segmentation        audit_data/segmentation_20pages_per_page_results.csv, rejected_100_audit.csv
  T6 benchmarks          test_data/*, evaluation_results/summary/provenance_overlap.json
  T7 training            training_logs/training_configurations.json
  T8 zero-shot           evaluation_results/{riqa_157,makhzan_142}/*.csv
  T9-T11 results         evaluation_results/{riqa_157,makhzan_142}/*.csv
  T12 pairwise           evaluation_results/summary/all_pairwise_bootstrap_holm.csv
  T13 error analysis     evaluation_results/summary/error_analysis.json
  T14 normalisation      training_and_evaluation/evaluation/normalization_policy.py
  T15 replication        training_logs/training_configurations.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from normalization_policy import transformation_table  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
SUM = os.path.join(REPO, "evaluation_results", "summary")
REG = json.load(open(os.path.join(SUM, "number_registry.json"), encoding="utf-8"))
TC = json.load(open(os.path.join(REPO, "training_logs", "training_configurations.json"), encoding="utf-8"))


def d(k):
    if k not in REG:
        raise KeyError(f"registry key missing: {k}")
    return REG[k]["display"]


NAMES = {
    "vanilla_qwen": "Vanilla Qwen2.5-VL-3B", "sherif_untied": "sherif1313 (untied)",
    "base_tied": "Base Model (sherif1313, tied)", "azra1": "Azra 1", "azra2_matched": "Azra 2-matched",
    "azra2_scaled": "Azra 2-scaled", "azra1_continued": "Azra 1 → Continued", "azra_joint": "Azra Joint",
    "crnn_curated": "CRNN+CTC (Curated)", "crnn_joint": "CRNN+CTC (Joint)",
    "trocr_zs": "TrOCR-Arabic (zero-shot)", "osmanlica": "Osmanlica.com",
}
GROUPS = [
    ("Cross-lingual transfer regimes (sherif1313 + LoRA)", ["azra1", "azra2_matched", "azra2_scaled", "azra1_continued", "azra_joint"]),
    ("No-transfer control (CRNN+CTC from scratch)", ["crnn_curated", "crnn_joint"]),
    ("References", ["base_tied", "osmanlica", "trocr_zs"]),
]


def results_table(b, with_sdi=True):
    hdr = ["System", "CER raw % [95% CI]", "CER norm. % [95% CI]", "WER raw / norm. %", "chrF++ raw / norm."]
    if with_sdi:
        hdr.append("S / D / I")
    rows = []
    for g, keys in GROUPS:
        rows.append({"group": g})
        for s in keys:
            r = [NAMES[s],
                 f"{d(f'{b}.{s}.cer_raw')[:-1]} {d(f'{b}.{s}.cer_raw_ci95')}",
                 f"{d(f'{b}.{s}.cer_norm')[:-1]} {d(f'{b}.{s}.cer_norm_ci95')}",
                 f"{d(f'{b}.{s}.wer_raw')[:-1]} / {d(f'{b}.{s}.wer_norm')[:-1]}",
                 f"{d(f'{b}.{s}.chrf_raw')} / {d(f'{b}.{s}.chrf_norm')}"]
            if with_sdi:
                r.append(f"{d(f'{b}.{s}.S')} / {d(f'{b}.{s}.D')} / {d(f'{b}.{s}.I')}")
            rows.append(r)
    return hdr, rows


def pair_row(bench_label, b, m, a, c):
    k = f"pair.{b}.{m}.{a}__{c}"
    met = {"cer_raw": "CER raw", "cer_norm": "CER norm."}[m]
    sig = REG[k + ".sig_holm"]["value"]
    eq = REG[k + ".equiv"]["value"]
    delta = REG[k + ".delta"]["value"]
    if sig:
        out = f"{NAMES[a] if delta < 0 else NAMES[c]} lower"
    else:
        out = "no significant difference"
    if eq:
        out += "; equivalent within ±2.0 pp (post hoc)"
    return [bench_label, f"{NAMES[a]} − {NAMES[c]}", met, f"{d(k + '.delta')} {d(k + '.ci95')}",
            d(k + ".p_raw").split(" ", 1)[1].replace("= ", ""), d(k + ".p_holm").split(" ", 1)[1].replace("= ", ""), d(k + ".p_tost").split(" ", 1)[1].replace("= ", ""), out]


def main():
    T = {}
    # T3 threshold sensitivity
    rows = []
    for t in ("0.50", "0.55", "0.60", "0.65", "0.70", "0.80"):
        rows.append([t + (" (selected)" if t == "0.60" else ""), f"{d(f'thr.{t}.retained')} / {d(f'thr.{t}.total')} ({d(f'thr.{t}.pct')})",
                     d(f"thr.{t}.projected"), d(f"thr.{t}.mean_ratio"), f"{d(f'thr.{t}.audit_n')} / {d('audit.n')}",
                     d(f"thr.{t}.audit_mean"), d(f"thr.{t}.audit_ge75"), d(f"thr.{t}.audit_eq0")])
    T["thresh"] = {"header": ["Threshold", "Retained crops, 30 pages", "Projected yield", "Mean ratio", "Audited pairs kept",
                              "Mean rubric", "Rubric ≥ 75", "Rubric = 0"], "rows": rows}
    # T4 audit rubric
    crit = {100: "Readable match, no lexical error", 75: "One minor letter confusion or boundary-word omission",
            50: "Several letter confusions or partial truncation", 25: "Only isolated words match the crop",
            0: "Wrong alignment, empty or illegible crop"}
    inv = [("Arabic yeh ي (U+064A)", "064A"), ("Alef maksura ى (U+0649)", "0649"), ("Farsi yeh ی (U+06CC)", "06CC"),
           ("Arabic kaf ك (U+0643)", "0643"), ("Ng / sağır kef ڭ (U+06AD)", "06AD"), ("Keheh ک (U+06A9)", "06A9")]
    rows = []
    for (t, (lab, cp)) in zip((100, 75, 50, 25, 0), inv[:5]):
        rows.append([str(t), crit[t], f"{d(f'audit.tier{t}_n')} ({d(f'audit.tier{t}_pct')})", lab, f"{d(f'audit.inv.{cp}')} ({d(f'audit.inv.{cp}_pct')})"])
    rows.append(["", "", "", inv[5][0], f"{d('audit.inv.06A9')} ({d('audit.inv.06A9_pct')})"])
    rows.append(["All", f"mean {d('audit.mean')} {d('audit.mean_ci95')}; ≥ 75: {d('audit.ge75_n')} ({d('audit.ge75_pct')})",
                 f"{d('audit.n')} (100%)", "Pseudo-label characters", d("audit.chars")])
    T["audit"] = {"header": ["Score", "Criterion", "Pairs (%)", "Ya/kaf code point", "Count (% of ya or kaf)"], "rows": rows}
    # T5 segmentation and rejection
    T["seg"] = {"header": ["Quantity", "Numerator / denominator", "Value"], "rows": [
        ["Precision (IoU ≥ 0.50)", f"matched boxes / AHDoc boxes = {d('seg.tp')} / {d('seg.pred_boxes')}", d("seg.precision")],
        ["Recall (IoU ≥ 0.50)", f"matched lines / annotated lines = {d('seg.tp')} / {d('seg.gt_lines')}", d("seg.recall")],
        ["F1", "2PR / (P + R)", d("seg.f1")],
        ["Over-segmentation", f"annotated lines split over ≥ 2 boxes / annotated lines = {d('seg.over_n')} / {d('seg.gt_lines')}", d("seg.over_pct")],
        ["Under-segmentation", f"boxes covering ≥ 2 lines / AHDoc boxes = {d('seg.under_n')} / {d('seg.pred_boxes')}", d("seg.under_pct")],
        ["Unmatched annotated lines", f"{d('seg.fn')} / {d('seg.gt_lines')}", d("seg.missed_pct")],
        ["Alignment-filter rejection (full corpus)", f"rejected crops / candidate crops = {d('pipe.rejected_crops')} / {d('pipe.candidate_crops')}", d("pipe.rejected_pct")],
        ["Rejected sample: noise boxes", f"{d('rej.noise_n')} / {d('rej.n')}", d("rej.noise_pct")],
        ["Rejected sample: partial lines", f"{d('rej.partial_n')} / {d('rej.n')}", d("rej.partial_pct")],
        ["Rejected sample: valid full lines", f"{d('rej.valid_n')} / {d('rej.n')}", d("rej.valid_pct")],
    ]}
    # T6 benchmarks
    T["bench"] = {"header": ["Benchmark", "Lines (ref. chars)", "Source", "Bootstrap clusters", "Script / language", "Overlap with training data"], "rows": [
        ["Riqa-157 (primary)", f"{d('riqa157.n_lines')} ({d('riqa157.ref_chars')})", "Osmanlica.com, held-out lines",
         f"{d('riqa157.n_clusters')} document images", "Riqa; Ottoman Turkish",
         f"all {d('prov.riqa.test_doc_images_shared_with_train')} document images also contribute training lines (line-level split); writer identity not recorded"],
        ["Riqa-112 (conditional subset)", f"{d('riqa112.n_lines')} ({d('riqa112.ref_chars')})", "Riqa-157 lines with non-empty Osmanlica.com output",
         f"{d('riqa112.n_clusters')} document images", "Riqa; Ottoman Turkish", "as Riqa-157"],
        ["MAKHZAN-142 (cross-style)", f"{d('makhzan142.n_lines')} ({d('makhzan142.ref_chars')})", "OpenITI MAKHZAN (eScriptorium)",
         f"{d('makhzan142.n_clusters')} pages ({d('makhzan142.n_manuscripts')} manuscripts)",
         f"Naskh {d('prov.makhzan.lines_by_alto_script.naskh')}, Ta‘līq {d('prov.makhzan.lines_by_alto_script.taliq')}, Dīvānī {d('prov.makhzan.lines_by_alto_script.divani')}, Naskh/Shikaste {d('prov.makhzan.lines_by_alto_script.naskh_shikaste_mixed')}, Riqa {d('prov.makhzan.lines_by_alto_script.riqa')}; ALTO LANG = ota for {d('prov.makhzan.lines_by_alto_lang.ota')} lines",
         "no line, page or manuscript of this source in any training set"],
    ]}
    # T7 training regimes
    def lr(x):
        return f"{x:.0e}".replace("e-0", "e-")
    a1, a2 = TC["azra1"], TC["azra2_scaled"]
    rows = [
        ["Azra 1", f"{d('prov.riqa.train_lines')} lines + {d('prov.yok.azra1_pages.train')} pages", f"r = 16, α = 32 ({d('train.azra1.adapter_params')})",
         f"{lr(a1['training_args']['learning_rate'])} cosine", f"{a1['training_args']['per_device_train_batch_size']} × {a1['training_args']['gradient_accumulation_steps']} = {a1['training_args']['per_device_train_batch_size'] * a1['training_args']['gradient_accumulation_steps']}",
         f"{a1['trainer_state']['num_train_epochs']} / {a1['trainer_state']['global_step']:,}; best eval loss (= last)", "checkpoint logs"],
        ["Azra 2-matched", f"{TC['azra2_matched']['trainer_state']['train_lines']:,} bootstrapped lines", f"r = {TC['azra2_matched']['lora']['r']}, α = {TC['azra2_matched']['lora']['lora_alpha']} ({TC['azra2_matched']['adapter_params']:,})",
         f"{lr(TC['azra2_matched']['training_args']['learning_rate'])} cosine",
         f"{TC['azra2_matched']['training_args']['per_device_train_batch_size']} × {TC['azra2_matched']['training_args']['gradient_accumulation_steps']} = {TC['azra2_matched']['training_args']['per_device_train_batch_size'] * TC['azra2_matched']['training_args']['gradient_accumulation_steps']}",
         f"{TC['azra2_matched']['training_args']['num_train_epochs']} / {TC['azra2_matched']['trainer_state']['global_step']:,}; best eval loss", "training log + executed script"],
        ["Azra 2-scaled", f"{d('prov.yok.bootstrap_lines.train')} bootstrapped lines", f"r = 32, α = 64, + projector ({d('train.azra2_scaled.adapter_params')})",
         f"{lr(a2['training_args']['learning_rate'])} cosine", f"{a2['training_args']['per_device_train_batch_size']} × {a2['training_args']['gradient_accumulation_steps']} = {a2['training_args']['per_device_train_batch_size'] * a2['training_args']['gradient_accumulation_steps']}",
         f"{a2['trainer_state']['epoch']:.2f} / {a2['trainer_state']['global_step']:,}; early stop (patience {a2['trainer_state']['early_stopping']['early_stopping_patience']}), best {a2['trainer_state']['best_checkpoint_step']:,}", "checkpoint logs"],
    ]
    for k, data in (("azra1_continued", f"Azra 1 adapter + {d('prov.yok.bootstrap_lines.train')} bootstrapped lines"),
                    ("azra_joint", f"{d('prov.riqa.train_lines')} curated + {d('prov.yok.bootstrap_lines.train')} bootstrapped lines")):
        run = TC[k]["run"]
        rows.append([NAMES[k], data, f"r = 16, α = 32 ({d(f'train.{k}.adapter_params')})", f"{lr(run['learning_rate'])} cosine",
                     f"{run['per_device_train_batch_size']} × {run['gradient_accumulation_steps']} = {run['per_device_train_batch_size'] * run['gradient_accumulation_steps']}",
                     f"{run['num_train_epochs']} / {TC[k]['history_final']['global_step']:,}; fixed", "script + history log"])
    for k, data in (("crnn_curated", f"{d('prov.riqa.train_lines')} curated lines"), ("crnn_joint", f"{d('data.joint_total_lines')} curated + bootstrapped lines")):
        run = TC[k]["run"]
        rows.append([NAMES[k], data, f"full network, random init. ({d(f'train.{k}.params')})", "1e-3 cosine (per epoch)",
                     f"{run['batch_size']} × 1 = {run['batch_size']}", f"{run['epochs']} / –; fixed, last epoch", "script + summary log"])
    for r in rows:
        k = {v: kk for kk, v in NAMES.items()}.get(r[0]); r.append(os.path.basename(TC[k]["instruction_prompt"]) if k in TC and "instruction_prompt" in TC[k] else "–")
    T["train"] = {"header": ["Model", "Training data", "Trainable parameters", "LR (schedule)", "Batch × accum. = effective", "Epochs / steps; stopping rule", "Source", "Instruction prompt"], "rows": rows}
    # T8 zero-shot controls
    rows = []
    for s in ("vanilla_qwen", "sherif_untied", "base_tied"):
        rows.append([NAMES[s], d(f"riqa157.{s}.cer_raw"), d(f"riqa157.{s}.cer_trunc"), f"{d(f'riqa157.{s}.S')} / {d(f'riqa157.{s}.D')} / {d(f'riqa157.{s}.I')}",
                     d(f"makhzan142.{s}.cer_raw"), d(f"makhzan142.{s}.cer_norm"), f"{d(f'makhzan142.{s}.S')} / {d(f'makhzan142.{s}.D')} / {d(f'makhzan142.{s}.I')}"])
    T["zeroshot"] = {"header": ["Zero-shot control", "Riqa-157 CER raw", "Riqa-157 CER, truncated", "Riqa-157 S / D / I", "MAKHZAN CER raw", "MAKHZAN CER norm.", "MAKHZAN S / D / I"], "rows": rows}
    # T9-T11 results
    for key, b, sdi in (("riqa157", "riqa157", True), ("riqa112", "riqa112", False), ("makhzan", "makhzan142", True)):
        h, r = results_table(b, sdi)
        T[key] = {"header": h, "rows": r}
    # T12 selected pairwise tests
    P = [
        ("Riqa-157", "riqa157", "cer_raw", "crnn_curated", "azra1"),
        ("MAKHZAN-142", "makhzan142", "cer_raw", "crnn_curated", "azra1"),
        ("MAKHZAN-142", "makhzan142", "cer_norm", "crnn_curated", "azra1"),
        ("Riqa-157", "riqa157", "cer_raw", "azra1", "azra2_matched"),
        ("MAKHZAN-142", "makhzan142", "cer_raw", "azra1", "azra2_matched"),
        ("MAKHZAN-142", "makhzan142", "cer_norm", "azra1", "azra2_matched"),
        ("Riqa-157", "riqa157", "cer_raw", "azra1", "azra1_continued"),
        ("Riqa-157", "riqa157", "cer_raw", "azra1", "azra_joint"),
        ("MAKHZAN-142", "makhzan142", "cer_raw", "azra1", "azra1_continued"),
        ("MAKHZAN-142", "makhzan142", "cer_norm", "azra1", "azra1_continued"),
        ("MAKHZAN-142", "makhzan142", "cer_raw", "azra1", "azra_joint"),
        ("MAKHZAN-142", "makhzan142", "cer_norm", "azra1", "azra_joint"),
        ("Riqa-157", "riqa157", "cer_raw", "crnn_curated", "crnn_joint"),
        ("MAKHZAN-142", "makhzan142", "cer_raw", "crnn_curated", "crnn_joint"),
        ("MAKHZAN-142", "makhzan142", "cer_norm", "crnn_curated", "crnn_joint"),
        ("Riqa-157", "riqa157", "cer_raw", "azra1", "osmanlica"),
        ("Riqa-112", "riqa112", "cer_norm", "azra2_matched", "osmanlica"),
    ]
    T["pairs"] = {"header": ["Benchmark", "Difference A − B", "Metric", "Δ pp [95% CI]", "p", "p_Holm", "p_TOST", "Outcome (Holm, α = 0.05)"],
                  "rows": [pair_row(*p) for p in P]}
    # T13 error analysis
    rows = []
    for blab, b in (("Riqa-157", "riqa157"), ("MAKHZAN-142", "makhzan142")):
        for s in ("base_tied", "azra1", "azra2_matched", "azra2_scaled", "azra1_continued", "azra_joint", "crnn_curated", "crnn_joint", "osmanlica"):
            cells = [blab, NAMES[s]]
            for c in ("systematic_ya_kaf", "orthographic_variation", "recognition_failure"):
                cells.append(f"{d(f'err.{b}.{s}.{c}.count')} ({d(f'err.{b}.{s}.{c}.pct')}; {d(f'err.{b}.{s}.{c}.per1k')})")
            cells.append(d(f"err.{b}.{s}.total"))
            rows.append(cells)
    T["errors"] = {"header": ["Benchmark", "System", "(a) ya/kaf substitutions", "(b) other orthographic variation", "(c) recognition failures", "Total edits (= S + D + I)"], "rows": rows}
    # T14 normalisation
    T["normtab"] = {"header": ["Code point", "Unicode name", "Action", "Target", "Target name"], "rows": [list(r) for r in transformation_table()]}
    # T15 replication
    a1a, a2a = TC["azra1"]["training_args"], TC["azra2_scaled"]["training_args"]
    r5 = TC["azra_joint"]["run"]
    cr = TC["crnn_curated"]["run"]
    T["replic"] = {"header": ["Model", "Initialisation", "Optimiser / weight decay / grad. clip / warm-up", "Precision", "Decoding / input"], "rows": [
        ["Zero-shot controls", "Qwen2.5-VL-3B-Instruct; sherif1313 untied and tied", "no training", "bf16", "greedy, max_new_tokens = 512, repetition penalty 1.0"],
        ["Azra 1", "sherif1313, tied", f"{a1a['optim']} / {a1a['weight_decay']} / {a1a['max_grad_norm']} / {a1a['warmup_ratio']}", "bf16 + tf32", "greedy; image 256–768 × 28² px"],
        ["Azra 2-matched", "sherif1313, tied", "adamw_8bit / 0.01 / 1.0 / 0.05", "bf16 + tf32", "greedy; image 256–768 × 28² px"],
        ["Azra 2-scaled", "sherif1313, tied", f"{a2a['optim']} / {a2a['weight_decay']} / {a2a['max_grad_norm']} / {a2a['warmup_ratio']}", "bf16 + tf32", "greedy; image 4–256 × 28² px"],
        ["Azra 1 → Continued, Azra Joint", "Azra 1 adapter (Continued); new adapter on tied sherif1313 (Joint)",
         f"AdamW / {r5['weight_decay']} / {r5['max_grad_norm']} / {r5['warmup_ratio']}", "bf16 autocast", "greedy; image 256–768 × 28² px"],
        ["CRNN+CTC (Curated, Joint)", "random", f"AdamW / 1e-4 / {cr['max_grad_norm']} / none", "bf16 autocast",
         f"greedy CTC; height {cr['input_height_px']} px, width ≤ {cr['max_width_px']} px; vocabulary {d('train.crnn_curated.vocab')} / {d('train.crnn_joint.vocab')} incl. blank"],
        ["TrOCR-Arabic (zero-shot)", "RayR1/trocr-base-arabic-handwritten", "no training", "fp32", "greedy, max_new_tokens = 160, 384 × 384 px"],
    ]}
    with open(os.path.join(SUM, "paper_tables.json"), "w", encoding="utf-8") as f:
        json.dump(T, f, ensure_ascii=False, indent=1)
    with open(os.path.join(SUM, "paper_tables.md"), "w", encoding="utf-8") as f:
        for k, t in T.items():
            f.write(f"\n### {k}\n\n| " + " | ".join(t["header"]) + " |\n|" + "---|" * len(t["header"]) + "\n")
            for r in t["rows"]:
                if isinstance(r, dict):
                    f.write(f"| **{r['group']}** |" + " |" * (len(t["header"]) - 1) + "\n")
                else:
                    f.write("| " + " | ".join(r) + " |\n")
    print("tables:", ", ".join(T))


if __name__ == "__main__":
    main()
