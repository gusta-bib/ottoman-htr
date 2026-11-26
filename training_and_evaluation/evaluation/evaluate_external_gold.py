#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_external_gold.py - evaluate all manuscript systems on an external, paleographer-audited gold set
and (optionally) write the results into the number registry, the manuscript and the response letter.

Gold directory layout (produced by the gold-set builder):
  images/<stem>.png
  ground_truth/<stem>.txt
  manifest.csv   columns: folio, page_idx, line_idx, source_pool, xml_text, gold_text, decision, audit_by,
                          gold_id, filename, origin_list, xml_line_idx, audit_note
                 source_pool in {survived_alignment, failed_alignment}; audit_by in {ai_prescreen, human}

Line selection
  default (--only-human): audit_by == "human" and decision != "DROP"
  --allow-prescreen     : additionally keep ai_prescreen rows (decision != "DROP"); for previews/tests only

Predictions
  --preds-dir DIR : one CSV per system, named <system_key>.csv (keys below), with an id column
                    (gold_id, sample_id or filename) and a prediction column (prediction / pred / text)
  --run-models K1,K2 : run local inference for systems whose weights are on disk (needs torch/transformers);
                    predictions are written to --out/preds/<key>.csv and then scored like --preds-dir
Statistics (htr_stats.py, identical to master_evaluation_suite.py): corpus CER/WER/chrF++, raw and
normalised; cluster bootstrap over pages (cluster = folio + page_idx), B = 10,000, seed 42; Holm-corrected
pairwise tests within the gold set; everything overall and per source_pool.

Document update
  --docs a.docx,b.docx  replaces the placeholder "[CHURRO gold set: n lines, n pages, results]" in each
                        file by a generated summary sentence and (manuscripts only) inserts a three-line
                        results table after it.  Default is a DRY RUN that only prints what would change;
                        add --apply to write (a .bak copy of each file is kept).
  --registry PATH       number_registry.json to extend with gold.* keys (also only with --apply).
"""
import argparse
import csv
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import htr_stats as H  # noqa: E402
from normalization_policy import clean_raw_output  # noqa: E402

PLACEHOLDER = "[CHURRO gold set: n lines, n pages, results]"
MANIFEST_COLS = ["folio", "page_idx", "line_idx", "source_pool", "xml_text", "gold_text", "decision", "audit_by",
                 "gold_id", "filename", "origin_list", "xml_line_idx", "audit_note"]
POOLS = ["survived_alignment", "failed_alignment"]
SYSTEMS = {  # key -> (display name, local inference spec or None)
    "base_tied": ("Base Model (sherif1313, tied)", {"base": "sherif1313/Arabic-English-handwritten-OCR-v3", "tie": True}),
    "azra1": ("Azra 1", {"base": r"g:\My Drive\Tübitak 3 - Ottoman Turkish\Modeller\Rika_model_merged", "tie": True}),
    "azra2_matched": ("Azra 2-matched", None),
    "azra2_scaled": ("Azra 2-scaled", {"base": r"g:\My Drive\Tübitak 3 - Ottoman Turkish\Modeller\Azra 2", "tie": True}),
    "azra1_continued": ("Azra 1 \u2192 Continued", {"base": "sherif1313/Arabic-English-handwritten-OCR-v3", "tie": True,
                        "adapter": r"g:\My Drive\Tübitak 3 - Ottoman Turkish\Modeller\Azra_R5M1_adapters\azra1_continued_epoch1"}),
    "azra_joint": ("Azra Joint", {"base": "sherif1313/Arabic-English-handwritten-OCR-v3", "tie": True,
                   "adapter": r"g:\My Drive\Tübitak 3 - Ottoman Turkish\Modeller\Azra_R5M1_adapters\azra_joint_epoch1"}),
    "crnn_curated": ("CRNN+CTC (Curated)", None),
    "crnn_joint": ("CRNN+CTC (Joint)", None),
    "trocr_zs": ("TrOCR-Arabic (zero-shot)", None),
    "osmanlica": ("Osmanlica.com", None),
}


def stem(x):
    return os.path.splitext(os.path.basename(str(x)))[0]


def load_gold(gold_dir, allow_prescreen):
    man = pd.read_csv(os.path.join(gold_dir, "manifest.csv"), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = [c for c in MANIFEST_COLS if c not in man.columns]
    if missing:
        raise SystemExit(f"manifest.csv lacks columns: {missing}")
    n_all = len(man)
    keep = man["decision"].str.upper() != "DROP"
    keep &= man["audit_by"].isin(["human", "ai_prescreen"] if allow_prescreen else ["human"])
    bad_pool = sorted(set(man.loc[keep, "source_pool"]) - set(POOLS))
    if bad_pool:
        raise SystemExit(f"unknown source_pool values: {bad_pool}")
    sel = man[keep].copy()
    refs, mism = [], 0
    for _, r in sel.iterrows():
        st = stem(r["filename"]) if r["filename"] else r["gold_id"]
        gp = os.path.join(gold_dir, "ground_truth", st + ".txt")
        man_txt = clean_raw_output(r["gold_text"])
        file_txt = clean_raw_output(open(gp, encoding="utf-8").read()) if os.path.exists(gp) else ""
        # manifest.csv gold_text is authoritative (holds human paleographer edits from review portal)
        txt = man_txt if man_txt else file_txt
        if man_txt and file_txt and man_txt != file_txt:
            mism += 1
        refs.append(txt)
    if mism > 0:
        print(f"WARNING: {mism} ground_truth/*.txt file(s) differ from manifest.csv gold_text; "
              f"using manifest.csv gold_text as authoritative.", file=sys.stderr)
    sel["ref"] = refs
    sel["stem"] = [stem(f) if f else g for f, g in zip(sel["filename"], sel["gold_id"])]
    sel["cluster"] = sel["folio"].astype(str) + "|" + sel["page_idx"].astype(str)
    info = {"manifest_rows": n_all, "selected_lines": len(sel), "dropped_or_unaudited": n_all - len(sel),
            "ground_truth_vs_manifest_gold_text_mismatches": mism, "allow_prescreen": allow_prescreen,
            "audit_by_counts": man.loc[keep, "audit_by"].value_counts().to_dict()}
    return sel.reset_index(drop=True), info


def read_preds(path, sel):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    idc = next(c for c in ("gold_id", "sample_id", "filename", "Dosya Adı") if c in df.columns)
    pc = next(c for c in ("prediction", "pred", "text", "Model Çıktısı") if c in df.columns)
    m = {stem(k): v for k, v in zip(df[idc], df[pc])}
    m.update({k: v for k, v in zip(df[idc], df[pc])})
    out, miss = [], 0
    for g, s in zip(sel["gold_id"], sel["stem"]):
        v = m.get(g, m.get(s))
        if v is None:
            miss += 1
            v = ""
        out.append(clean_raw_output(v))
    return out, miss


def run_local(keys, sel, gold_dir, out_dir):
    import run_vlm_inference as RV
    os.makedirs(os.path.join(out_dir, "preds"), exist_ok=True)
    for k in keys:
        spec = SYSTEMS[k][1]
        if spec is None:
            raise SystemExit(f"no local weights for {k}; supply its predictions with --preds-dir")
        model, proc = RV.load(spec["base"], spec.get("adapter"), spec.get("tie", False))
        rows = [{"gold_id": g, "prediction": RV.predict(model, proc, os.path.join(gold_dir, "images", s + ".png"))}
                for g, s in zip(sel["gold_id"], sel["stem"])]
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "preds", f"{k}.csv"), index=False, encoding="utf-8-sig")
        del model


def evaluate(sel, preds, B, seed):
    res = {}
    subsets = {"all": np.ones(len(sel), bool)}
    for p in POOLS:
        subsets[p] = (sel["source_pool"] == p).to_numpy()
    for name, mask in subsets.items():
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        refs = [sel["ref"][i] for i in idx]
        cl = [sel["cluster"][i] for i in idx]
        W, C = H.cluster_weights(cl, B, seed)
        tables = {k: H.line_table(refs, [preds[k][i] for i in idx]) for k in preds}
        summ = {k: H.summarize_system(t, W) for k, t in tables.items()}
        pairs = []
        if len(tables) > 1:
            for met in ("cer_raw", "cer_norm"):
                pairs += H.pairwise_family(tables, W, met, B, tost_margin=None)
        res[name] = {"n_lines": len(idx), "n_clusters": C, "n_folios": len(set(sel["folio"][i] for i in idx)),
                     "ref_chars": int(sum(len(r) for r in refs)), "systems": summ, "pairs": pairs}
    return res


def registry_entries(res, info):
    E = {}

    def add(k, v, d, desc=""):
        E[k] = {"key": k, "value": v, "display": d, "source": "evaluate_external_gold.py", "description": desc}
    add("gold.selected_lines", info["selected_lines"], f"{info['selected_lines']:,}")
    for sub, r in res.items():
        add(f"gold.{sub}.n_lines", r["n_lines"], f"{r['n_lines']:,}")
        add(f"gold.{sub}.n_pages", r["n_clusters"], f"{r['n_clusters']:,}")
        add(f"gold.{sub}.n_folios", r["n_folios"], f"{r['n_folios']:,}")
        for k, s in r["systems"].items():
            for m in ("cer_raw", "cer_norm", "wer_raw"):
                add(f"gold.{sub}.{k}.{m}", s[m], H.fmt_pct(s[m]))
                add(f"gold.{sub}.{k}.{m}_ci95", s[m + "_ci95"], H.fmt_ci_pct(s[m + "_ci95"]))
            for m in ("chrf_raw", "chrf_norm"):
                add(f"gold.{sub}.{k}.{m}", s[m], f"{s[m]:.2f}")
        for p in r["pairs"]:
            base = f"gold.{sub}.pair.{p['metric']}.{p['model_a']}__{p['model_b']}"
            add(base + ".delta", p["delta"], H.fmt_pp(p["delta"]))
            add(base + ".p_holm", p["p_holm"], H.fmt_p(p["p_holm"], p["p_raw_at_floor"], name="p_Holm"))
    return E


def summary_sentence(res, keys, prescreen=False):
    a = res["all"]
    kind = "audited lines (including AI-prescreened lines; preview only)" if prescreen else "paleographer-audited lines"
    s = (f"The independent gold-standard set contains {a['n_lines']:,} {kind} from {a['n_clusters']:,} pages "
         f"({a['n_folios']:,} folios)")
    pools = [f"{res[p]['n_lines']:,} from the {p.replace('_', ' ')} pool" for p in POOLS if p in res]
    if pools:
        s += "; " + " and ".join(pools)
    s += ". Raw corpus CER (95% page-cluster bootstrap CI): " + "; ".join(
        f"{SYSTEMS[k][0]} {H.fmt_pct(a['systems'][k]['cer_raw'])} {H.fmt_ci_pct(a['systems'][k]['cer_raw_ci95'])}" for k in keys) + "."
    return s


def table_rows(res, keys):
    rows = []
    for sub in ["all"] + POOLS:
        if sub not in res:
            continue
        r = res[sub]
        rows.append({"group": f"{sub.replace('_', ' ')} (n = {r['n_lines']:,} lines, {r['n_clusters']:,} pages)"})
        for k in keys:
            s = r["systems"][k]
            rows.append([SYSTEMS[k][0], f"{100 * s['cer_raw']:.2f} {H.fmt_ci_pct(s['cer_raw_ci95'])}",
                         f"{100 * s['cer_norm']:.2f} {H.fmt_ci_pct(s['cer_norm_ci95'])}",
                         f"{100 * s['wer_raw']:.2f}", f"{s['chrf_raw']:.2f} / {s['chrf_norm']:.2f}"])
    return rows


HEADER = ["System", "CER raw % [95% CI]", "CER norm. % [95% CI]", "WER raw %", "chrF++ raw / norm."]


def update_docx(path, sentence, rows, apply, insert_table, gold_meta=None):
    import re as _re
    import docx
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt
    d = docx.Document(path)
    hits = []
    containers = list(d.paragraphs) + [p for t in d.tables for r in t.rows for c in r.cells for p in c.paragraphs]
    for p in containers:
        if PLACEHOLDER in p.text:
            hits.append(p)
    print(f"{os.path.basename(path)}: {len(hits)} placeholder(s)")
    if not apply or not hits:
        return len(hits)
    shutil.copyfile(path, path + ".bak")

    # Determine next table number before the placeholder (for manuscripts) and shift later Table captions +1
    table_num = None
    if insert_table and hits:
        first_p_el = hits[0]._p
        seen_before = 0
        after_placeholder = False
        subsequent_caps = []
        for p in d.paragraphs:
            if p._p is first_p_el:
                after_placeholder = True
                continue
            m = _re.match(r"^Table\s+(\d+)\.", p.text.strip())
            if m:
                n = int(m.group(1))
                if not after_placeholder:
                    seen_before = max(seen_before, n)
                else:
                    subsequent_caps.append((p, n))
        table_num = seen_before + 1
        # Renumber subsequent appendix/later table captions (+1) in reverse order so Word bookmarks stay clean
        for cap_p, old_n in reversed(subsequent_caps):
            old_lbl = f"Table {old_n}"
            new_lbl = f"Table {old_n + 1}"
            replaced = False
            for r in cap_p.runs:
                if old_lbl in r.text:
                    r.text = r.text.replace(old_lbl, new_lbl, 1)
                    replaced = True
                    break
            if not replaced and cap_p.runs:
                full_t = cap_p.text.replace(old_lbl, new_lbl, 1)
                for r in cap_p.runs[1:]:
                    r._r.getparent().remove(r._r)
                cap_p.runs[0].text = full_t
        # Also update plain-text inline references to shifted tables (Word REF fields refresh on Word open)
        if subsequent_caps:
            sub_cap_els = {cp._p for cp, _ in subsequent_caps}
            shift_map = sorted({n for _, n in subsequent_caps}, reverse=True)
            for p in d.paragraphs:
                if p._p in sub_cap_els:
                    continue
                for old_n in shift_map:
                    pat = rf"\bTable {old_n}\b"
                    if _re.search(pat, p.text):
                        for r in p.runs:
                            if _re.search(pat, r.text):
                                r.text = _re.sub(pat, f"Table {old_n + 1}", r.text)

    for p in hits:
        sent_use = sentence
        if insert_table and table_num is not None:
            sent_use = sentence + f" Full overall and per-pool results are reported in Table {table_num}."
        full = p.text.replace(PLACEHOLDER, sent_use)
        hl = any(r.font.highlight_color is not None for r in p.runs)
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
        if p.runs:
            p.runs[0].text = full
        else:
            p.add_run(full)
        if insert_table and p._p.getparent().tag == qn("w:body"):
            from docx.enum.text import WD_COLOR_INDEX
            # Insert styled caption paragraph right above the table (matches manuscript Table N. format)
            cap_p = d.add_paragraph()
            cap_p.paragraph_format.space_before = Pt(6)
            cap_p.paragraph_format.space_after = Pt(3)
            meta_str = ""
            if gold_meta:
                meta_str = f" (n = {gold_meta['n_lines']:,} lines, {gold_meta['n_clusters']:,} pages, {gold_meta['n_folios']:,} folios)"
            cap_r = cap_p.add_run(f"Table {table_num}. Results on the independent paleographer-audited external gold set{meta_str}.")
            cap_r.bold = True
            cap_r.font.size = Pt(9)
            if hl:
                cap_r.font.highlight_color = WD_COLOR_INDEX.YELLOW

            t = d.add_table(rows=1 + len(rows), cols=len(HEADER))
            for j, h in enumerate(HEADER):
                t.rows[0].cells[j].text = h
            for i, row in enumerate(rows):
                if isinstance(row, dict):
                    c = t.rows[i + 1].cells[0].merge(t.rows[i + 1].cells[-1])
                    c.text = row["group"]
                else:
                    for j, v in enumerate(row):
                        t.rows[i + 1].cells[j].text = v
            _three_line(t)
            if hl:
                for rr in t.rows:
                    for c in rr.cells:
                        for pp in c.paragraphs:
                            for run in pp.runs:
                                run.font.highlight_color = WD_COLOR_INDEX.YELLOW
            p._p.addnext(t._tbl)
            p._p.addnext(cap_p._p)
    d.save(path)
    return len(hits)


def _three_line(t):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    b = OxmlElement("w:tblBorders")
    for side, val in (("top", "single"), ("bottom", "single"), ("left", "nil"), ("right", "nil"), ("insideH", "nil"), ("insideV", "nil")):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), val)
        if val != "nil":
            e.set(qn("w:sz"), "12"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
        b.append(e)
    t._tbl.tblPr.append(b)
    for c in t.rows[0].cells:
        tcPr = c._tc.get_or_add_tcPr()
        bb = OxmlElement("w:tcBorders"); e = OxmlElement("w:bottom")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "6"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
        bb.append(e); tcPr.append(bb)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold-dir", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--only-human", action="store_true", default=True)
    g.add_argument("--allow-prescreen", action="store_true")
    ap.add_argument("--preds-dir")
    ap.add_argument("--run-models", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=H.B_DEFAULT)
    ap.add_argument("--seed", type=int, default=H.SEED_DEFAULT)
    ap.add_argument("--docs", default="", help="comma-separated .docx files containing the placeholder")
    ap.add_argument("--manuscripts", default="", help="subset of --docs that should also receive the results table")
    ap.add_argument("--registry", default="")
    ap.add_argument("--apply", action="store_true", help="write changes (default: dry run)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    sel, info = load_gold(a.gold_dir, a.allow_prescreen)
    print(json.dumps(info, indent=1))
    if a.run_models:
        run_local([k.strip() for k in a.run_models.split(",") if k.strip()], sel, a.gold_dir, a.out)
    pred_dirs = [d for d in (a.preds_dir, os.path.join(a.out, "preds") if a.run_models else None) if d]
    preds, missing = {}, {}
    for d in pred_dirs:
        for k in SYSTEMS:
            pth = os.path.join(d, f"{k}.csv")
            if os.path.exists(pth):
                preds[k], missing[k] = read_preds(pth, sel)
    if not preds:
        raise SystemExit("no predictions found (use --preds-dir or --run-models)")
    keys = [k for k in SYSTEMS if k in preds]
    res = evaluate(sel, preds, a.B, a.seed)
    out = {"selection": info, "missing_predictions_scored_as_empty": missing, "B": a.B, "seed": a.seed,
           "cluster_unit": "page (folio + page_idx)", "results": res}
    with open(os.path.join(a.out, "gold_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    pd.DataFrame([dict(p, subset=s) for s, r in res.items() for p in r["pairs"]]).to_csv(
        os.path.join(a.out, "gold_pairwise_holm.csv"), index=False, encoding="utf-8-sig")
    sentence = summary_sentence(res, keys, a.allow_prescreen)
    rows = table_rows(res, keys)
    with open(os.path.join(a.out, "gold_table.md"), "w", encoding="utf-8") as f:
        f.write(sentence + "\n\n| " + " | ".join(HEADER) + " |\n|" + "---|" * len(HEADER) + "\n")
        for r in rows:
            f.write(f"| **{r['group']}** |" + " |" * (len(HEADER) - 1) + "\n" if isinstance(r, dict) else "| " + " | ".join(r) + " |\n")
    entries = registry_entries(res, info)
    json.dump(entries, open(os.path.join(a.out, "gold_registry_entries.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("\n" + sentence)
    print(f"\nregistry entries: {len(entries)}; mode: {'APPLY' if a.apply else 'DRY RUN'}")
    if a.registry:
        reg = json.load(open(a.registry, encoding="utf-8"))
        clash = [k for k in entries if k in reg]
        print(f"registry {a.registry}: {len(entries)} gold.* keys ({len(clash)} would be overwritten)")
        if a.apply:
            shutil.copyfile(a.registry, a.registry + ".bak")
            reg.update(entries)
            json.dump(reg, open(a.registry, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
            csv_path = os.path.splitext(a.registry)[0] + ".csv"
            with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["key", "value", "display", "source", "description"])
                for it in reg.values():
                    w.writerow([it["key"], json.dumps(it["value"], ensure_ascii=False, default=float), it["display"], it["source"], it["description"]])
    mans = {os.path.abspath(x) for x in a.manuscripts.split(",") if x.strip()}
    for d in [x for x in a.docs.split(",") if x.strip()]:
        update_docx(d, sentence, rows, a.apply, os.path.abspath(d) in mans, gold_meta=res["all"])


if __name__ == "__main__":
    main()
