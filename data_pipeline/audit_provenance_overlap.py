#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Provenance, split-manifest and train/test overlap audit (R4.5, R5.M7, R6.1, R6.2).

Everything in this script is computed from directory listings and file names of
the local datasets; no number is typed in by hand.

Outputs (under --out-dir, default: repository root):
  splits/riqa_curated_train_1418.txt      line IDs of the curated Osmanlica.com training lines
  splits/riqa_test_157.txt                line IDs of Riqa-157
  splits/riqa_test_112_conditional.txt    line IDs of the Riqa-112 conditional subset
  splits/yok_pages_azra1_{train,val,test}.txt   YOK page IDs of the Azra 1 page-level splits
  splits/bootstrap_lines_{train,val,test}.csv   bootstrapped line IDs with their YOK page/thesis IDs
  splits/makhzan_142.csv                   MAKHZAN-142 line IDs with manuscript/page IDs
  evaluation_results/summary/provenance_overlap.json   all overlap counts

ID conventions (verified on the released files):
  * Osmanlica.com line ID  = <document-image UUID>-<line index>, e.g. 03d875c7-...-006
  * YOK page ID            = <thesis ID>_<page>,  e.g. 190408_22
  * bootstrapped line ID   = <thesis ID>_<page>_<line>, e.g. 190408_22_17
  * MAKHZAN line ID        = <manuscript>_<page>_eSc_line_<hash>

Writer (scribe) identity is NOT recorded in any of the source metadata, so
writer-level separation cannot be computed and is reported as unavailable.
"""

import argparse
import csv
import json
import os
from collections import Counter

IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def stems(folder, exts=IMG_EXT):
    return sorted(os.path.splitext(e.name)[0] for e in os.scandir(folder)
                  if e.is_file() and e.name.lower().endswith(exts))


def riqa_doc(line_id):
    return line_id.rsplit("-", 1)[0]


def yok_page_of_line(line_id):
    return line_id.rsplit("_", 1)[0]


def yok_thesis(page_id):
    return page_id.split("_", 1)[0]


def write_list(path, items):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for x in items:
            f.write(f"{x}\n")


def main():
    ap = argparse.ArgumentParser()
    root = r"g:\My Drive\Tübitak 3 - Ottoman Turkish\Veri_Setleri"
    ap.add_argument("--riqa-root", default=os.path.join(root, "riqa-osmanlıca"))
    ap.add_argument("--page-level-root", default=os.path.join(
        root, "clean_dataset", "page_level_data_set_2317_pages_for_fine-tuning_train_test_val"))
    ap.add_argument("--bootstrap-root", default=os.path.join(root, "ground_truth_line_based_dataset-arabic"))
    ap.add_argument("--makhzan-root", default=os.path.join(root, "OpenITI_Makhzan"))
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args()

    repo = args.repo
    out = {}

    # ------------------------------------------------------------------ Riqa
    all_riqa = stems(os.path.join(args.riqa_root, "images"))
    test_dir = os.path.join(repo, "test_data", "Riqa_157_test_set", "ground_truth")
    riqa_test = sorted(os.path.splitext(f)[0] for f in os.listdir(test_dir) if f.endswith(".txt"))
    meta = json.load(open(os.path.join(repo, "test_data", "Riqa_157_test_set", "riqa_157_metadata.json"), encoding="utf-8"))
    riqa_112 = sorted(m["key"] for m in meta if m["is_in_112_set"])
    riqa_train = sorted(set(all_riqa) - set(riqa_test))
    test_docs = Counter(riqa_doc(x) for x in riqa_test)
    train_docs = Counter(riqa_doc(x) for x in riqa_train)
    shared_docs = sorted(set(test_docs) & set(train_docs))
    lines_in_shared = sum(test_docs[d] for d in shared_docs)
    docs_112 = Counter(riqa_doc(x) for x in riqa_112)
    out["riqa"] = {
        "all_curated_lines": len(all_riqa),
        "train_lines": len(riqa_train),
        "test_lines": len(riqa_test),
        "test_lines_missing_from_source_pool": len(set(riqa_test) - set(all_riqa)),
        "test_doc_images": len(test_docs),
        "train_doc_images": len(train_docs),
        "test_doc_images_shared_with_train": len(shared_docs),
        "test_doc_images_unique_to_test": len(test_docs) - len(shared_docs),
        "test_lines_from_shared_doc_images": lines_in_shared,
        "test_lines_from_unshared_doc_images": len(riqa_test) - lines_in_shared,
        "riqa112_lines": len(riqa_112),
        "riqa112_doc_images": len(docs_112),
        "max_lines_per_test_doc_image": max(test_docs.values()),
        "writer_level_overlap": "not computable: no scribe/writer identifier exists in the Osmanlica.com export",
        "volume_level_overlap": "not computable: the export identifies document images by UUID only; no volume/register identifier",
    }
    write_list(os.path.join(repo, "splits", "riqa_curated_train_1418.txt"), riqa_train)
    write_list(os.path.join(repo, "splits", "riqa_test_157.txt"), riqa_test)
    write_list(os.path.join(repo, "splits", "riqa_test_112_conditional.txt"), riqa_112)

    # ------------------------------------------------------------ YOK pages
    pl = {sp: stems(os.path.join(args.page_level_root, sp, "images")) for sp in ("train", "val", "test")}
    for sp, ids in pl.items():
        write_list(os.path.join(repo, "splits", f"yok_pages_azra1_{sp}.txt"), ids)
    bs = {sp: stems(os.path.join(args.bootstrap_root, sp)) for sp in ("train", "val", "test")}
    for sp, ids in bs.items():
        p = os.path.join(repo, "splits", f"bootstrap_lines_{sp}.csv")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["line_id", "yok_page_id", "thesis_id"])
            for lid in ids:
                pg = yok_page_of_line(lid)
                w.writerow([lid, pg, yok_thesis(pg)])
    bs_pages = {sp: set(yok_page_of_line(x) for x in ids) for sp, ids in bs.items()}
    a1_train = set(pl["train"])
    a1_all = set(pl["train"]) | set(pl["val"]) | set(pl["test"])
    bs_all = bs_pages["train"] | bs_pages["val"] | bs_pages["test"]

    def lines_on(pages, sp):
        return sum(1 for x in bs[sp] if yok_page_of_line(x) in pages)

    out["yok"] = {
        "azra1_pages": {sp: len(v) for sp, v in pl.items()},
        "azra1_theses": {sp: len(set(yok_thesis(p) for p in v)) for sp, v in pl.items()},
        "bootstrap_lines": {sp: len(v) for sp, v in bs.items()},
        "bootstrap_pages": {sp: len(v) for sp, v in bs_pages.items()},
        "bootstrap_unique_pages_all_splits": len(bs_all),
        "bootstrap_theses_all_splits": len(set(yok_thesis(p) for p in bs_all)),
        "azra1_train_pages_reused_in_bootstrap_train": len(a1_train & bs_pages["train"]),
        "azra1_train_pages_reused_in_any_bootstrap_split": len(a1_train & bs_all),
        "bootstrap_val_pages_seen_by_azra1_training": len(bs_pages["val"] & a1_train),
        "bootstrap_test_pages_seen_by_azra1_training": len(bs_pages["test"] & a1_train),
        "bootstrap_val_lines_on_azra1_training_pages": lines_on(a1_train, "val"),
        "bootstrap_test_lines_on_azra1_training_pages": lines_on(a1_train, "test"),
        "bootstrap_pages_not_in_any_azra1_split": len(bs_all - a1_all),
        "bootstrap_internal_page_overlap": {
            "train_val": len(bs_pages["train"] & bs_pages["val"]),
            "train_test": len(bs_pages["train"] & bs_pages["test"]),
            "val_test": len(bs_pages["val"] & bs_pages["test"]),
        },
        "note": "Azra 1 page splits = clean_dataset/page_level_data_set_2317_pages_for_fine-tuning_train_test_val; "
                "bootstrapped line splits = ground_truth_line_based_dataset-arabic (directory listings at audit time).",
    }

    # ------------------------------------------------------------- MAKHZAN
    mk_dir = os.path.join(repo, "test_data", "MAKHZAN_142_test_set", "images")
    mk = stems(mk_dir)
    import xml.etree.ElementTree as ET
    ns = {"a": "http://www.loc.gov/standards/alto/ns-v4#"}
    meta_cache = {}

    def page_meta(doc, page):
        key = (doc, page)
        if key not in meta_cache:
            m = {"lang": "", "script": "", "call_no": "", "transcriber": ""}
            xp = os.path.join(args.makhzan_root, f"Doc{doc}", f"{doc}_{page}.xml")
            if os.path.exists(xp):
                root_el = ET.parse(xp).getroot()
                pg = root_el.find(".//a:Page", ns)
                if pg is not None:
                    m["lang"] = pg.attrib.get("LANG", "")
                for t in root_el.findall(".//a:OtherTag", ns):
                    lab = t.attrib.get("LABEL", "").lower()
                    val = (t.text or "").strip()
                    if lab == "script":
                        m["script"] = val
                    elif lab == "call no":
                        m["call_no"] = val
                    elif lab == "transcription":
                        m["transcriber"] = val
            meta_cache[key] = m
        return meta_cache[key]

    rows = []
    for lid in mk:
        doc, page, _ = lid.split("_", 2)
        m = page_meta(doc, page)
        rows.append((lid, doc, f"{doc}_{page}", m["lang"], m["script"], m["call_no"], m["transcriber"]))
    with open(os.path.join(repo, "splits", "makhzan_142.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["line_id", "manuscript_id", "page_id", "alto_lang", "alto_script", "call_no", "transcriber"])
        w.writerows(rows)
    out["makhzan"] = {
        "lines": len(rows),
        "manuscripts": len(set(r[1] for r in rows)),
        "pages": len(set(r[2] for r in rows)),
        "max_lines_per_page": max(Counter(r[2] for r in rows).values()),
        "lines_by_alto_lang": dict(Counter(r[3] or "missing" for r in rows)),
        "lines_by_alto_script": dict(Counter(r[4] or "missing" for r in rows)),
        "transcribers": dict(Counter(r[6] or "missing" for r in rows)),
    }

    dst = os.path.join(repo, "evaluation_results", "summary", "provenance_overlap.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
