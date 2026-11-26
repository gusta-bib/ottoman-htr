# Osman Ağa test set (201 lines, 97 pages)

Line-level test set derived from the Osman Agha part of the CHURRO dataset (Semnani et al., EMNLP 2025):
the autograph memoir of Osman Ağa of Temeşvar (1724), British Library MS Or. 3213.

* `manifest.csv` — one row per candidate line (215): folio, page/line index, alignment pool
  (`survived_alignment` = accepted by our aligner, `failed_alignment` = rejected), page-XML text, the verified
  reference text (`gold_text`), the expert decision (`KEEP_XML`, `FIX`, `DROP`), the automatic pre-screen decision
  and the review date. Evaluation uses the 201 rows with `audit_by = human` and `decision != DROP`.
* Every line was checked against its image by an expert reader of Ottoman Turkish (O. Alpoğlu).
* The line images are not redistributed (CHURRO: permission granted for research use); they can be obtained from
  the CHURRO dataset and cropped with the identifiers in the manifest.

Predictions of the six VLM configurations: `evaluation_results/osman_aga_201/predictions/`.
Corpus metrics, page-cluster bootstrap CIs (B = 10,000) and Holm-corrected pairwise tests:
`evaluation_results/osman_aga_201/statistics/` (produced with
`training_and_evaluation/evaluation/evaluate_external_gold.py`; all systems were run with
`run_vlm_inference.py` and the one-sentence prompt).
