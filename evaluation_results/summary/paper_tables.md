
### thresh

| Threshold | Retained crops, 30 pages | Projected yield | Mean ratio | Audited pairs kept | Mean rubric | Rubric ≥ 75 | Rubric = 0 |
|---|---|---|---|---|---|---|---|
| 0.50 | 414 / 1,193 (34.70%) | 39,114 | 0.635 | 286 / 300 | 82.95 | 90.9% | 3.15% |
| 0.55 | 301 / 1,193 (25.23%) | 28,438 | 0.660 | 276 / 300 | 83.51 | 91.7% | 2.90% |
| 0.60 (selected) | 181 / 1,193 (15.17%) | 17,101 | 0.696 | 259 / 300 | 84.46 | 92.7% | 2.32% |
| 0.65 | 98 / 1,193 (8.21%) | 9,259 | 0.732 | 197 / 300 | 87.31 | 95.9% | 0.51% |
| 0.70 | 53 / 1,193 (4.44%) | 5,007 | 0.769 | 135 / 300 | 89.81 | 97.8% | 0.00% |
| 0.80 | 3 / 1,193 (0.25%) | 283 | 0.814 | 30 / 300 | 93.33 | 96.7% | 0.00% |

### audit

| Score | Criterion | Pairs (%) | Ya/kaf code point | Count (% of ya or kaf) |
|---|---|---|---|---|
| 100 | Readable match, no lexical error | 141 (47.0%) | Arabic yeh ي (U+064A) | 1,150 (59.3%) |
| 75 | One minor letter confusion or boundary-word omission | 125 (41.7%) | Alef maksura ى (U+0649) | 626 (32.3%) |
| 50 | Several letter confusions or partial truncation | 15 (5.0%) | Farsi yeh ی (U+06CC) | 164 (8.5%) |
| 25 | Only isolated words match the crop | 2 (0.7%) | Arabic kaf ك (U+0643) | 442 (75.7%) |
| 0 | Wrong alignment, empty or illegible crop | 17 (5.7%) | Ng / sağır kef ڭ (U+06AD) | 98 (16.8%) |
|  |  |  | Keheh ک (U+06A9) | 44 (7.5%) |
| All | mean 80.92 [78.00, 83.67]; ≥ 75: 266 (88.7%) | 300 (100%) | Pseudo-label characters | 24,400 |

### seg

| Quantity | Numerator / denominator | Value |
|---|---|---|
| Precision (IoU ≥ 0.50) | matched boxes / AHDoc boxes = 291 / 1,494 | 19.48% |
| Recall (IoU ≥ 0.50) | matched lines / annotated lines = 291 / 778 | 37.40% |
| F1 | 2PR / (P + R) | 25.62% |
| Over-segmentation | annotated lines split over ≥ 2 boxes / annotated lines = 275 / 778 | 35.35% |
| Under-segmentation | boxes covering ≥ 2 lines / AHDoc boxes = 258 / 1,494 | 17.27% |
| Unmatched annotated lines | 487 / 778 | 62.60% |
| Alignment-filter rejection (full corpus) | rejected crops / candidate crops = 87,081 / 112,714 | 77.26% |
| Rejected sample: noise boxes | 60 / 100 | 60% |
| Rejected sample: partial lines | 14 / 100 | 14% |
| Rejected sample: valid full lines | 26 / 100 | 26% |

### bench

| Benchmark | Lines (ref. chars) | Source | Bootstrap clusters | Script / language | Overlap with training data |
|---|---|---|---|---|---|
| Riqa-157 (primary) | 157 (13,969) | Osmanlica.com, held-out lines | 66 document images | Riqa; Ottoman Turkish | all 66 document images also contribute training lines (line-level split); writer identity not recorded |
| Riqa-112 (conditional subset) | 112 (10,425) | Riqa-157 lines with non-empty Osmanlica.com output | 54 document images | Riqa; Ottoman Turkish | as Riqa-157 |
| MAKHZAN-142 (cross-style) | 142 (6,645) | OpenITI MAKHZAN (eScriptorium) | 105 pages (25 manuscripts) | Naskh 127, Ta‘līq 10, Dīvānī 3, Naskh/Shikaste 1, Riqa 1; ALTO LANG = ota for 142 lines | no line, page or manuscript of this source in any training set |

### train

| Model | Training data | Trainable parameters | LR (schedule) | Batch × accum. = effective | Epochs / steps; stopping rule | Source | Instruction prompt |
|---|---|---|---|---|---|---|---|
| Azra 1 | 1,418 lines + 2,000 pages | r = 16, α = 32 (39.8M) | 1e-5 cosine | 1 × 16 = 16 | 5 / 1,070; best eval loss (= last) | checkpoint logs | vlm_instruction_prompt_two_sentence.txt |
| Azra 2-matched | 22,068 bootstrapped lines | r = 16, α = 32 (39,774,208) | 1e-5 cosine | 1 × 16 = 16 | 5 / 6,900; best eval loss | training log + executed script | vlm_instruction_prompt.txt |
| Azra 2-scaled | 23,071 bootstrapped lines | r = 32, α = 64, + projector (82.2M) | 3e-5 cosine | 14 × 2 = 28 | 4.55 / 3,750; early stop (patience 5), best 3,125 | checkpoint logs | vlm_instruction_prompt_two_sentence.txt |
| Azra 1 → Continued | Azra 1 adapter + 23,071 bootstrapped lines | r = 16, α = 32 (39.8M) | 5e-6 cosine | 2 × 8 = 16 | 1 / 1,442; fixed | script + history log | vlm_instruction_prompt.txt |
| Azra Joint | 1,418 curated + 23,071 bootstrapped lines | r = 16, α = 32 (39.8M) | 1e-5 cosine | 2 × 8 = 16 | 1 / 1,531; fixed | script + history log | vlm_instruction_prompt.txt |
| CRNN+CTC (Curated) | 1,418 curated lines | full network, random init. (8.74M) | 1e-3 cosine (per epoch) | 32 × 1 = 32 | 40 / –; fixed, last epoch | script + summary log | – |
| CRNN+CTC (Joint) | 24,489 curated + bootstrapped lines | full network, random init. (8.79M) | 1e-3 cosine (per epoch) | 64 × 1 = 64 | 15 / –; fixed, last epoch | script + summary log | – |

### zeroshot

| Zero-shot control | Riqa-157 CER raw | Riqa-157 CER, truncated | Riqa-157 S / D / I | MAKHZAN CER raw | MAKHZAN CER norm. | MAKHZAN S / D / I |
|---|---|---|---|---|---|---|
| Vanilla Qwen2.5-VL-3B | 816.64% | 95.55% | 11,566 / 17 / 102,494 | 780.35% | 787.17% | 4,879 / 84 / 46,891 |
| sherif1313 (untied) | 2750.79% | 97.91% | 11,121 / 4 / 373,133 | 5266.06% | 5326.74% | 5,018 / 0 / 344,912 |
| Base Model (sherif1313, tied) | 49.67% | 49.55% | 4,025 / 2,278 / 635 | 47.93% | 33.05% | 1,162 / 462 / 1,561 |

### riqa157

| System | CER raw % [95% CI] | CER norm. % [95% CI] | WER raw / norm. % | chrF++ raw / norm. | S / D / I |
|---|---|---|---|---|---|
| **Cross-lingual transfer regimes (sherif1313 + LoRA)** | | | | | |
| Azra 1 | 21.93 [19.4, 24.6] | 21.48 [18.9, 24.2] | 65.07 / 64.01 | 51.77 / 52.85 | 1,593 / 786 / 685 |
| Azra 2-matched | 35.95 [33.5, 38.7] | 29.65 [26.9, 32.8] | 80.40 / 71.48 | 31.50 / 42.34 | 2,897 / 1,428 / 697 |
| Azra 2-scaled | 41.63 [34.6, 53.5] | 34.92 [27.5, 47.0] | 87.15 / 76.60 | 31.19 / 42.95 | 3,021 / 1,229 / 1,565 |
| Azra 1 → Continued | 32.57 [30.2, 35.0] | 26.63 [23.9, 29.4] | 78.31 / 69.00 | 34.04 / 44.92 | 2,590 / 1,407 / 553 |
| Azra Joint | 36.42 [29.2, 49.3] | 32.64 [25.3, 45.7] | 85.06 / 79.25 | 36.37 / 43.06 | 2,511 / 1,112 / 1,465 |
| **No-transfer control (CRNN+CTC from scratch)** | | | | | |
| CRNN+CTC (Curated) | 17.11 [14.8, 19.5] | 16.87 [14.6, 19.2] | 62.00 / 61.74 | 55.61 / 55.92 | 1,087 / 914 / 389 |
| CRNN+CTC (Joint) | 17.25 [15.1, 19.5] | 16.95 [14.8, 19.2] | 60.12 / 59.65 | 55.81 / 56.30 | 1,075 / 905 / 429 |
| **References** | | | | | |
| Base Model (sherif1313, tied) | 49.67 [46.6, 52.8] | 45.40 [42.0, 48.8] | 100.47 / 98.29 | 19.16 / 23.37 | 4,025 / 2,278 / 635 |
| Osmanlica.com | 49.30 [42.1, 57.3] | 49.14 [42.0, 57.2] | 70.54 / 70.20 | 39.01 / 39.24 | 632 / 6,159 / 96 |
| TrOCR-Arabic (zero-shot) | 98.38 [97.4, 99.2] | 98.27 [97.3, 99.2] | 100.64 / 100.64 | 0.58 / 0.67 | 1,033 / 12,681 / 29 |

### riqa112

| System | CER raw % [95% CI] | CER norm. % [95% CI] | WER raw / norm. % | chrF++ raw / norm. |
|---|---|---|---|---|
| **Cross-lingual transfer regimes (sherif1313 + LoRA)** | | | | |
| Azra 1 | 20.56 [18.2, 23.1] | 20.10 [17.6, 22.7] | 63.48 / 62.38 | 53.45 / 54.55 |
| Azra 2-matched | 34.02 [32.3, 35.9] | 27.51 [25.6, 29.6] | 79.84 / 69.76 | 32.31 / 43.89 |
| Azra 2-scaled | 40.38 [32.5, 56.1] | 33.34 [25.2, 49.1] | 86.98 / 75.46 | 32.70 / 45.32 |
| Azra 1 → Continued | 31.00 [28.8, 33.3] | 24.87 [22.4, 27.4] | 77.30 / 67.05 | 35.18 / 46.68 |
| Azra Joint | 36.64 [28.1, 53.5] | 32.83 [24.1, 49.8] | 85.71 / 79.38 | 37.23 / 44.10 |
| **No-transfer control (CRNN+CTC from scratch)** | | | | |
| CRNN+CTC (Curated) | 16.53 [13.9, 19.3] | 16.34 [13.7, 19.1] | 60.25 / 60.08 | 57.15 / 57.38 |
| CRNN+CTC (Joint) | 16.51 [14.2, 18.9] | 16.22 [13.9, 18.7] | 58.24 / 57.78 | 57.35 / 57.75 |
| **References** | | | | |
| Base Model (sherif1313, tied) | 47.63 [45.0, 50.2] | 43.39 [40.3, 46.4] | 99.48 / 97.06 | 20.03 / 24.64 |
| Osmanlica.com | 32.07 [28.8, 35.8] | 31.87 [28.6, 35.6] | 60.25 / 59.79 | 50.12 / 50.40 |
| TrOCR-Arabic (zero-shot) | 98.80 [97.8, 99.6] | 98.72 [97.6, 99.6] | 100.46 / 100.46 | 0.45 / 0.51 |

### makhzan

| System | CER raw % [95% CI] | CER norm. % [95% CI] | WER raw / norm. % | chrF++ raw / norm. | S / D / I |
|---|---|---|---|---|---|
| **Cross-lingual transfer regimes (sherif1313 + LoRA)** | | | | | |
| Azra 1 | 36.04 [33.0, 39.2] | 28.38 [25.5, 31.4] | 95.48 / 85.29 | 31.58 / 44.58 | 1,356 / 321 / 718 |
| Azra 2-matched | 35.52 [32.8, 38.4] | 33.22 [30.6, 36.0] | 90.71 / 88.33 | 35.86 / 39.02 | 1,136 / 498 / 726 |
| Azra 2-scaled | 36.46 [33.1, 39.8] | 34.14 [31.0, 37.3] | 90.71 / 88.17 | 35.78 / 39.24 | 1,174 / 425 / 824 |
| Azra 1 → Continued | 31.51 [28.7, 34.4] | 29.21 [26.6, 31.9] | 87.35 / 84.88 | 38.98 / 42.61 | 997 / 461 / 636 |
| Azra Joint | 30.97 [28.4, 33.6] | 28.68 [26.4, 31.1] | 89.81 / 87.02 | 39.51 / 43.09 | 1,020 / 400 / 638 |
| **No-transfer control (CRNN+CTC from scratch)** | | | | | |
| CRNN+CTC (Curated) | 69.38 [67.6, 71.1] | 66.47 [64.6, 68.3] | 100.16 / 99.92 | 8.24 / 10.20 | 2,465 / 1,989 / 156 |
| CRNN+CTC (Joint) | 45.78 [43.3, 48.2] | 44.59 [42.2, 46.8] | 97.62 / 97.29 | 21.27 / 22.44 | 1,309 / 1,358 / 375 |
| **References** | | | | | |
| Base Model (sherif1313, tied) | 47.93 [36.5, 65.7] | 33.05 [27.9, 41.4] | 93.92 / 90.30 | 34.39 / 39.31 | 1,162 / 462 / 1,561 |
| Osmanlica.com | 51.30 [46.6, 55.8] | 46.69 [41.8, 51.5] | 84.47 / 74.03 | 29.16 / 41.95 | 527 / 2,781 / 101 |
| TrOCR-Arabic (zero-shot) | 95.83 [94.6, 97.0] | 95.73 [94.5, 96.9] | 104.27 / 104.19 | 1.70 / 1.78 | 1,104 / 5,170 / 94 |

### pairs

| Benchmark | Difference A − B | Metric | Δ pp [95% CI] | p | p_Holm | p_TOST | Outcome (Holm, α = 0.05) |
|---|---|---|---|---|---|---|---|
| Riqa-157 | CRNN+CTC (Curated) − Azra 1 | CER raw | −4.82 [−6.29, −3.41] | ≤ 0.0001 | ≤ 0.0066 | 1.0000 | CRNN+CTC (Curated) lower |
| MAKHZAN-142 | CRNN+CTC (Curated) − Azra 1 | CER raw | +33.33 [+30.72, +35.95] | ≤ 0.0001 | ≤ 0.0066 | 1.0000 | Azra 1 lower |
| MAKHZAN-142 | CRNN+CTC (Curated) − Azra 1 | CER norm. | +38.10 [+35.43, +40.77] | ≤ 0.0001 | ≤ 0.0066 | 1.0000 | Azra 1 lower |
| Riqa-157 | Azra 1 − Azra 2-matched | CER raw | −14.02 [−15.56, −12.43] | ≤ 0.0001 | ≤ 0.0066 | 1.0000 | Azra 1 lower |
| MAKHZAN-142 | Azra 1 − Azra 2-matched | CER raw | +0.53 [−1.60, +2.43] | 0.6260 | 1.0000 | 0.0685 | no significant difference |
| MAKHZAN-142 | Azra 1 − Azra 2-matched | CER norm. | −4.85 [−6.98, −2.99] | ≤ 0.0001 | ≤ 0.0066 | 0.9991 | Azra 1 lower |
| Riqa-157 | Azra 1 − Azra 1 → Continued | CER raw | −10.64 [−11.68, −9.58] | ≤ 0.0001 | ≤ 0.0066 | 1.0000 | Azra 1 lower |
| Riqa-157 | Azra 1 − Azra Joint | CER raw | −14.49 [−26.14, −8.72] | ≤ 0.0001 | ≤ 0.0066 | 1.0000 | Azra 1 lower |
| MAKHZAN-142 | Azra 1 − Azra 1 → Continued | CER raw | +4.53 [+2.91, +6.14] | ≤ 0.0001 | ≤ 0.0066 | 0.9990 | Azra 1 → Continued lower |
| MAKHZAN-142 | Azra 1 − Azra 1 → Continued | CER norm. | −0.84 [−2.31, +0.60] | 0.2454 | 1.0000 | 0.0614 | no significant difference |
| MAKHZAN-142 | Azra 1 − Azra Joint | CER raw | +5.07 [+3.47, +6.64] | ≤ 0.0001 | ≤ 0.0066 | 1.0000 | Azra Joint lower |
| MAKHZAN-142 | Azra 1 − Azra Joint | CER norm. | −0.30 [−1.90, +1.31] | 0.6744 | 1.0000 | 0.0174 | no significant difference; equivalent within ±2.0 pp (post hoc) |
| Riqa-157 | CRNN+CTC (Curated) − CRNN+CTC (Joint) | CER raw | −0.14 [−0.97, +0.68] | 0.7674 | 1.0000 | ≤ 0.0001 | no significant difference; equivalent within ±2.0 pp (post hoc) |
| MAKHZAN-142 | CRNN+CTC (Curated) − CRNN+CTC (Joint) | CER raw | +23.60 [+21.29, +25.88] | ≤ 0.0001 | ≤ 0.0066 | 1.0000 | CRNN+CTC (Joint) lower |
| MAKHZAN-142 | CRNN+CTC (Curated) − CRNN+CTC (Joint) | CER norm. | +21.88 [+19.49, +24.22] | ≤ 0.0001 | ≤ 0.0066 | 1.0000 | CRNN+CTC (Joint) lower |
| Riqa-157 | Azra 1 − Osmanlica.com | CER raw | −27.37 [−34.77, −20.38] | ≤ 0.0001 | ≤ 0.0066 | 1.0000 | Azra 1 lower |
| Riqa-112 | Azra 2-matched − Osmanlica.com | CER norm. | −4.36 [−8.28, −0.77] | 0.0178 | 0.1602 | 0.8977 | no significant difference |

### errors

| Benchmark | System | (a) ya/kaf substitutions | (b) other orthographic variation | (c) recognition failures | Total edits (= S + D + I) |
|---|---|---|---|---|---|
| Riqa-157 | Base Model (sherif1313, tied) | 339 (4.9%; 24.3) | 634 (9.1%; 45.4) | 5,965 (86.0%; 427.0) | 6,938 |
| Riqa-157 | Azra 1 | 39 (1.3%; 2.8) | 316 (10.3%; 22.6) | 2,709 (88.4%; 193.9) | 3,064 |
| Riqa-157 | Azra 2-matched | 683 (13.6%; 48.9) | 454 (9.0%; 32.5) | 3,885 (77.4%; 278.1) | 5,022 |
| Riqa-157 | Azra 2-scaled | 703 (12.1%; 50.3) | 583 (10.0%; 41.7) | 4,529 (77.9%; 324.2) | 5,815 |
| Riqa-157 | Azra 1 → Continued | 628 (13.8%; 45.0) | 419 (9.2%; 30.0) | 3,503 (77.0%; 250.8) | 4,550 |
| Riqa-157 | Azra Joint | 383 (7.5%; 27.4) | 545 (10.7%; 39.0) | 4,160 (81.8%; 297.8) | 5,088 |
| Riqa-157 | CRNN+CTC (Curated) | 14 (0.6%; 1.0) | 315 (13.2%; 22.5) | 2,061 (86.2%; 147.5) | 2,390 |
| Riqa-157 | CRNN+CTC (Joint) | 21 (0.9%; 1.5) | 329 (13.7%; 23.6) | 2,059 (85.5%; 147.4) | 2,409 |
| Riqa-157 | Osmanlica.com | 12 (0.2%; 0.9) | 1,095 (15.9%; 78.4) | 5,780 (83.9%; 413.8) | 6,887 |
| MAKHZAN-142 | Base Model (sherif1313, tied) | 42 (1.3%; 6.3) | 1,129 (35.4%; 169.9) | 2,014 (63.2%; 303.1) | 3,185 |
| MAKHZAN-142 | Azra 1 | 396 (16.5%; 59.6) | 321 (13.4%; 48.3) | 1,678 (70.1%; 252.5) | 2,395 |
| MAKHZAN-142 | Azra 2-matched | 71 (3.0%; 10.7) | 370 (15.7%; 55.7) | 1,919 (81.3%; 288.8) | 2,360 |
| MAKHZAN-142 | Azra 2-scaled | 76 (3.1%; 11.4) | 352 (14.5%; 53.0) | 1,995 (82.3%; 300.2) | 2,423 |
| MAKHZAN-142 | Azra 1 → Continued | 69 (3.3%; 10.4) | 326 (15.6%; 49.1) | 1,699 (81.1%; 255.7) | 2,094 |
| MAKHZAN-142 | Azra Joint | 69 (3.4%; 10.4) | 337 (16.4%; 50.7) | 1,652 (80.3%; 248.6) | 2,058 |
| MAKHZAN-142 | CRNN+CTC (Curated) | 98 (2.1%; 14.7) | 428 (9.3%; 64.4) | 4,084 (88.6%; 614.6) | 4,610 |
| MAKHZAN-142 | CRNN+CTC (Joint) | 30 (1.0%; 4.5) | 323 (10.6%; 48.6) | 2,689 (88.4%; 404.7) | 3,042 |
| MAKHZAN-142 | Osmanlica.com | 234 (6.9%; 35.2) | 669 (19.6%; 100.7) | 2,506 (73.5%; 377.1) | 3,409 |

### normtab

| Code point | Unicode name | Action | Target | Target name |
|---|---|---|---|---|
| U+064A | ARABIC LETTER YEH | map | U+06CC | ARABIC LETTER FARSI YEH |
| U+0649 | ARABIC LETTER ALEF MAKSURA | map | U+06CC | ARABIC LETTER FARSI YEH |
| U+0643 | ARABIC LETTER KAF | map | U+06A9 | ARABIC LETTER KEHEH |
| U+06AD | ARABIC LETTER NG | map | U+06A9 | ARABIC LETTER KEHEH |
| U+064B | ARABIC FATHATAN | delete |  |  |
| U+064C | ARABIC DAMMATAN | delete |  |  |
| U+064D | ARABIC KASRATAN | delete |  |  |
| U+064E | ARABIC FATHA | delete |  |  |
| U+064F | ARABIC DAMMA | delete |  |  |
| U+0650 | ARABIC KASRA | delete |  |  |
| U+0651 | ARABIC SHADDA | delete |  |  |
| U+0652 | ARABIC SUKUN | delete |  |  |
| U+0653 | ARABIC MADDAH ABOVE | delete |  |  |
| U+0654 | ARABIC HAMZA ABOVE | delete |  |  |
| U+0655 | ARABIC HAMZA BELOW | delete |  |  |
| U+0656 | ARABIC SUBSCRIPT ALEF | delete |  |  |
| U+0657 | ARABIC INVERTED DAMMA | delete |  |  |
| U+0658 | ARABIC MARK NOON GHUNNA | delete |  |  |
| U+0659 | ARABIC ZWARAKAY | delete |  |  |
| U+065A | ARABIC VOWEL SIGN SMALL V ABOVE | delete |  |  |
| U+065B | ARABIC VOWEL SIGN INVERTED SMALL V ABOVE | delete |  |  |
| U+065C | ARABIC VOWEL SIGN DOT BELOW | delete |  |  |
| U+065D | ARABIC REVERSED DAMMA | delete |  |  |
| U+065E | ARABIC FATHA WITH TWO DOTS | delete |  |  |
| U+065F | ARABIC WAVY HAMZA BELOW | delete |  |  |
| U+0670 | ARABIC LETTER SUPERSCRIPT ALEF | delete |  |  |
| U+0640 | ARABIC TATWEEL | delete |  |  |
| U+200C | ZERO WIDTH NON-JOINER | delete |  |  |
| U+200D | ZERO WIDTH JOINER | delete |  |  |

### replic

| Model | Initialisation | Optimiser / weight decay / grad. clip / warm-up | Precision | Decoding / input |
|---|---|---|---|---|
| Zero-shot controls | Qwen2.5-VL-3B-Instruct; sherif1313 untied and tied | no training | bf16 | greedy, max_new_tokens = 512, repetition penalty 1.0 |
| Azra 1 | sherif1313, tied | paged_adamw_8bit / 0.0 / 0.5 / 0.1 | bf16 + tf32 | greedy; image 256–768 × 28² px |
| Azra 2-matched | sherif1313, tied | adamw_8bit / 0.01 / 1.0 / 0.05 | bf16 + tf32 | greedy; image 256–768 × 28² px |
| Azra 2-scaled | sherif1313, tied | adamw_torch / 0.0 / 1.0 / 0.05 | bf16 + tf32 | greedy; image 4–256 × 28² px |
| Azra 1 → Continued, Azra Joint | Azra 1 adapter (Continued); new adapter on tied sherif1313 (Joint) | AdamW / 0.01 / 1.0 / 0.05 | bf16 autocast | greedy; image 256–768 × 28² px |
| CRNN+CTC (Curated, Joint) | random | AdamW / 1e-4 / 5.0 / none | bf16 autocast | greedy CTC; height 64 px, width ≤ 1024 px; vocabulary 70 / 156 incl. blank |
| TrOCR-Arabic (zero-shot) | RayR1/trocr-base-arabic-handwritten | no training | fp32 | greedy, max_new_tokens = 160, 384 × 384 px |
