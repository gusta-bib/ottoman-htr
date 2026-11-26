#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
htr_stats.py - statistics engine shared by every evaluation entry point.

Estimands (all corpus-level, never averages of line scores):
  CER  = sum of character edit operations / sum of reference characters
  WER  = sum of word edit operations      / sum of reference words
  chrF++ = sacreBLEU chrF (char_order=6, word_order=2, beta=2) computed from the
           n-gram statistics summed over all lines (== sacrebleu.corpus_chrf)
Each metric is reported on raw strings (after tag stripping and line joining,
see normalization_policy.clean_raw_output) and on canonically normalised strings
(normalization_policy.normalize_ottoman_text).

Uncertainty: cluster (block) bootstrap.  The resampling unit is a page or document
image ("cluster"); in every replicate the clusters are drawn with replacement and
ALL corpus statistics are recomputed from the summed edit counts / reference
lengths / chrF n-gram statistics of the drawn lines.  The same cluster draws are
used for every system of a benchmark, so differences are paired.

p-values: two-sided percentile (CI-inversion) bootstrap p-value
    p = 2 * min( P*(delta <= 0), P*(delta >= 0) ),
bounded below by the Monte-Carlo resolution 1/B.  Values at that bound are
reported as "p <= 1/B" (e.g. "p ≤ 0.0001" for B = 10,000), never as "p < ...".
Holm-Bonferroni adjustment is applied within each (benchmark, metric) family.
Equivalence (TOST, post hoc margin) is declared when the 90% bootstrap interval
of the difference lies inside (-margin, +margin); its p-value is
    p_TOST = max( P*(delta >= +margin), P*(delta <= -margin) ).
"""

import itertools
import math
import os
import sys

import numpy as np
import sacrebleu
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalization_policy import clean_raw_output, normalize_ottoman_text  # noqa: E402

CHRF = sacrebleu.metrics.CHRF(char_order=6, word_order=2, beta=2)
N_CHRF_STATS = 3 * (6 + 2)
B_DEFAULT = 10_000
SEED_DEFAULT = 42


# --------------------------------------------------------------------------- line level
def edit_counts(ref, hyp):
    """Return (S, D, I) of an optimal Levenshtein alignment of two sequences."""
    if len(ref) == 0:
        return 0, 0, len(hyp)
    if len(hyp) == 0:
        return 0, len(ref), 0
    s = d = i = 0
    for op in Levenshtein.editops(ref, hyp):
        t = op.tag
        if t == "replace":
            s += 1
        elif t == "delete":
            d += 1
        else:
            i += 1
    return s, d, i


def chrf_stats(hyps, refs):
    """Per-line chrF++ sufficient statistics (n_lines x 24 int array)."""
    stats = CHRF._extract_corpus_statistics(list(hyps), [list(refs)])
    return np.asarray(stats, dtype=np.float64).reshape(len(hyps), N_CHRF_STATS)


def chrf_from_stats(S):
    """Vectorised sacreBLEU chrF (eps_smoothing=False) from summed statistics.

    S: (..., 24) array of summed [hyp, ref, match] counts per order.
    Returns chrF in [0, 100] with the same effective-order rule as sacreBLEU.
    """
    S = np.asarray(S, dtype=np.float64)
    n_hyp = S[..., 0::3]
    n_ref = S[..., 1::3]
    n_match = S[..., 2::3]
    valid = (n_hyp > 0) & (n_ref > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(n_hyp > 0, n_match / np.where(n_hyp > 0, n_hyp, 1), 0.0)
        rec = np.where(n_ref > 0, n_match / np.where(n_ref > 0, n_ref, 1), 0.0)
    eff = valid.sum(axis=-1)
    sp = np.where(valid, prec, 0.0).sum(axis=-1)
    sr = np.where(valid, rec, 0.0).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ap = np.where(eff > 0, sp / np.maximum(eff, 1), 0.0)
        ar = np.where(eff > 0, sr / np.maximum(eff, 1), 0.0)
        f = 4.0  # beta^2
        score = np.where(ap + ar > 0, (1 + f) * ap * ar / np.where(f * ap + ar > 0, f * ap + ar, 1), 0.0)
    return 100.0 * score


def line_table(refs, hyps):
    """Compute every per-line sufficient statistic for one system.

    refs, hyps: lists of strings (already passed through clean_raw_output).
    Returns dict of numpy arrays (one entry per line).
    """
    n = len(refs)
    out = {k: np.zeros(n) for k in (
        "raw_s", "raw_d", "raw_i", "raw_len", "norm_s", "norm_d", "norm_i", "norm_len",
        "raw_wed", "raw_wlen", "norm_wed", "norm_wlen", "trunc_ed", "empty")}
    nrefs, nhyps = [], []
    for k, (r, h) in enumerate(zip(refs, hyps)):
        s, d, i = edit_counts(r, h)
        out["raw_s"][k], out["raw_d"][k], out["raw_i"][k], out["raw_len"][k] = s, d, i, len(r)
        out["trunc_ed"][k] = Levenshtein.distance(r, h[: len(r)])
        rn, hn = normalize_ottoman_text(r), normalize_ottoman_text(h)
        nrefs.append(rn)
        nhyps.append(hn)
        s, d, i = edit_counts(rn, hn)
        out["norm_s"][k], out["norm_d"][k], out["norm_i"][k], out["norm_len"][k] = s, d, i, len(rn)
        rw, hw = r.split(), h.split()
        out["raw_wed"][k] = sum(edit_counts(rw, hw)) if (rw or hw) else 0
        out["raw_wlen"][k] = len(rw)
        rnw, hnw = rn.split(), hn.split()
        out["norm_wed"][k] = sum(edit_counts(rnw, hnw)) if (rnw or hnw) else 0
        out["norm_wlen"][k] = len(rnw)
        out["empty"][k] = 1.0 if len(h) == 0 else 0.0
    out["raw_ed"] = out["raw_s"] + out["raw_d"] + out["raw_i"]
    out["norm_ed"] = out["norm_s"] + out["norm_d"] + out["norm_i"]
    out["chrf_raw"] = chrf_stats(hyps, refs)
    out["chrf_norm"] = chrf_stats(nhyps, nrefs)
    return out


# --------------------------------------------------------------------------- metrics
METRICS = {
    # name: (kind, numerator key, denominator key) or ("chrf", stats key)
    "cer_raw": ("ratio", "raw_ed", "raw_len"),
    "cer_norm": ("ratio", "norm_ed", "norm_len"),
    "wer_raw": ("ratio", "raw_wed", "raw_wlen"),
    "wer_norm": ("ratio", "norm_wed", "norm_wlen"),
    "chrf_raw": ("chrf", "chrf_raw"),
    "chrf_norm": ("chrf", "chrf_norm"),
    "cer_trunc": ("ratio", "trunc_ed", "raw_len"),
}


def point(lt, metric):
    spec = METRICS[metric]
    if spec[0] == "ratio":
        return float(lt[spec[1]].sum() / lt[spec[2]].sum())
    return float(chrf_from_stats(lt[spec[1]].sum(axis=0)))


def replicates(lt, metric, W):
    """Metric value in every bootstrap replicate. W: (B, n_lines) line multiplicities."""
    spec = METRICS[metric]
    if spec[0] == "ratio":
        return (W @ lt[spec[1]]) / (W @ lt[spec[2]])
    return chrf_from_stats(W @ lt[spec[1]])


def cluster_weights(cluster_ids, B=B_DEFAULT, seed=SEED_DEFAULT):
    """(B, n_lines) matrix of line multiplicities from a cluster bootstrap."""
    uniq, inv = np.unique(np.asarray(cluster_ids), return_inverse=True)
    C = len(uniq)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, C, size=(B, C))
    counts = np.zeros((B, C), dtype=np.float64)
    np.add.at(counts, (np.repeat(np.arange(B), C), draws.ravel()), 1.0)
    return counts[:, inv], C


def ci(rep, level=0.95):
    a = (1 - level) / 2 * 100
    return float(np.percentile(rep, a)), float(np.percentile(rep, 100 - a))


def summarize_system(lt, W, metrics=("cer_raw", "cer_norm", "wer_raw", "wer_norm", "chrf_raw", "chrf_norm", "cer_trunc")):
    res = {}
    for m in metrics:
        res[m] = point(lt, m)
        res[m + "_ci95"] = ci(replicates(lt, m, W))
    res["n_lines"] = int(len(lt["raw_len"]))
    res["ref_chars"] = int(lt["raw_len"].sum())
    res["ref_chars_norm"] = int(lt["norm_len"].sum())
    res["ref_words"] = int(lt["raw_wlen"].sum())
    res["S"], res["D"], res["I"] = int(lt["raw_s"].sum()), int(lt["raw_d"].sum()), int(lt["raw_i"].sum())
    res["edits"] = int(lt["raw_ed"].sum())
    res["norm_S"], res["norm_D"], res["norm_I"] = int(lt["norm_s"].sum()), int(lt["norm_d"].sum()), int(lt["norm_i"].sum())
    res["empty_outputs"] = int(lt["empty"].sum())
    return res


def boot_p_two_sided(rep_delta, B):
    p = 2.0 * min(float(np.mean(rep_delta <= 0.0)), float(np.mean(rep_delta >= 0.0)))
    return min(1.0, max(p, 1.0 / B))


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals, kind="mergesort")
    adj = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[idx]))
        adj[idx] = run
    return adj


def pairwise_family(tables, W, metric, B, tost_margin=None):
    """All unordered system pairs for one (benchmark, metric) family, Holm-adjusted."""
    names = list(tables.keys())
    reps = {n: replicates(tables[n], metric, W) for n in names}
    pts = {n: point(tables[n], metric) for n in names}
    rows = []
    for a, b in itertools.combinations(names, 2):
        d_rep = reps[a] - reps[b]
        row = {
            "metric": metric, "model_a": a, "model_b": b,
            "value_a": pts[a], "value_b": pts[b], "delta": pts[a] - pts[b],
            "ci95_low": ci(d_rep)[0], "ci95_high": ci(d_rep)[1],
            "ci90_low": ci(d_rep, 0.90)[0], "ci90_high": ci(d_rep, 0.90)[1],
            "p_raw": boot_p_two_sided(d_rep, B),
        }
        row["p_raw_at_floor"] = bool(row["p_raw"] <= 1.0 / B + 1e-15)
        if tost_margin is not None:
            p_t = max(float(np.mean(d_rep >= tost_margin)), float(np.mean(d_rep <= -tost_margin)))
            row["tost_margin"] = tost_margin
            row["p_tost"] = max(p_t, 1.0 / B)
            row["p_tost_at_floor"] = bool(p_t <= 1.0 / B)
            row["equivalent_tost_05"] = bool(row["p_tost"] < 0.05)
        rows.append(row)
    adj = holm(np.array([r["p_raw"] for r in rows]))
    for r, a in zip(rows, adj):
        r["p_holm"] = float(a)
        r["family_size_m"] = len(rows)
        r["sig_holm_05"] = bool(a < 0.05)
    return rows


# --------------------------------------------------------------------------- formatting
def fmt_p(p, at_floor, B=B_DEFAULT, name="p"):
    """Format a bootstrap p-value; values at the Monte-Carlo bound use '≤'."""
    if at_floor:
        return f"{name} ≤ {p:.4f}"
    return f"{name} = {p:.4f}"


def fmt_pct(x, dec=2):
    return f"{100.0 * x:.{dec}f}%"


def fmt_ci_pct(c, dec=1):
    return f"[{100.0 * c[0]:.{dec}f}, {100.0 * c[1]:.{dec}f}]"


def fmt_pp(x, dec=2):
    v = 100.0 * x
    sign = "+" if v >= 0 else "−"
    return f"{sign}{abs(v):.{dec}f}"
