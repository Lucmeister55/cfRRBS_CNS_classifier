# Analyse results from methAtlas deconvolution
#
# Comprehensive mode (--group-file):
#   Builds a predictions table analogous to predict.py output, with S1 group-level
#   and optional S2 subtype-level classification, confusion matrices, F1 stats,
#   and scatter / ROC / misclassification plots.
#
# Legacy mode (--input-files):
#   Ranks each deconv output CSV and writes a ranked CSV per input.

import argparse
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.figure as _mfig
# Paper figures are written as TIFF: always at least 600 dpi, LZW-compressed (lossless)
_orig_savefig = _mfig.Figure.savefig
def _savefig_tiff_aware(self, fname, *a, **kw):
    if str(fname).lower().endswith((".tif", ".tiff")):
        kw["dpi"] = max(kw.get("dpi") or 0, 600); kw.setdefault("pil_kwargs", {"compression": "tiff_lzw"})
    return _orig_savefig(self, fname, *a, **kw)
_mfig.Figure.savefig = _savefig_tiff_aware
import numpy as np
import pandas as pd

# ─── shared plot constants ────────────────────────────────────────────────────
EVAL_COLORS = {
    "correct":     "#2ca02c",
    "2nd correct": "#ff7f0e",
    "3rd correct": "#ffbb78",
    "false":       "#d62728",
}
EVAL_ORDER = ["correct", "2nd correct", "3rd correct", "false"]

# Paper-figure colour palette (matches standalone supfig scripts)
PAPER_COLORS = {
    "correct":     "#1e5fa8",
    "2nd correct": "#62aad4",
    "3rd correct": "#f5b8c4",
    "false":       "#d62728",
}
PAPER_ORDER4 = ["correct", "2nd correct", "3rd correct", "false"]
PAPER_ORDER3 = ["correct", "2nd correct", "false"]
_PAPER_RC = {
    "font.family":         "DejaVu Sans",
    "axes.linewidth":      1.1,
    "xtick.major.width":   1.1,
    "ytick.major.width":   1.1,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "figure.facecolor":    "white",
    "axes.facecolor":      "white",
}

def _fmt_label(code):
    """Format a class code for display:  GBM_RTK1 → GBM, RTK I  |  A_IDH_HG → A IDH, HG"""
    roman = {"1": "I", "2": "II", "3": "III", "4": "IV"}
    parts = str(code).split("_")
    tail  = parts[-1]
    if len(parts) >= 2 and tail in roman:
        prefix = " ".join(parts[:-2])
        mid    = parts[-2]
        return f"{prefix}, {mid} {roman[tail]}".lstrip(", ")
    return code.replace("_", " ")


# ─── argument parsing ─────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Analyse methAtlas deconvolution results.")
    # legacy mode
    p.add_argument("--input-files", nargs="+",
                   help="(legacy) deconvolution CSV files; ranks top-3 per sample")
    # comprehensive mode
    p.add_argument("--group-file", type=Path,
                   help="Group-level deconv output CSV (rows=classes, cols=samples)")
    p.add_argument("--subtype-dir", type=Path,
                   help="Directory with subtype subdirs (e.g. GBM/, IDH/) each containing "
                        "samples_methAtlas_deconv_output.csv")
    p.add_argument("--groups-file", type=Path,
                   help="groupList CSV (columns: class, subtype) for subtype→macro mapping")
    p.add_argument("--flat-regroup", action="store_true",
                   help="--group-file is the deconvolution against the class-level atlas with one column per "
                        "subclass; class calls are the subclass fractions summed per class (--groups-file). "
                        "Used with --hybrid in the published model. Without --hybrid, the subclass call is the "
                        "largest share within the winning class (share = subclass fraction / class total).")
    p.add_argument("--hybrid", action="store_true",
                   help="With --flat-regroup and --subtype-dir: Stage 1 = flat fractions summed per class (--groups-file); "
                        "Stage 2 = the winning class's dedicated subclassifier deconvolution in --subtype-dir "
                        "(subdir named like prepMeth_atlas_refs.py names the class); classes without one fall back "
                        "to the renormalised share.")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--margin-threshold", type=float, default=0.50)
    p.add_argument("--t1-threshold",    type=float, default=0.30)
    p.add_argument("--calibration-tier-map-class", type=Path, default=None,
                   help="CSV (first column = class, plus score_column): Heidelberg score tier matching each CLASS of the groupList "
                        "(scripts/python/classifier/build_calibration_tier_map_class.py); "
                        "used for the class-level calibration figures. If omitted, derived from --calibration-tier-map.")
    p.add_argument("--dilution-mode", action="store_true",
                   help="Derive ground-truth labels from undiluted samples instead of column "
                        "name prefixes. Undiluted = columns without 'dilution' in the name. "
                        "The Stage-2 subtype of each undiluted sample is used as true_label "
                        "for all dilutions of that sample (falls back to Stage-1 class if no "
                        "Stage-2 atlas is available).")
    p.add_argument("--reference-counts", type=Path, default=None,
                   help="TSV (subclass, n_reference): reference samples per subclass, drawn as a ring in the coverage figure.")
    p.add_argument("--repro-mode", action="store_true",
                   help="Replicate series without ground truth: instead of the regular evaluation, check the consistency "
                        "of the calls between replicates of the same tumour (requires --repro-key). Writes "
                        "repro.consistency.tsv (per tumour), repro.pairs.tsv (every replicate pair, intra-run or "
                        "inter-run), repro.summary.txt and plots/repro_consistency.png.")
    p.add_argument("--repro-key", type=Path, default=None,
                   help="TSV with columns sample_id, tumour, sequencing_run: which samples are replicates of the same "
                        "tumour and in which run each was sequenced. sample_id is matched to the end of the column names.")
    p.add_argument("--heidelberg-scores", type=Path, default=None,
                   help="Optional metadata TSV (sheet_2 format) containing Heidelberg calibrated "
                        "scores. When provided, generates supfig6_heidelberg_score.tiff. "
                        "Must have columns: RRBS_data (sample key), heidelberg_class, "
                        "heidelberg_class_score, dx.")
    p.add_argument("--calibration-tier-map", type=Path, default=None,
                   help="Optional CSV (columns: sturgeon_subtype, score_column) mapping each "
                        "sturgeon subtype to the Heidelberg hierarchy tier whose resolution "
                        "matches it (heidelberg_superfamily_score / _family_score / _class_score / "
                        "_subclass_score). When provided together with --heidelberg-scores, "
                        "supfig6 and supfig_calibration_bracket use the per-subtype matched score "
                        "instead of always using heidelberg_class_score. Subtypes absent from the "
                        "map fall back to heidelberg_class_score.")
    return p.parse_args()


# ─── legacy ranked CSV mode ───────────────────────────────────────────────────
def rank_results(results):
    ranking = pd.DataFrame(
        columns=["classification", "tumorpct", "second_class", "second_pct",
                 "third_class", "third_pct"])
    for sample in list(results):
        df = results[[sample]].sort_values(by=sample, ascending=False)
        l = 0
        for d, s in zip(list(ranking.filter(regex="class")),
                        list(ranking.filter(regex="pct"))):
            for i in range(l, len(df)):
                if "CONTR" not in df.iloc[i].name:
                    ranking.loc[sample, d] = df.iloc[i].name
                    ranking.loc[sample, s] = df.iloc[i][sample]
                else:
                    ranking.loc[sample, d] = 0
                if ranking.loc[sample, d] == df.iloc[i].name:
                    l = i + 1
                    break
    ranking["ID"] = ranking.index
    return ranking


# ─── helpers ─────────────────────────────────────────────────────────────────
def _class_to_dir(cls):
    """'MB, G3-4' → 'MBG3G4' — matches prepMeth_atlas_refs.py naming."""
    return cls.replace(" ", "").replace(",", "").replace("-", "G")


def _extract_true_label(col_name):
    """Split label from sample ID at the first _DNA/GSM numeric token.
    'MB, SHH CHL AD_DNA000001_S1'            → 'MB, SHH CHL AD'
    'MB_G3_GSM2403385_7990895159_R05C02'     → 'MB_G3'
    """
    m = re.split(r"_(DNA|GSM)\d+", col_name)
    return m[0] if len(m) > 1 else None


def _extract_sample_id(col_name):
    """Return the sample-ID part (DNA/GSM token onward).
    'MB, SHH CHL AD_DNA000001_S1'            → 'DNA000001_S1'
    'MB_G3_GSM2403385_7990895159_R05C02'     → 'GSM2403385_7990895159_R05C02'
    """
    m = re.search(r"((DNA|GSM)\d+.*)", col_name)
    return m.group(1) if m else col_name


def _top_non_contr(series, n=3):
    """Return (class, fraction) for top-n non-CONTR rows, padded with (None,0)."""
    top = series[~series.index.str.startswith("CONTR")].sort_values(ascending=False)
    result = []
    for i in range(n):
        if i < len(top):
            result.append((top.index[i], float(top.iloc[i])))
        else:
            result.append((None, 0.0))
    return result


def _prediction_margin(t1_frac, t2_frac):
    return float(t1_frac - t2_frac)


# ─── table builders ───────────────────────────────────────────────────────────
def build_predictions(group_df, subtype_dfs, subtype_map):
    """
    group_df   : rows=classes, cols=sample_labels  (group deconv output)
    subtype_dfs: {dir_name: DataFrame} for each subtype atlas
    subtype_map: {group_class: dir_name}  (only entries with a subtype atlas)

    Returns predictions DataFrame, one row per sample.
    """
    rows = []
    for col in group_df.columns:
        true_label = _extract_true_label(col)
        sample_id  = _extract_sample_id(col)

        [(t1c, t1f), (t2c, t2f), (t3c, t3f)] = _top_non_contr(group_df[col])

        s1_margin = _prediction_margin(t1f, t2f)

        # S2 subtype lookup (on promoted T1)
        s2_dir = subtype_map.get(t1c) if t1c else None
        s2_df  = subtype_dfs.get(s2_dir) if s2_dir else None
        if s2_df is not None and col in s2_df.columns:
            [(st1c, st1f), (st2c, st2f), (st3c, st3f)] = _top_non_contr(s2_df[col], n=3)
            s2_margin = _prediction_margin(st1f, st2f)
        else:
            s2_dir = st1c = st2c = st3c = None
            st1f = st2f = st3f = s2_margin = None

        final_label = st1c if st1c else t1c
        rows.append(dict(
            sample_id=sample_id,
            s1_T1_class=t1c, s1_T1_fraction=t1f,
            s1_T2_class=t2c, s1_T2_fraction=t2f,
            s1_T3_class=t3c, s1_T3_fraction=t3f,
            s1_prediction_margin=s1_margin,
            s2_subclassifier=s2_dir,
            s2_T1_subtype=st1c, s2_T1_fraction=st1f,
            s2_T2_subtype=st2c, s2_T2_fraction=st2f,
            s2_T3_subtype=st3c, s2_T3_fraction=st3f,
            s2_prediction_margin=s2_margin,
            final_label=final_label,
            true_label=true_label,
        ))
    return pd.DataFrame(rows)


def build_predictions_flat_regroup(flat_df, subtype_to_class, subtype_dfs=None, class_to_dir=None):
    """Class calls from the class-level atlas with one column per subclass (--flat-regroup; with --hybrid the
    published model).

    flat_df         : rows=raw subtypes (no composite classes), cols=sample_labels
                      — the output of ONE flat NNLS solve against every subtype.
    subtype_to_class: {subtype: class}, e.g. from groupList_sturgeonv2_hd128sf.csv.

    Stage-1 class calls are the flat per-subtype fractions summed by class.
    Stage-2 subtype calls are each winning class's member fractions renormalised
    to sum to 1 (share = subtype_fraction / class_total) — arithmetic on the
    same flat solve, not a second NNLS fit. Singleton classes (only one member)
    have nothing to subclassify, matching how build_predictions() only runs
    Stage-2 for classes with a dedicated subclassifier atlas.

    Hybrid (--hybrid): when subtype_dfs / class_to_dir are given, Stage-2 for a winning class that has a dedicated
    subclassifier deconvolution uses that subclassifier's top non-CONTR subtype instead of the renormalised share;
    classes without a subclassifier fall back to the share.

    Returns a predictions DataFrame with the same schema as build_predictions().
    """
    subtype_dfs = subtype_dfs or {}; class_to_dir = class_to_dir or {}
    rows = []
    for col in flat_df.columns:
        true_label = _extract_true_label(col)
        sample_id  = _extract_sample_id(col)

        series = flat_df[col]
        tumor  = series[~series.index.str.startswith("CONTR")]

        class_sums = {}
        for subtype, frac in tumor.items():
            cls = subtype_to_class.get(subtype)
            if cls is None or pd.isna(frac):
                continue
            class_sums[cls] = class_sums.get(cls, 0.0) + float(frac)
        # methAtlas writes fractions rounded to 3 decimals, so a sum can reach 1.001: round to the same precision, cap at 1
        class_sums = {c: min(round(v, 3), 1.0) for c, v in class_sums.items()}
        ranked = sorted(class_sums.items(), key=lambda kv: -kv[1])
        (t1c, t1f) = ranked[0] if len(ranked) > 0 else (None, 0.0)
        (t2c, t2f) = ranked[1] if len(ranked) > 1 else (None, 0.0)
        (t3c, t3f) = ranked[2] if len(ranked) > 2 else (None, 0.0)
        s1_margin = _prediction_margin(t1f, t2f)

        members = [s for s, c in subtype_to_class.items()
                   if c == t1c and s in tumor.index and pd.notna(tumor[s])]
        s2_dir = st1c = st2c = st3c = None
        st1f = st2f = st3f = s2_margin = None
        _sdir = class_to_dir.get(t1c)
        _sdf = subtype_dfs.get(_sdir) if _sdir else None
        if _sdf is not None and col in _sdf.columns:
            [(st1c, st1f), (st2c, st2f), (st3c, st3f)] = _top_non_contr(_sdf[col], n=3)
            s2_dir = _sdir
            s2_margin = _prediction_margin(st1f, st2f or 0.0)
        elif len(members) > 1 and t1f > 0:
            shares = sorted(((m, tumor[m] / t1f) for m in members), key=lambda kv: -kv[1])
            s2_dir = t1c
            st1c, st1f = shares[0]
            if len(shares) > 1:
                st2c, st2f = shares[1]
            if len(shares) > 2:
                st3c, st3f = shares[2]
            s2_margin = _prediction_margin(st1f, st2f or 0.0)

        # a class with a single subtype has nothing to subclassify: the final label is that subtype
        # (its name can differ from the class name, e.g. class DGNT -> subtype DLGNT)
        _all_members = [s for s, c in subtype_to_class.items() if c == t1c and not str(s).startswith("CONTR")]
        final_label = st1c if st1c else (_all_members[0] if len(_all_members) == 1 else t1c)
        ctrl_frac = float(series[series.index.str.startswith("CONTR")].sum())
        rows.append(dict(
            sample_id=sample_id,
            s1_T1_class=t1c, s1_T1_fraction=t1f,
            s1_T2_class=t2c, s1_T2_fraction=t2f,
            s1_T3_class=t3c, s1_T3_fraction=t3f,
            s1_prediction_margin=s1_margin,
            s2_subclassifier=s2_dir,
            s2_T1_subtype=st1c, s2_T1_fraction=st1f,
            s2_T2_subtype=st2c, s2_T2_fraction=st2f,
            s2_T3_subtype=st3c, s2_T3_fraction=st3f,
            s2_prediction_margin=s2_margin,
            final_label=final_label,
            true_label=true_label,
            # QC flag (does not change the call): summed fraction of the control tissue profiles, and whether it exceeds
            # the best tumor class, i.e. the sample resembles non-neoplastic tissue more than any tumor class
            s1_control_fraction=round(ctrl_frac, 3),
            control_dominant=bool(ctrl_frac > t1f),
        ))
    return pd.DataFrame(rows)


def add_true_macro_class(pred_df, groups_df):
    """Add true_macro_class column using groupList (subtype → class)."""
    if groups_df is None:
        pred_df["true_macro_class"] = None
        return pred_df
    mapping = groups_df.set_index("subtype")["class"].to_dict()
    pred_df["true_macro_class"] = pred_df["true_label"].map(mapping)
    return pred_df


def add_eval_columns(pred_df):
    """Add class_eval, class_eval_rank, subclass_eval columns."""
    def _s1_eval(row):
        tmac = row.get("true_macro_class")
        if pd.isna(tmac) or tmac is None:
            return pd.NA, pd.NA
        for rank, col in enumerate(["s1_T1_class", "s1_T2_class", "s1_T3_class"]):
            if row.get(col) == tmac:
                labels = ["correct", "2nd correct", "3rd correct"]
                return labels[rank], labels[rank]
        return "false", "false"

    def _s2_eval(row):
        if pd.isna(row.get("s2_subclassifier")):
            return pd.NA
        tl = row.get("true_label")
        if pd.isna(tl) or tl is None:
            return pd.NA
        if row.get("s2_T1_subtype") == tl:
            return "correct"
        if row.get("s2_T2_subtype") == tl:
            return "2nd correct"
        if row.get("s2_T3_subtype") == tl:
            return "3rd correct"
        return "false"

    evals = pred_df.apply(_s1_eval, axis=1, result_type="expand")
    pred_df["class_eval"]      = evals[0]
    pred_df["class_eval_rank"] = evals[1]
    pred_df["subclass_eval"]   = pred_df.apply(_s2_eval, axis=1)
    return pred_df


def build_confusion(pred_df, true_col, pred_col):
    sub = pred_df.dropna(subset=[true_col, pred_col]).copy()
    all_classes = sorted(set(sub[true_col]) | set(sub[pred_col]))
    cm = pd.DataFrame(0, index=all_classes, columns=all_classes)
    for _, row in sub.iterrows():
        t, p = row[true_col], row[pred_col]
        if t in cm.index and p in cm.columns:
            cm.loc[t, p] += 1
    cm.index.name = "true \\ predicted"
    return cm


def build_stats(pred_df, true_col, pred_col):
    sub = pred_df.dropna(subset=[true_col, pred_col]).copy()
    all_classes = sorted(set(sub[true_col]) | set(sub[pred_col]))
    rows = []
    for cls in all_classes:
        n_true = int((sub[true_col] == cls).sum())
        tp = int(((sub[true_col] == cls) & (sub[pred_col] == cls)).sum())
        fp = int(((sub[true_col] != cls) & (sub[pred_col] == cls)).sum())
        fn = int(((sub[true_col] == cls) & (sub[pred_col] != cls)).sum())
        prec  = tp / (tp + fp) if (tp + fp) > 0 else None
        rec   = tp / (tp + fn) if (tp + fn) > 0 else None
        f1    = (2 * prec * rec / (prec + rec)
                 if (prec is not None and rec is not None and (prec + rec) > 0)
                 else None)
        rows.append({"class": cls, "n_true": n_true,
                     "precision": round(prec, 4) if prec is not None else "",
                     "recall":    round(rec,  4) if rec  is not None else "",
                     "f1":        round(f1,   4) if f1   is not None else ""})
    df = pd.DataFrame(rows)
    n = len(sub)
    acc   = round((sub[true_col] == sub[pred_col]).mean(), 4) if n else ""
    f1s   = pd.to_numeric(df["f1"], errors="coerce").dropna()
    mf1   = round(f1s.mean(), 4) if len(f1s) else ""
    n_cls = pd.to_numeric(df["n_true"], errors="coerce")
    wf1   = round((n_cls * pd.to_numeric(df["f1"], errors="coerce")).sum() / n_cls.sum(), 4) \
            if n_cls.sum() > 0 else ""
    df = pd.concat([df, pd.DataFrame([
        {"class": "___accuracy___",   "n_true": n, "precision": "", "recall": "", "f1": acc},
        {"class": "___macro_f1___",   "n_true": n, "precision": "", "recall": "", "f1": mf1},
        {"class": "___weighted_f1___","n_true": n, "precision": "", "recall": "", "f1": wf1},
    ])], ignore_index=True)
    return df


def macro_top3_pred_col(pred_df):
    """For confusion/stats: use true class as predicted when it appears in top 3."""
    def _best(row):
        tmac = row.get("true_macro_class")
        if pd.isna(tmac) or tmac is None:
            return row.get("s1_T1_class")
        for col in ["s1_T1_class", "s1_T2_class", "s1_T3_class"]:
            if row.get(col) == tmac:
                return tmac
        return row.get("s1_T1_class")
    return pred_df.apply(_best, axis=1)


def build_fractions_tsv(group_df):
    """Transpose group deconv output to sample × tissue, prefix columns with 'global_'."""
    t = group_df.T.copy()
    t.index = [_extract_sample_id(c) for c in t.index]
    t.columns = ["global_" + c.replace(" ", "_").replace(",", "") for c in t.columns]
    t.index.name = "sample_id"
    return t


# ─── plot functions ───────────────────────────────────────────────────────────
def _scatter_by_rank(ax, df, x_col, y_col, rank_col, jitter=False):
    has_eval = rank_col in df.columns and df[rank_col].notna().any()
    if has_eval:
        for ev in reversed(EVAL_ORDER):
            sub = df[df[rank_col] == ev]
            if sub.empty:
                continue
            x = sub[x_col].copy()
            if jitter:
                x = x + np.random.uniform(-0.25, 0.25, len(sub))
            ax.scatter(x, sub[y_col] * 100,
                       c=EVAL_COLORS[ev], s=25, alpha=0.7, label=ev, zorder=3)
    else:
        x = df[x_col].copy()
        if jitter:
            x = x + np.random.uniform(-0.25, 0.25, len(df))
        ax.scatter(x, df[y_col] * 100, c="steelblue", s=25, alpha=0.7)
    return has_eval


def auto_quadrant_thresholds(df, step=0.05,
                             eval_col="class_eval", margin_col="s1_prediction_margin",
                             t1_col="s1_T1_fraction"):
    """Margin and T1 thresholds that best separate rank-1-correct calls from all
    others (2nd correct / 3rd correct / false): per axis, the cutoff on a grid of
    `step` (0.05 margin, 5% T1) maximising Youden's J = sensitivity + specificity - 1,
    so both groups are weighed and the low quadrant is where errors concentrate.
    Pass eval_col/margin_col/t1_col to use S2 columns for the subclass scatter."""
    _eval = "class_eval_rank" if eval_col == "class_eval" and "class_eval_rank" in df.columns \
            else eval_col
    d = df[df[_eval].notna()]
    ok = (d[_eval] == "correct").values
    if ok.all() or not ok.any():
        return 0.50, 0.30
    grid = np.round(np.arange(0, 1 + 1e-9, step), 4)

    def _youden(col):
        x = pd.to_numeric(d[col], errors="coerce").values
        j = [np.mean(x[ok] >= t) - np.mean(x[~ok] >= t) for t in grid]
        return float(grid[int(np.nanargmax(j))])
    return _youden(margin_col), _youden(t1_col)


def scatter_true_vs_T1(df, out_path, dpi):
    label_order = sorted(df["true_label"].dropna().unique())
    x_pos = {l: i for i, l in enumerate(label_order)}
    plot_df = df.copy()
    plot_df["_x"] = plot_df["true_label"].map(x_pos)
    fig, ax = plt.subplots(figsize=(max(10, len(label_order) * 0.35), 6))
    has_eval = _scatter_by_rank(ax, plot_df, "_x", "s1_T1_fraction",
                                "class_eval_rank", jitter=True)
    ax.set_xticks(range(len(label_order)))
    ax.set_xticklabels(label_order, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("True diagnosis")
    ax.set_ylabel("S1 T1 fraction (%)")
    ax.set_ylim(0, 105)
    if has_eval:
        ax.legend(title="S1 evaluation", loc="upper right", fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"  -> {out_path}")


def scatter_margin_vs_T1(df, out_path, dpi, margin_thr, t1_thr):
    fig, ax = plt.subplots(figsize=(8, 6))
    has_eval = _scatter_by_rank(ax, df, "s1_prediction_margin", "s1_T1_fraction",
                                "class_eval_rank")
    ax.axvline(margin_thr, color="grey", linestyle="--", linewidth=1)
    ax.text(margin_thr + 0.01, 102, f"{margin_thr:.2f}", color="grey", fontsize=8, va="top")
    ax.axhline(t1_thr * 100, color="grey", linestyle="--", linewidth=1)
    ax.text(0.01, t1_thr * 100 + 1, f"{t1_thr*100:.0f}%", color="grey", fontsize=8)
    ax.set_xlabel("S1 prediction margin (T1 − T2)")
    ax.set_ylabel("S1 T1 fraction (%)")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0, 108)
    if has_eval:
        ax.legend(title="S1 evaluation", loc="upper left", fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"  -> {out_path}")


def scatter_subclass_true_vs_T1(df, out_path, dpi):
    sub = df.dropna(subset=["s2_subclassifier", "s2_T1_fraction"]).copy()
    if sub.empty:
        print("  [skip] scatter_subclass_true_vs_T1: no subclassified samples")
        return
    label_order = sorted(sub["true_label"].dropna().unique())
    x_pos = {l: i for i, l in enumerate(label_order)}
    sub["_x"] = sub["true_label"].map(x_pos)
    fig, ax = plt.subplots(figsize=(max(10, len(label_order) * 0.4), 6))
    _scatter_by_rank(ax, sub, "_x", "s2_T1_fraction", "subclass_eval", jitter=True)
    ax.set_xticks(range(len(label_order)))
    ax.set_xticklabels(label_order, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("True diagnosis (subtype)")
    ax.set_ylabel("S2 T1 fraction (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Subclassification: true subtype vs S2 T1 fraction")
    ax.legend(title="S2 evaluation", loc="upper right", fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"  -> {out_path}")


def scatter_subclass_margin_vs_T1(df, out_path, dpi, margin_thr, t1_thr):
    sub = df.dropna(subset=["s2_subclassifier", "s2_T1_fraction", "s2_prediction_margin"])
    if sub.empty:
        print("  [skip] scatter_subclass_margin_vs_T1: no subclassified samples")
        return
    fig, ax = plt.subplots(figsize=(8, 6))
    _scatter_by_rank(ax, sub, "s2_prediction_margin", "s2_T1_fraction", "subclass_eval")
    ax.axvline(margin_thr, color="grey", linestyle="--", linewidth=1)
    ax.text(margin_thr + 0.01, 102, f"{margin_thr:.2f}", color="grey", fontsize=8, va="top")
    ax.axhline(t1_thr * 100, color="grey", linestyle="--", linewidth=1)
    ax.text(0.01, t1_thr * 100 + 1, f"{t1_thr*100:.0f}%", color="grey", fontsize=8)
    ax.set_xlabel("S2 prediction margin (T1 − T2)")
    ax.set_ylabel("S2 T1 fraction (%)")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0, 108)
    ax.set_title("Subclassification: prediction margin vs S2 T1 fraction")
    ax.legend(title="S2 evaluation", loc="upper left", fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"  -> {out_path}")


def roc_curve_plot(df, out_path, dpi):
    sub = df.dropna(subset=["class_eval_rank"])
    sub = sub[sub["class_eval_rank"].isin(EVAL_ORDER)].copy()
    sub["_roc_score"] = sub["s1_prediction_margin"]
    sub = sub.dropna(subset=["_roc_score"])
    if len(sub) < 5:
        print("  [skip] roc: too few matched samples")
        return
    y_true  = (sub["class_eval_rank"] == "correct").astype(int).values
    y_score = sub["_roc_score"].astype(float).values
    thrs = np.sort(np.unique(y_score))[::-1]
    n_pos, n_neg = y_true.sum(), len(y_true) - y_true.sum()
    tprs, fprs = [], []
    for thr in thrs:
        pred = (y_score >= thr).astype(int)
        tprs.append(((pred == 1) & (y_true == 1)).sum() / n_pos if n_pos else 0)
        fprs.append(((pred == 1) & (y_true == 0)).sum() / n_neg if n_neg else 0)
    tprs = np.array([0.0] + tprs + [1.0])
    fprs = np.array([0.0] + fprs + [1.0])
    auc  = float(np.trapz(tprs, fprs))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fprs, tprs, color="steelblue", lw=2,
            label=f"S1 prediction margin T1−T2 (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC: S1 prediction margin T1−T2 (correct vs rest)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"  -> {out_path}")


def misclassification_plot(df, out_path, dpi, margin_thr=None, t1_thr=None):
    MC = {"correct": "#2ca02c", "2nd correct": "#f7d118",
          "3rd correct": "#ff7f0e", "false": "#d62728"}
    sub = df.dropna(subset=["s1_T1_fraction", "s1_prediction_margin", "class_eval"]).copy()
    sub["s1_T1_fraction"]      = pd.to_numeric(sub["s1_T1_fraction"], errors="coerce")
    sub["s1_prediction_margin"] = pd.to_numeric(sub["s1_prediction_margin"], errors="coerce")
    sub = sub.dropna(subset=["s1_T1_fraction", "s1_prediction_margin"])
    sub = sub[sub["class_eval"].isin(EVAL_ORDER)]
    fig, ax = plt.subplots(figsize=(8, 6))
    for cat in EVAL_ORDER:
        s = sub[sub["class_eval"] == cat]
        if s.empty:
            continue
        ax.scatter(s["s1_T1_fraction"], s["s1_prediction_margin"],
                   s=40, alpha=0.85, color=MC[cat], edgecolors="none",
                   zorder=3 + EVAL_ORDER.index(cat), label=cat)
    false = sub[sub["class_eval"] == "false"]
    if "true_macro_class" in false.columns and "s1_T1_class" in false.columns:
        for _, row in false.iterrows():
            ax.annotate(f"{row.get('true_macro_class','?')}→{row.get('s1_T1_class','?')}",
                        xy=(row["s1_T1_fraction"], row["s1_prediction_margin"]),
                        xytext=(4, 4), textcoords="offset points",
                        fontsize=6, color="#d62728", alpha=0.8)
    ax.axvline(t1_thr,     color="grey", linestyle="--", lw=0.8, alpha=0.6)
    ax.axhline(margin_thr, color="grey", linestyle="--", lw=0.8, alpha=0.6)
    ax.set_xlabel("S1 T1 fraction (classifier confidence)", fontsize=10)
    ax.set_ylabel("S1 prediction margin (T1 − T2)", fontsize=10)
    ax.set_title("Low confidence is the main driver of misclassification", fontsize=11, pad=10)
    handles = [mpatches.Patch(color=MC[c], label=c) for c in EVAL_ORDER
               if c in sub["class_eval"].values]
    ax.legend(handles=handles, title="Evaluation", fontsize=8, title_fontsize=8,
              loc="upper left", frameon=True, framealpha=0.85, edgecolor="lightgrey")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out_path}")


def confusion_heatmap(cm_df, out_path, dpi, groups=None, composite=None):
    """groups: optional {label: class}. When given, the label order is kept (callers sort by class),
    each class is boxed on the diagonal, classes are separated by lines, and class names are drawn
    on the right. Without groups, absent classes (n_true=0) are moved to the bottom."""
    if groups is None:
        _rs = cm_df.values.astype(float).sum(axis=1)
        _present = [l for l, s in zip(cm_df.index, _rs) if s > 0]
        _absent  = [l for l, s in zip(cm_df.index, _rs) if s == 0]
        cm_df = cm_df.loc[_present + _absent, _present + _absent]

    labels = list(cm_df.index)
    n = len(labels)
    fig_size = max(8, n * 0.35)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.9))
    data = cm_df.values.astype(float)
    row_sums = data.sum(axis=1)
    zero_rows = row_sums == 0          # classes absent from validation set
    with np.errstate(invalid="ignore"):
        data_norm = np.where(row_sums[:, None] > 0, data / row_sums[:, None], 0)

    # Build RGBA manually so zero-true rows can be greyed out
    cmap = plt.cm.Blues
    norm_obj = plt.Normalize(vmin=0, vmax=1)
    rgba = cmap(norm_obj(data_norm))   # (n, n, 4)
    _GREY = np.array([0.82, 0.82, 0.82, 1.0])
    for i, is_zero in enumerate(zero_rows):
        if is_zero:
            rgba[i, :] = _GREY

    ax.imshow(rgba, aspect="auto")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm_obj)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, fraction=0.03, label="Recall (row-normalised)")

    for i in range(n):
        for j in range(n):
            v = int(cm_df.values[i, j])
            if v > 0:
                color = "white" if data_norm[i, j] > 0.6 else "black"
                ax.text(j, i, str(v), ha="center", va="center",
                        fontsize=max(4, 8 - n // 10), color=color)
    fs = max(4, 8 - n // 12)
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=90, fontsize=fs)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=fs)
    # Grey out tick labels for absent classes
    for tick, is_zero in zip(ax.get_yticklabels(), zero_rows):
        if is_zero:
            tick.set_color("#999999")
    if composite:   # classes resolved further by a subclassifier: bold orange tick labels on both axes
        for tl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            if tl.get_text() in composite:
                tl.set_fontweight("bold")
                if tl.get_color() != "#999999":
                    tl.set_color("#d35400")
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    if groups is not None:
        # contiguous runs of the same class along the (shared) axis order
        runs, start = [], 0
        for i in range(1, n + 1):
            if i == n or groups.get(labels[i], labels[i]) != groups.get(labels[start], labels[start]):
                runs.append((start, i - 1, groups.get(labels[start], labels[start]))); start = i
        from matplotlib.patches import Rectangle
        # composite = class with >1 subclass in the full group list (has a subclassifier), even if
        # only one of its subclasses occurs in this cohort
        _cls_size = pd.Series([c for s, c in groups.items() if not str(s).startswith("CONTR")]).value_counts()
        composite = set(_cls_size[_cls_size > 1].index)
        for a, b, g in runs:
            col = "#d35400" if g in composite else "#555555"
            if g in composite:  # box the diagonal block
                ax.add_patch(Rectangle((a - 0.5, a - 0.5), b - a + 1, b - a + 1, fill=False,
                                       edgecolor=col, linewidth=1.8, zorder=5))
            ax.plot([n - 0.3, n - 0.3], [a - 0.4, b + 0.4], color=col, lw=2.2,
                    clip_on=False, solid_capstyle="butt")
            ax.text(n - 0.1, (a + b) / 2, g, va="center", ha="left", fontsize=max(6, fs + 1),
                    color=col, fontweight="bold" if g in composite else "normal", clip_on=False)
            if b < n - 1:  # thin separator between consecutive classes
                ax.axhline(b + 0.5, color="#9aa3b8", lw=0.5, zorder=4)
                ax.axvline(b + 0.5, color="#9aa3b8", lw=0.5, zorder=4)
        ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5)
    _h = []
    if composite:
        _h.append(mpatches.Patch(facecolor="#d35400" if groups is None else "white", edgecolor="#d35400", linewidth=1.8,
                                 label="Has subclassifier"))
    if groups is not None and any(g not in composite for _, _, g in runs):
        _h.append(mpatches.Patch(facecolor="#555555", label="Single subclass"))
    if zero_rows.any():
        _h.append(mpatches.Patch(facecolor=_GREY, label="Not in cohort"))
    if _h:
        ax.legend(handles=_h, loc="upper left", bbox_to_anchor=(0, -0.16 if groups is None else -0.085),
                  ncol=len(_h), frameon=False, fontsize=8, handlelength=1.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out_path}")


def f1_barplot(stats_df, out_path, dpi):
    df = stats_df[~stats_df["class"].str.startswith("___")].copy()
    df["f1"] = pd.to_numeric(df["f1"], errors="coerce")
    df = df.dropna(subset=["f1"]).sort_values("f1", ascending=True)
    colors = ["#2ca02c" if f >= 0.8 else "#ff7f0e" if f >= 0.5 else "#d62728"
              for f in df["f1"]]
    fig, ax = plt.subplots(figsize=(7, max(5, len(df) * 0.28)))
    ax.barh(range(len(df)), df["f1"], color=colors, edgecolor="none")
    ax.set_yticks(range(len(df))); ax.set_yticklabels(df["class"], fontsize=7)
    ax.set_xlabel("F1 score"); ax.set_xlim(0, 1.05)
    ax.axvline(0.8, color="grey", linestyle="--", lw=1)
    ax.legend(handles=[
        mpatches.Patch(color="#2ca02c", label="F1 ≥ 0.80"),
        mpatches.Patch(color="#ff7f0e", label="0.50 ≤ F1 < 0.80"),
        mpatches.Patch(color="#d62728", label="F1 < 0.50"),
    ], loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"  -> {out_path}")


# ─── paper figures ───────────────────────────────────────────────────────────
HEIDELBERG_SCORE_COLS = [
    "heidelberg_superfamily_score", "heidelberg_family_score",
    "heidelberg_class_score", "heidelberg_subclass_score",
]


def _load_heidelberg_meta(meta_path):
    """Load sheet_2-format metadata TSV and return a DataFrame keyed by dna_key
    with columns: dx, heidelberg_class, and all four calibration score tiers
    (superfamily/family/class/subclass)."""
    meta_cols = [
        "herkomst","studienummer","nummer","RRBS_data","array_data","array","nvq",
        "heidelberg_version","heidelberg_superfamily","heidelberg_superfamily_score",
        "heidelberg_family","heidelberg_family_score","heidelberg_class",
        "heidelberg_class_score","heidelberg_subclass","heidelberg_subclass_score",
        "dx","klasse","subklasse","mgmt","cnv","cnv_ok","notes","TC_pct",
    ]
    meta = pd.read_csv(meta_path, sep="\t", header=None, names=meta_cols,
                       na_values=[""], low_memory=False)
    meta = meta[meta["herkomst"] != "herkomst"].copy()
    meta = meta[meta["RRBS_data"].notna() & (meta["RRBS_data"].str.len() > 0)].copy()
    meta["dna_key"] = (meta["RRBS_data"]
                       .str.replace(r"\.cov\.gz$", "", regex=True)
                       .str.split(r"[_.]").str[0])
    for col in HEIDELBERG_SCORE_COLS:
        meta[col] = pd.to_numeric(meta[col], errors="coerce")
    keep = ["dna_key", "dx", "heidelberg_class"] + HEIDELBERG_SCORE_COLS
    return meta[keep].drop_duplicates("dna_key")


def load_calibration_tier_map(path):
    """Load the sturgeon_subtype -> Heidelberg score-tier lookup CSV.

    Returns {sturgeon_subtype: score_column_name}. Subtypes absent from the
    map (or from the file entirely) should fall back to heidelberg_class_score.
    """
    df = pd.read_csv(path)
    valid = set(HEIDELBERG_SCORE_COLS)
    bad = set(df["score_column"]) - valid
    if bad:
        print(f"  [warn] calibration-tier-map: ignoring unknown score columns {bad}")
        df = df[df["score_column"].isin(valid)]
    return dict(zip(df["sturgeon_subtype"], df["score_column"]))


def matched_calibration_score(df, label_col, tier_map):
    """Per-row Heidelberg score at the tier matching each row's sturgeon subtype
    (via label_col), falling back to heidelberg_class_score when the subtype
    is not in tier_map or the matched-tier score is missing for that row."""
    score_col = df[label_col].map(tier_map).fillna("heidelberg_class_score")
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for col in HEIDELBERG_SCORE_COLS:
        mask = (score_col == col) & df[col].notna()
        out[mask] = df.loc[mask, col]
    missing = out.isna() & df["heidelberg_class_score"].notna()
    out[missing] = df.loc[missing, "heidelberg_class_score"]
    return out


def derive_class_tier_map(groups_df, tier_map):
    """Heidelberg score tier matching each CLASS of the groupList, derived from the subtype tier map.

    A class with a single subtype sits at that subtype's tier. A composite class is one level coarser than
    the coarsest tier among its member subtypes (e.g. subtypes at class tier -> family score; a class mixing
    family- and class-tier subtypes -> superfamily score). Subtypes absent from tier_map count as class tier.
    Returns {class: score_column}."""
    order = ["heidelberg_subclass_score", "heidelberg_class_score", "heidelberg_family_score", "heidelberg_superfamily_score"]
    out = {}
    for cls, members in groups_df.groupby("class")["subtype"]:
        tum = [m for m in members if not str(m).startswith("CONTR")]
        if not tum:
            continue
        lvl = max(order.index(tier_map.get(m, "heidelberg_class_score")) for m in tum)
        out[cls] = order[min(lvl + 1, len(order) - 1)] if len(tum) > 1 else order[lvl]
    return out


def supfig3_subclass_scatter(pred_df, out_path, dpi, meta_df=None):
    """SupFig 3: S2 predicted tumour fraction vs Heidelberg subclassification.

    X = Heidelberg subclass (from metadata dx column if provided, else true_label
        formatted with _fmt_label).  Y = s2_T1_fraction.
    Colour = subclass_eval (correct / 2nd correct / 3rd correct / false).
    """
    sub_eval_col = "subclass_eval" if "subclass_eval" in pred_df.columns else "subclass_eval_rank"
    s2 = pred_df[
        pred_df["s2_subclassifier"].notna() &
        pred_df[sub_eval_col].notna() &
        pred_df["s2_T1_fraction"].notna()
    ].copy()
    # Keep only samples whose true macro class matches the subclassifier that ran
    if "true_macro_class" in s2.columns:
        s2 = s2[s2["true_macro_class"] == s2["s2_subclassifier"]].copy()
    if s2.empty:
        print("  [skip] supfig3: no subclassified samples with true labels")
        return

    # X labels: the truth label formatted like the other paper figures (supfig6); meta_df is no longer used here
    # (its free-text dx column mixed Heidelberg versions, e.g. "GBM, MYCN" next to "pHGG")
    lbl_src = "true_label" if "true_label" in s2.columns else "s2_T1_subtype"
    s2["_xlabel"] = s2[lbl_src].apply(
        lambda x: _fmt_label(x) if pd.notna(x) else x)
    # Normalise MNG INT variants
    s2["_xlabel"] = s2["_xlabel"].str.replace(
        r"MNG[, ]+INT\s+[AB]$", "MNG, INT", regex=True)

    # order by group (the class whose subclassifier ran), alphabetically within the group
    _gcol = "true_macro_class" if "true_macro_class" in s2.columns else "s2_subclassifier"
    _grp = s2.groupby("_xlabel")[_gcol].agg(lambda v: v.mode().iloc[0] if len(v.mode()) else "")
    x_order = sorted(s2["_xlabel"].dropna().unique(), key=lambda l: (str(_grp.get(l, "")), l))
    x_pos   = {l: i for i, l in enumerate(x_order)}

    with plt.rc_context(_PAPER_RC):
        fig, ax = plt.subplots(figsize=(max(7, len(x_order) * 0.58), 4.8), dpi=dpi)
        for cat in PAPER_ORDER4:
            sub = s2[s2[sub_eval_col] == cat]
            if sub.empty:
                continue
            ax.scatter(
                sub["_xlabel"].map(x_pos),
                sub["s2_T1_fraction"] * 100,
                color=PAPER_COLORS[cat], s=38, alpha=0.85, zorder=3,
                label=f"{cat.capitalize()} (n = {len(sub)})")
        ax.set_xticks(range(len(x_order)))
        ax.set_xticklabels(x_order, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(0, 105)
        ax.set_xlim(-0.6, len(x_order) - 0.4)
        ax.set_xlabel("Heidelberg subclassification (EPIC)",
                      fontsize=10, fontweight="bold", labelpad=6)
        ax.set_ylabel("Predicted tumor fraction (%)",
                      fontsize=10, fontweight="bold", labelpad=6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    print(f"  -> {out_path}")


def supfig4_roc(pred_df, out_path, dpi, margin_thr, level="class"):
    """SupFig 4 (level="class") / SupFig 4 subclass version (level="subclass"): ROC curve — T1−T2 margin discriminating correct vs rest.
    AUC is the chance that a randomly chosen correct call has a higher margin than a
    randomly chosen incorrect one.
    level="class"   : class-level margin, all samples, correct = class ranked first.
    level="subclass": subclassifier margin, samples of composite classes with a correct class call (as in SupFig 5b),
                      correct = subclass ranked first by the subclassifier.
    Dark-teal styling with filled area, operating-point dot, and bold AUC text.
    """
    if level == "subclass":
        sub = pred_df[pred_df["subclass_eval"].notna() & (pred_df["true_macro_class"] == pred_df["s2_subclassifier"])].copy()
        sub["s2_prediction_margin"] = pd.to_numeric(sub["s2_prediction_margin"], errors="coerce")
        sub = sub.dropna(subset=["s2_prediction_margin"])
        sub["_correct"] = (sub["subclass_eval"] == "correct").astype(int)
        scores = sub["s2_prediction_margin"].values
    else:
        sub = pred_df.dropna(subset=["class_eval_rank", "s1_prediction_margin"]).copy()
        sub["_correct"] = (sub["class_eval_rank"] == "correct").astype(int)
        scores = sub["s1_prediction_margin"].values
    labels = sub["_correct"].values
    order  = np.argsort(scores)[::-1]
    scores, labels = scores[order], labels[order]
    n_pos, n_neg = labels.sum(), len(labels) - labels.sum()
    if n_pos == 0 or n_neg == 0:
        print("  [skip] supfig4: not enough classes for ROC")
        return
    tp  = np.cumsum(labels)
    fp  = np.cumsum(1 - labels)
    tpr = np.concatenate([[0], tp / n_pos])
    fpr = np.concatenate([[0], fp / n_neg])
    auc = float(np.trapz(tpr, fpr))
    print(f"  ROC ({level}): n = {len(labels)}, correct = {int(n_pos)}, not correct = {int(n_neg)}, AUC = {auc:.3f}")

    # Operating point at the margin threshold (same as supfig5 dashed line)
    t_idx    = min(np.searchsorted(-scores, -margin_thr), len(fpr) - 1)
    op_fpr   = fpr[t_idx]
    op_tpr   = tpr[t_idx]

    TEAL       = "#1a5276"
    TEAL_LIGHT = "#d6eaf8"

    with plt.rc_context({**_PAPER_RC,
                         "axes.linewidth": 1.2,
                         "xtick.major.width": 1.2,
                         "ytick.major.width": 1.2}):
        fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=dpi)
        ax.plot([0, 1], [0, 1], color="#cccccc", linewidth=1.0, zorder=1)
        ax.fill_between(fpr, tpr, alpha=0.25, color=TEAL_LIGHT, zorder=2)
        ax.plot(fpr, tpr, color=TEAL, linewidth=2.2, zorder=3)
        ax.scatter([op_fpr], [op_tpr], color=TEAL, s=50, zorder=5)
        ax.annotate(f"margin = {margin_thr:.2f}",
                    xy=(op_fpr, op_tpr),
                    xytext=(op_fpr + 0.08, op_tpr - 0.10),
                    fontsize=8, color=TEAL,
                    arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8))
        ax.text(0.57, 0.30, f"AUC = {auc:.3f}",
                fontsize=13, fontweight="bold", color=TEAL,
                ha="center", va="center", transform=ax.transData)
        ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01)
        ax.set_xticks([0, 0.25, 0.50, 0.75, 1.00])
        ax.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00])
        ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
        ax.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
        ax.set_xlabel("1 - Specificity", fontsize=11, fontweight="bold", labelpad=6)
        ax.set_ylabel("Sensitivity",     fontsize=11, fontweight="bold", labelpad=6)
        ax.tick_params(axis="both", labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    print(f"  -> {out_path}")


def supfigZ_coverage(pred_df, groups_df, atlas_subtypes, out_path, dpi, ref_counts=None):
    """SupFig Z: label coverage of the validation cohort, as a sunburst of the classifier's hierarchy.
    Inner ring: the classes (blue: represented in the cohort). Then, per subclass in an atlas (equal segments):
      reference ring  grey bars, reference samples per subclass on a log scale (dashed rings at 10 and 100), when
                      ref_counts (TSV subclass, n_reference) is given;
      cohort ring     blue bars, cohort samples per subclass on a linear scale (dashed rings at 5, 10, 20); nothing for
                      subclasses without cohort samples.
    Labels, outward from the wheel: validation n (blue, bold), reference n (grey), subclass name.
    Classes represented in the cohort come first (clockwise from the top), ordered by number of samples.
    Explanations belong in the caption. Also writes coverage.tsv (with n_reference when available) next to the eval tables."""
    BLUE, BLUE_L, REFC, STUB, CLS_OFF, GRID, INK, MUTE = (PAPER_COLORS["correct"], "#a9c3e3", "#b4bdc9", "#d5dbe3", "#d6dce3",
                                                          "#c2c2c2", "#1a1a1a", "#6e6e6e")
    g = groups_df[~groups_df["subtype"].astype(str).str.startswith("CONTR")].rename(columns={"subtype": "subclass"})
    S = g[g.subclass.isin(atlas_subtypes)].copy()
    n_cf = pred_df.loc[pred_df["true_label"].notna(), "true_label"].value_counts()
    S["n_samples"] = S.subclass.map(n_cf).fillna(0).astype(int); S["tested"] = S.n_samples > 0
    if ref_counts is not None and Path(ref_counts).exists():
        rc = pd.read_csv(ref_counts, sep="\t").set_index("subclass")["n_reference"]; S["n_reference"] = S.subclass.map(rc).fillna(0).astype(int)
    S.sort_values(["class", "subclass"]).to_csv(Path(out_path).parents[2] / "coverage.tsv", sep="\t", index=False)
    has_ref = "n_reference" in S.columns
    C = S.groupby("class").agg(k=("subclass", "size"), t=("tested", "sum"), n=("n_samples", "sum")).reset_index()
    C = C.sort_values(["n", "k", "class"], ascending=[False, False, True]).reset_index(drop=True)
    N = len(S); GAPSEG = 3.0; step = 2 * np.pi / (N + GAPSEG); nmax = max(int(S.n_samples.max()), 1)   # gap at the top for the scales
    FIG, YL = 8.2, 1.52; UNIT = FIG / 2 / YL; FS_OUT, FS_IN = 5.8, 5.6
    _tf = plt.figure(); _rd = _tf.canvas.get_renderer()
    def _w(t, fs, bold):   # text width in inches
        tx = _tf.text(0, 0, t, fontsize=fs, fontweight="bold" if bold else "normal", family="DejaVu Sans"); return tx.get_window_extent(renderer=_rd).width / _tf.dpi
    w_v = _w(str(nmax), FS_OUT, True); w_r = _w(str(int(S.n_reference.max())), FS_OUT, False) if has_ref else 0.0; plt.close(_tf)
    if has_ref:   # class ring | reference bars | reference n | validation bars | validation n | subclass name
        R0, R1 = 0.20, 0.45; RB0, RB1 = 0.48, 0.67
        R_STOP0 = RB1 + 0.012; CB0 = R_STOP0 + w_r / UNIT + 0.07; CB1 = CB0 + 0.27; r_r = (R_STOP0 + CB0) / 2   # ref n centred in its band
        rmax = np.log10(max(int(S.n_reference.max()), 10))
        rref = lambda v: RB0 + (RB1 - RB0) * np.log10(max(v, 1)) / rmax
    else:
        R0, R1 = 0.24, 0.58; CB0, CB1 = 0.605, 1.0
    R2 = CB1; r_v = CB1 + 0.02; r_n = r_v + (w_v + 0.06) / UNIT
    rcoh = lambda v: CB0 + (CB1 - CB0) * v / nmax
    th = lambda i: np.pi / 2 - (GAPSEG / 2 + i + 0.5) * step   # clockwise, starting after the gap at the top
    with plt.rc_context({"font.family": "DejaVu Sans"}):
        fig = plt.figure(figsize=(FIG, FIG)); ax = fig.add_axes([0, 0, 1, 1], projection="polar")
        ax.set_axis_off(); ax.set_ylim(0, YL)
        rend = fig.canvas.get_renderer()
        def text_in(t, fs, bold):   # text width in inches
            tx = fig.text(0, 0, t, fontsize=fs, fontweight="bold" if bold else "normal"); w = tx.get_window_extent(renderer=rend).width / fig.dpi; tx.remove()
            return w
        # dashed scale rings (not through the gap), labelled in the gap at the top
        tick_a = np.pi / 2; tt = np.linspace(np.pi / 2 - GAPSEG / 2 * step, np.pi / 2 - (GAPSEG / 2 + N) * step, 400)
        rings = [(rcoh(v), f"{v}") for v in (5, 10, 20) if v <= nmax]
        if has_ref: rings += [(rref(v), f"{v}") for v in (10, 100) if np.log10(v) <= rmax]
        for rr, lab_ in rings:
            ax.plot(tt, np.full_like(tt, rr), color=GRID, lw=0.6, ls=(0, (2, 2)), zorder=3 if has_ref and rr < CB0 else 0)
            ax.text(tick_a, rr, lab_, fontsize=5.2, color=MUTE, ha="center", va="center", zorder=4)
        # faint radial guides: subclass boundaries in the validation ring, class boundaries through both outer rings
        bnd = lambda j: np.pi / 2 - (GAPSEG / 2 + j) * step
        r_end = min(r_n + (max(text_in(_fmt_label(x), FS_OUT, True) for x in S.subclass) + 0.06) / UNIT, YL - 0.01)
        cls_b = set(np.r_[0, np.cumsum(C.k.values)].tolist())
        R_STOP = (RB1 + 0.012) if has_ref else CB0 - 0.01     # ring just above the reference bars where the guide lines stop
        for j in range(N + 1):   # short inward ticks at the boundaries: grey for classes, lighter for subclasses
            on_cls = j in cls_b
            ax.plot([bnd(j)] * 2, [R_STOP - (0.022 if on_cls else 0.014), R_STOP], color="#9a9a9a" if on_cls else "#c4c4c4",
                    lw=0.6 if on_cls else 0.45, zorder=3)
        for j in range(1, N):     # subclass boundaries within a class: dashed, from the stop ring to past the labels
            if j not in cls_b:
                ax.plot([bnd(j)] * 2, [R_STOP, r_end], color="#b0b0b0", lw=0.5, ls=(0, (3, 3)), zorder=1)
        for j in sorted(cls_b):   # class boundaries: solid, from the stop ring to past the labels
            ax.plot([bnd(j)] * 2, [R_STOP, r_end], color="#9a9a9a", lw=0.6, zorder=1)
        ax.plot(tt, np.full_like(tt, CB0), color="#8c8c8c", lw=0.7, zorder=3)          # zero line of the validation ring
        ax.text(tick_a, CB0, "0", fontsize=5.2, color=MUTE, ha="center", va="center", zorder=4)
        i = 0
        for _, r in C.iterrows():
            sub = S[S["class"] == r["class"]].sort_values(["tested", "n_samples", "subclass"], ascending=[False, False, True])
            i0 = i; on = r.n > 0
            for _, s in sub.iterrows():
                if has_ref:
                    ax.bar(th(i), rref(s.n_reference) - RB0, width=step, bottom=RB0, color=REFC, edgecolor="white", linewidth=0.5, zorder=2)
                if s.tested:
                    ax.bar(th(i), rcoh(s.n_samples) - CB0, width=step, bottom=CB0, color=BLUE, edgecolor="white", linewidth=0.5, zorder=2)
                a_ = th(i); deg = np.degrees(a_) % 360; flip = 90 < deg < 270
                kw = dict(rotation=deg + (180 if flip else 0), rotation_mode="anchor", ha="right" if flip else "left",
                          va="center", fontsize=FS_OUT)
                ax.text(a_, r_v, str(s.n_samples), color=BLUE if s.tested else "#86abd9", fontweight="bold" if s.tested else "normal", **kw)
                if has_ref: ax.text(a_, r_r, str(int(s.n_reference)), color=MUTE, **{**kw, "ha": "center"})
                ax.text(a_, r_n, _fmt_label(s.subclass), color=INK if s.tested else MUTE,
                        fontweight="bold" if s.tested else "normal", **kw)
                i += 1
            mid = np.pi / 2 - (GAPSEG / 2 + (i0 + i) / 2) * step; span = (i - i0) * step
            ax.bar(mid, R1 - R0, width=span, bottom=R0, color=BLUE_L if on else CLS_OFF, edgecolor="white", linewidth=1.6)
            if i - i0 > 1:   # single-subclass classes are named in the outer ring already
                name = r["class"].replace("_", " "); w = text_in(name, FS_IN, on) + 0.08
                rmid = (R0 + R1) / 2; arc = span * rmid * UNIT; dep = (R1 - R0) * UNIT; deg = np.degrees(mid) % 360
                if w <= arc * 0.85:                     # along the ring
                    rot = deg - 90 if 0 <= deg <= 180 else deg + 90
                elif w <= dep * 0.92 and arc >= 0.12:   # across the ring
                    rot = deg + (180 if 90 < deg < 270 else 0)
                else:
                    rot = None
                if rot is not None:
                    ax.text(mid, rmid, name, rotation=rot, rotation_mode="anchor", ha="center", va="center",
                            fontsize=FS_IN, color=INK if on else MUTE, fontweight="bold" if on else "normal")
        fig.savefig(out_path, dpi=max(dpi, 600)); plt.close(fig)
    print(f"  -> {out_path}")


def supfig5_margin_vs_T1(pred_df, out_path, dpi, margin_thr, t1_thr, level="class"):
    """SupFig 5: T1−T2 confidence margin vs predicted T1 fraction (paper style).

    level="class"   : class-level margin and tumor fraction, all samples, coloured by class outcome (rank 1/2/3/false).
    level="subclass": subclassifier margin and top-subclass fraction, samples of composite classes with a correct class
                      call (the subclassifier that ran is the right one), coloured by subclass outcome."""
    if level == "subclass":
        mcol, tcol, ecol, order = "s2_prediction_margin", "s2_T1_fraction", "subclass_eval", PAPER_ORDER4
        df = pred_df[pred_df["subclass_eval"].notna() & (pred_df["true_macro_class"] == pred_df["s2_subclassifier"])].copy()
        xlabel, ylabel = "T1 − T2 subclass margin (subclassifier)", "Predicted fraction of top subclass (%)"
    else:
        mcol, tcol, ecol, order = "s1_prediction_margin", "s1_T1_fraction", "class_eval_rank", PAPER_ORDER4
        df = pred_df[pred_df["class_eval_rank"].notna()].copy()
        xlabel, ylabel = "T1 − T2 confidence margin (cf-RRBS)", "Predicted tumor fraction (%)"
    df[mcol] = pd.to_numeric(df[mcol], errors="coerce")
    df[tcol] = pd.to_numeric(df[tcol], errors="coerce")
    df = df.dropna(subset=[mcol, tcol])
    if df.empty:
        print(f"  [skip] supfig5 ({level}): no samples")
        return

    with plt.rc_context(_PAPER_RC):
        fig, ax = plt.subplots(figsize=(7, 5), dpi=dpi)
        for cat in reversed(order):
            sub = df[df[ecol] == cat]
            if sub.empty:
                continue
            ax.scatter(sub[mcol], sub[tcol] * 100,
                       color=PAPER_COLORS[cat], s=38, alpha=0.85, zorder=3,
                       label=f"{cat.capitalize()} (n = {len(sub)})" if level == "subclass" else cat.capitalize())
        if margin_thr is not None:
            ax.axvline(margin_thr, color="#888888", linestyle="--", linewidth=1.0, zorder=1)
            ax.axhline(t1_thr * 100, color="#888888", linestyle="--", linewidth=1.0, zorder=1)
            ax.text(margin_thr, 106,
                    f"{margin_thr:.2f}", color="#888888", fontsize=8,
                    va="bottom", ha="center", clip_on=False)
            ax.text(1.035, t1_thr * 100,
                    f"{t1_thr * 100:.0f}%", color="#888888", fontsize=8,
                    va="center", ha="left", clip_on=False)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(0, 105)
        ax.set_xlabel(xlabel, fontsize=10, fontweight="bold", labelpad=6)
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold", labelpad=6)
        ax.spines[["top", "right"]].set_visible(False)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    print(f"  -> {out_path}")


def supfig6_heidelberg_score(pred_df, meta_df, out_path, dpi, tier_map=None, label_col="true_label", level="class"):
    """SupFig 6 (level="class") / SupFig 6 subclass version (level="subclass"): Heidelberg calibrated score per sample, grouped by
    cfRRBS class, coloured by the class-level outcome (correct / 2nd / 3rd / false) or, for level="subclass", by the
    subclass outcome (correct subclass / correct subclass ranked 2nd by the subclassifier / false).

    meta_df must have columns: dna_key, heidelberg_class, and the four
    heidelberg_*_score tiers. When tier_map is given, each row uses the score
    from the hierarchy tier matching its true_label's resolution (falling back
    to heidelberg_class_score); otherwise heidelberg_class_score is used for all.
    """
    df = pred_df[pred_df["class_eval_rank"].notna()].copy()
    df["_dna_key"] = df["sample_id"].str.split(r"[_.]").str[0]
    df = df.merge(meta_df[["dna_key", "heidelberg_class"] + HEIDELBERG_SCORE_COLS],
                  left_on="_dna_key", right_on="dna_key", how="left")
    df["_score"] = (matched_calibration_score(df, label_col, tier_map)
                     if tier_map else df["heidelberg_class_score"])
    df = df.dropna(subset=["_score"])
    if df.empty:
        print("  [skip] supfig6: no samples with Heidelberg scores after merge")
        return
    if level == "subclass":
        _cc = df["class_eval_rank"] == "correct"; _se = df.get("subclass_eval")
        df["_outcome"] = np.where(df["final_label"] == df["true_label"], "correct",
                                  np.where(_cc & (_se == "2nd correct"), "2nd correct", np.where(_cc & (_se == "3rd correct"), "3rd correct", "false")))
        ORDER = PAPER_ORDER4
    else:
        df["_outcome"] = df["class_eval_rank"]
        ORDER = PAPER_ORDER4

    if level == "subclass":
        # x axis = true subclass, ordered by class so subclasses of one class sit together
        df["_label"] = df["true_label"].apply(lambda x: _fmt_label(x) if pd.notna(x) else "Unknown")
        _cls = df.groupby("_label")["true_macro_class"].first().fillna("")
        cl_order = sorted(df["_label"].unique(), key=lambda l: (str(_cls.get(l, "")), l))
    else:
        df["_label"] = df["true_macro_class"].apply(
            lambda x: _fmt_label(x) if pd.notna(x) else "Unknown")
        cl_order = sorted(df["_label"].unique())
    cl_pos   = {l: i for i, l in enumerate(cl_order)}
    ylabel = "Heidelberg calibrated score"

    with plt.rc_context(_PAPER_RC):
        fig, ax = plt.subplots(figsize=(max(8, len(cl_order) * 0.42), 4.8), dpi=dpi)
        rng = np.random.default_rng(42)
        for cat in reversed(ORDER):
            sub = df[df["_outcome"] == cat]
            if sub.empty:
                continue
            jit = rng.uniform(-0.25, 0.25, len(sub))
            ax.scatter(
                sub["_label"].map(cl_pos) + jit,
                sub["_score"],
                color=PAPER_COLORS[cat], s=38, alpha=0.85, zorder=3,
                label=cat.capitalize())
        ax.axhline(0.90, color="#666666", linestyle=":", linewidth=1.2, zorder=1)
        ax.text(len(cl_order) - 0.3, 0.90, "0.90",
                color="#666666", fontsize=8, va="center", ha="left", clip_on=False)
        ax.set_xticks(range(len(cl_order)))
        ax.set_xticklabels(cl_order, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_xlim(-0.6, len(cl_order) - 0.4)
        ax.set_xlabel("Heidelberg subclassification (EPIC)" if level == "subclass" else "Heidelberg classification (EPIC)",
                      fontsize=10, fontweight="bold", labelpad=6)
        ax.set_ylabel(ylabel, fontsize=9.5, fontweight="bold", labelpad=6)
        ax.spines[["top", "right"]].set_visible(False)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    print(f"  -> {out_path}")


def _logistic_lr_test(x, y):
    """Logistic regression y ~ x (GLM, binomial); returns (slope, likelihood-ratio p-value vs intercept-only)."""
    from scipy.stats import chi2
    x = np.asarray(x, float); y = np.asarray(y, float)
    X = np.column_stack([np.ones_like(x), x]); beta = np.zeros(2)
    for _ in range(100):  # Newton / IRLS
        mu = 1 / (1 + np.exp(-X @ beta)); W = np.clip(mu * (1 - mu), 1e-9, None)
        step = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (y - mu)); beta += step
        if np.abs(step).max() < 1e-10:
            break
    ll = lambda mu: float(np.sum(y * np.log(np.clip(mu, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - mu, 1e-12, 1))))
    ll1 = ll(1 / (1 + np.exp(-X @ beta))); ll0 = ll(np.full_like(y, y.mean()))
    return float(beta[1]), float(chi2.sf(max(2 * (ll1 - ll0), 0.0), 1))


def supfig_calibration_bracket(pred_df, meta_df, out_path, dpi, tier_map=None, level="class", label_col="true_label", ax=None, panel=None):
    """SupFig: stacked bar of classification outcome (correct / 2nd / 3rd / false)
    stratified by Heidelberg calibration score bracket (>=0.9, 0.5-0.9, <0.5).

    When tier_map is given, each row is bracketed using the score from the
    hierarchy tier matching its true_label's resolution (falling back to
    heidelberg_class_score); otherwise heidelberg_class_score is used for all.

    Ported from plot_supfig_calibration.py's fig_calibration_bar_scatter (panel a).
    """
    CAT_ORDER = ["≥ 0.9", "0.5–0.9", "< 0.5"]

    def _score_cat(s):
        if pd.isna(s):
            return np.nan
        if s >= 0.9:
            return "≥ 0.9"
        elif s >= 0.5:
            return "0.5–0.9"
        else:
            return "< 0.5"

    # level = "class": class-level outcome, score tier matched to the class (label_col = true_macro_class, class tier map)
    # level = "subclass": end-to-end subtype outcome, score tier matched to the subtype (label_col = true_label)
    df = pred_df[pred_df["class_eval_rank"].notna()].copy()
    if level == "subclass":
        _cc = df["class_eval_rank"] == "correct"; _se = df.get("subclass_eval")
        df["_outcome"] = np.where(df["final_label"] == df["true_label"], "correct",
                                  np.where(_cc & (_se == "2nd correct"), "2nd correct", np.where(_cc & (_se == "3rd correct"), "3rd correct", "false")))
        ORDER = PAPER_ORDER4
    else:
        df["_outcome"] = df["class_eval_rank"]
        ORDER = PAPER_ORDER4
    df["_dna_key"] = df["sample_id"].str.split(r"[_.]").str[0]
    df = df.merge(meta_df[["dna_key"] + HEIDELBERG_SCORE_COLS],
                  left_on="_dna_key", right_on="dna_key", how="left")
    df["_score"] = (matched_calibration_score(df, label_col, tier_map)
                     if tier_map else df["heidelberg_class_score"])
    if tier_map:
        _used = df[label_col].map(tier_map).fillna("heidelberg_class_score").value_counts().to_dict()
        print(f"  calibration bracket ({level}): samples per Heidelberg score tier {_used}")
    df = df.dropna(subset=["_score"])
    if df.empty:
        print("  [skip] supfig_calibration_bracket: no samples with Heidelberg scores")
        return

    df["score_cat"] = pd.Categorical(df["_score"].apply(_score_cat),
                                     categories=CAT_ORDER, ordered=True)

    with plt.rc_context(_PAPER_RC):
        own_fig = ax is None          # ax given -> draw one panel of a combined figure, caller saves
        if own_fig:
            fig, ax = plt.subplots(figsize=(6.5, 5), dpi=dpi)

        counts = (df.groupby(["score_cat", "_outcome"], observed=True)
                    .size().unstack(fill_value=0)
                    .reindex(columns=ORDER, fill_value=0))
        cat_totals = counts.sum(axis=1)
        bottoms = np.zeros(len(CAT_ORDER))
        x = np.arange(len(CAT_ORDER))
        MIN_HEIGHT = 6  # minimum segment height (samples) to render label inside bar

        outside = {i: [] for i in range(len(CAT_ORDER))}
        for cat in ORDER:
            vals = [counts.loc[c, cat] if c in counts.index else 0 for c in CAT_ORDER]
            ax.bar(x, vals, bottom=bottoms, color=PAPER_COLORS[cat],
                   label=cat.capitalize(), width=0.6)
            for i, (v, b) in enumerate(zip(vals, bottoms)):
                if v > 0:
                    pct = 100 * v / cat_totals.get(CAT_ORDER[i], 1)
                    label = f"{int(v)} ({pct:.0f}%)"
                    if v >= MIN_HEIGHT:
                        ax.text(x[i], b + v / 2, label, ha="center", va="center",
                                fontsize=7.5, color="white", fontweight="bold", clip_on=False)
                    else:
                        outside[i].append((b + v / 2, label, PAPER_COLORS[cat]))
            bottoms += np.array(vals, dtype=float)

        # Spread small-segment labels outside the bar so they don't overlap
        line_height = max(float(cat_totals.max()) * 0.03, 2.0) if len(cat_totals) else 2.0
        for i, items in outside.items():
            if not items:
                continue
            items.sort(key=lambda t: t[0])
            ys = [items[0][0]]
            for k in range(1, len(items)):
                ys.append(max(items[k][0], ys[-1] + line_height))
            for (_, label, color), y in zip(items, ys):
                ax.text(x[i] + 0.37, y, label, ha="left", va="center",
                        fontsize=7, color=color, fontweight="bold", clip_on=False)

        xlabel = "Heidelberg calibration score"
        ax.set_xticks(x)
        ax.set_xticklabels(CAT_ORDER, fontsize=9)
        ax.set_xlabel(xlabel, fontsize=9.5, fontweight="bold", labelpad=6)
        ax.set_ylabel("Number of samples", fontsize=10, fontweight="bold", labelpad=6)
        ax.set_title(f"cf-RRBS {level} outcome", fontsize=10, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(-0.6, len(CAT_ORDER) - 0.4 + 1.1)
        ax.legend(frameon=False, fontsize=8)
        # association between the calibration score and the classification outcome: Spearman rank correlation
        # (scores are strongly skewed towards 1, so a rank-based test is used) with the outcome ordered
        # false < 3rd correct < 2nd correct < correct
        from scipy.stats import spearmanr
        _rank = df["_outcome"].map({"false": 0, "3rd correct": 1, "2nd correct": 2, "correct": 3})
        _ok = _rank.notna()
        if _ok.sum() > 3 and _rank[_ok].nunique() > 1:
            _rho, _p = spearmanr(df.loc[_ok, "_score"].astype(float), _rank[_ok])
            ax.text(0.99, 0.62, f"Calibration score vs {level} outcome rank\n(Spearman, n = {int(_ok.sum())})\n"
                                f"ρ = {_rho:.2f}, p = {_p:.2g}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#444444")
            _hi = df["_score"] >= 0.9; _c = df["_outcome"] == "correct"
            print(f"  calibration score vs {level} outcome rank: Spearman rho {_rho:.3f}, p = {_p:.3g}; "
                  f"top-1 correct {int((_c & _hi).sum())}/{int(_hi.sum())} at score >= 0.9 vs {int((_c & ~_hi).sum())}/{int((~_hi).sum())} below")
        if panel:
            ax.set_title(f"{panel}   cf-RRBS {level} outcome", fontsize=10, fontweight="bold", loc="left")
        if own_fig:
            fig.tight_layout()
            fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            print(f"  -> {out_path}  ({len(df)} samples)")


def fig3ab(pred_df, out_path, dpi):
    """Paper Fig 3a-b.

    Panel a: jitter scatter of true macro class (x) vs predicted T1 fraction (y),
             coloured by class_eval tier, dashed line at 30%.
    Panel b: stacked bar of class-level and subclass-level evaluation counts.
    """
    EVAL_ORDER_F = ["correct", "2nd correct", "3rd correct", "false"]
    EVAL_PAL_F = PAPER_COLORS

    df = pred_df.copy()
    df["s1_T1_fraction"] = pd.to_numeric(df["s1_T1_fraction"], errors="coerce")

    # Panel a
    a_df   = df.dropna(subset=["true_macro_class", "class_eval", "s1_T1_fraction"]).copy()
    x_cats = sorted(a_df["true_macro_class"].unique()) if not a_df.empty else []
    x_pos  = {c: i for i, c in enumerate(x_cats)}

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(19, 6),
        gridspec_kw={"width_ratios": [2.2, 2.0], "wspace": 0.22})

    rng = np.random.default_rng(42)
    for cat in reversed(EVAL_ORDER_F):
        s = a_df[a_df["class_eval"] == cat]
        if s.empty:
            continue
        xs = (np.array([x_pos[g] for g in s["true_macro_class"]])
              + rng.uniform(-0.28, 0.28, size=len(s)))
        ys = s["s1_T1_fraction"].values * 100
        ax_a.scatter(xs, ys, s=20, alpha=0.85, color=EVAL_PAL_F[cat],
                     edgecolors="none", zorder=3 + EVAL_ORDER_F.index(cat), label=cat)

    ax_a.axhline(30, color="black", linestyle="--", linewidth=0.9)
    if x_cats:
        ax_a.set_xticks(range(len(x_cats)))
        ax_a.set_xticklabels(x_cats, rotation=45, ha="right", fontsize=7)
        ax_a.set_xlim(-0.7, len(x_cats) - 0.3)
    ax_a.set_ylabel("Predicted tumor fraction (%)", fontsize=10, fontweight="bold")
    ax_a.set_xlabel("Diagnosis (macro class)", fontsize=10, fontweight="bold")
    ax_a.set_ylim(0, 110)
    ax_a.spines[["top", "right"]].set_visible(False)
    ax_a.text(-0.04, 1.04, "a", transform=ax_a.transAxes,
              fontsize=13, fontweight="bold", va="top")

    # Panel b: class outcome (all samples) and subclass outcome (composite classes, correct class call),
    # each segment labelled "n (pct%)"; a bracket marks class-level top-3 accuracy
    b_df = df.dropna(subset=["class_eval"]).copy()
    class_counts = {cat: int((b_df["class_eval"] == cat).sum()) for cat in EVAL_ORDER_F}
    n_class = sum(class_counts.values())
    if {"subclass_eval", "s2_subclassifier", "true_macro_class"} <= set(df.columns):
        sub_df_b = df[df["subclass_eval"].notna() & (df["true_macro_class"] == df["s2_subclassifier"])]
    else:
        sub_df_b = pd.DataFrame(columns=["subclass_eval"])
    SUB_ORDER = ["correct", "2nd correct", "3rd correct", "false"]
    sub_counts = {cat: int((sub_df_b["subclass_eval"] == cat).sum()) for cat in SUB_ORDER}
    n_sub = sum(sub_counts.values())
    # overall (end-to-end) subclass accuracy over all samples, not conditional on the class call
    e2e_counts, n_e2e, e2e_top3 = {}, 0, 0
    if {"final_label", "true_label"} <= set(df.columns):
        _all = df[df["true_label"].notna() & df["class_eval"].notna()]
        _ok = _all["final_label"] == _all["true_label"]
        _cc = _all.get("class_eval_rank", _all["class_eval"]) == "correct"
        _se = _all.get("subclass_eval", pd.Series(index=_all.index, dtype=object))
        _sec = (~_ok) & _cc & (_se == "2nd correct"); _thd = (~_ok) & _cc & (_se == "3rd correct")
        # false = wrong class at rank 1, or subclass outside the subclassifier's top 3
        e2e_counts = {"correct": int(_ok.sum()), "2nd correct": int(_sec.sum()), "3rd correct": int(_thd.sum()),
                      "false": int((~_ok & ~_sec & ~_thd).sum())}
        e2e_top3 = int((_ok | _sec | _thd).sum())
        n_e2e = len(_all)

    handles = [mpatches.Patch(color=EVAL_PAL_F[c], label=c)
               for c in EVAL_ORDER_F if class_counts.get(c, 0) > 0]
    bar_w = 0.55
    ymax = max(n_class, n_sub, 1)
    min_inside = 0.09 * ymax             # segments shorter than this get their label outside the bar
    line_h = 0.035 * ymax

    def _stack(x, counts, order, total):
        bot, outside = 0, []
        for cat in order:
            v = counts.get(cat, 0)
            if v <= 0:
                continue
            ax_b.bar(x, v, bottom=bot, color=EVAL_PAL_F[cat], width=bar_w, edgecolor="white", linewidth=0.8)
            lab = f"{v} ({100 * v / total:.0f}%)"
            if v >= min_inside:
                # inside the bar: count on one line, percentage underneath, so the label fits the bar width
                ax_b.text(x, bot + v / 2, f"{v}\n({100 * v / total:.0f}%)", ha="center", va="center", fontsize=8.5,
                          fontweight="bold", linespacing=1.1, color="white" if cat in ("correct", "false") else "#333333")
            else:
                outside.append((bot + v / 2, lab, cat))
            bot += v
        ys = []
        for k, (y, lab, cat) in enumerate(outside):          # spread small-segment labels so they do not overlap
            ys.append(y if not ys else max(y, ys[-1] + line_h))
        for (y0, lab, cat), y in zip(outside, ys):
            col = EVAL_PAL_F[cat] if cat != "3rd correct" else "#c9708a"
            ax_b.text(x + bar_w / 2 + 0.06, y, lab, ha="left", va="center", fontsize=8, fontweight="bold", color=col)
        return bot

    XB = [0.0, 1.45, 2.9]                 # bar positions: room for brackets and outside labels between bars
    _stack(XB[0], class_counts, EVAL_ORDER_F, n_class)
    _stack(XB[1], sub_counts, SUB_ORDER, n_sub)
    if n_e2e:
        _stack(XB[2], e2e_counts, SUB_ORDER, n_e2e)

    # top-3 bracket left of each bar: correct + 2nd + 3rd
    def _top3(x, counts, total):
        n3 = counts.get("correct", 0) + counts.get("2nd correct", 0) + counts.get("3rd correct", 0)
        if not total:
            return
        xb = x - bar_w / 2 - 0.05
        ax_b.plot([xb + 0.035, xb, xb, xb + 0.035], [0, 0, n3, n3], color="#333333", lw=1.1, clip_on=False)
        ax_b.text(xb - 0.03, n3 / 2, f"top-3\n{n3}/{total}\n({100 * n3 / total:.1f}%)",
                  ha="right", va="center", fontsize=7.5, color="#333333")
    _top3(XB[0], class_counts, n_class)
    _top3(XB[1], sub_counts, n_sub)
    if n_e2e:
        _top3(XB[2], {"correct": e2e_top3}, n_e2e)   # correct class at rank 1 and subclass in subclassifier top 3

    _ticks = ["Class", "Subclass given\ncorrect class"]
    if n_e2e:
        _ticks.append("Subclass\noverall")
    ax_b.set_xticks(XB[:len(_ticks)])
    ax_b.set_xticklabels(_ticks, fontsize=8.5)
    ax_b.set_ylabel("Number of samples", fontsize=10, fontweight="bold")
    ax_b.set_xlim(-1.0, XB[len(_ticks) - 1] + 0.95)
    ax_b.spines[["top", "right"]].set_visible(False)
    ax_b.text(-0.18, 1.04, "b", transform=ax_b.transAxes,
              fontsize=13, fontweight="bold", va="top")

    fig.tight_layout()
    ax_b.legend(handles=handles, fontsize=8,
                bbox_to_anchor=(0, 1.12), loc="upper left",
                frameon=True, framealpha=0.95, edgecolor="lightgrey",
                handlelength=1.0, handletextpad=0.4, ncol=len(handles),
                borderpad=0.4, labelspacing=0.35)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out_path}")


def fig7_dilution(pred_df, out_path, dpi, margin_thr=0.50, tc_thr=0.25):
    """Paper Fig 7: dilution series — prediction margin vs tumor cell %.

    X: s1_prediction_margin  Y: s1_T1_fraction × 100
    Color: class_eval tier  Shape: patient sample (one per unique DNA-number)
    """
    EVAL_ORDER_F = ["correct", "2nd correct", "3rd correct", "false"]
    EVAL_PAL_F = PAPER_COLORS
    MARKERS = ["o", "^", "s", "D", "v", "P", "*"]

    df = pred_df.copy()
    df["s1_T1_fraction"]      = pd.to_numeric(df["s1_T1_fraction"],      errors="coerce")
    df["s1_prediction_margin"] = pd.to_numeric(df["s1_prediction_margin"], errors="coerce")
    df = df.dropna(subset=["s1_T1_fraction", "s1_prediction_margin"])

    def _patient(sid):
        m = re.search(r"DNA(\d+)", str(sid))
        return m.group(1) if m else sid

    def _dilution_frac(sid):
        """Extract dilution fraction from sample_id; None if undiluted."""
        m = re.search(r"_(\d+)_dilution", str(sid))
        if not m:
            return None
        v = m.group(1)
        # '001'→0.001, '01'→0.01, '05'→0.05, '10'→0.10, '50'→0.50, '125'→0.125
        if v == "125":
            return 0.125
        return int(v) / 1000.0 if (len(v) == 3 and v.startswith("00")) else int(v) / 100.0

    df["_patient"]  = df["sample_id"].apply(_patient)
    df["_dil_frac"] = df["sample_id"].apply(_dilution_frac)

    # T1 fraction of the undiluted sample per patient
    undil = df[df["_dil_frac"].isna()].set_index("_patient")["s1_T1_fraction"]
    df["_undil_t1"] = df["_patient"].map(undil)

    # y = T1_undiluted × dilution_fraction × 100; undiluted: T1 × 100
    df["_y"] = df.apply(
        lambda r: r["_undil_t1"] * r["_dil_frac"] * 100 if pd.notna(r["_dil_frac"])
                  else r["s1_T1_fraction"] * 100,
        axis=1
    )

    patients = sorted(df["_patient"].unique())
    pat_label  = {p: f"Sample {chr(65 + i)}" for i, p in enumerate(patients)}
    pat_marker = {p: MARKERS[i % len(MARKERS)]  for i, p in enumerate(patients)}

    # Dashed lines from the data, rounded up to the nearest 0.05 / 5%.
    # Vertical (margin): just above the highest margin of a sample whose correct class is absent from the top 3.
    # Horizontal (tumor cell %): where errors start, i.e. just above the highest tumor cell % at which the
    # correct class was NOT ranked first (the statistic quoted in the text: rank-1 calls hold above this level).
    incorrects = df[df["class_eval"] == "false"]
    not_rank1  = df[df["class_eval"] != "correct"]
    computed_margin_thr = np.ceil(incorrects["s1_prediction_margin"].max() / 0.05) * 0.05 if not incorrects.empty else margin_thr
    computed_tc_thr     = np.ceil(not_rank1["_y"].max() / 5) * 5 if not not_rank1.empty else tc_thr * 100

    fig, ax = plt.subplots(figsize=(8, 4.5))

    for pat in patients:
        for cat in EVAL_ORDER_F:
            sub = df[(df["_patient"] == pat) & (df["class_eval"] == cat)]
            if sub.empty:
                continue
            ax.scatter(sub["s1_prediction_margin"], sub["_y"],
                       color=EVAL_PAL_F[cat], marker=pat_marker[pat],
                       s=60, alpha=0.9, edgecolors="none", zorder=3)

    ax.axvline(computed_margin_thr, color="grey", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.axhline(computed_tc_thr,     color="grey", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.text(computed_margin_thr, 107,
            f"{computed_margin_thr:.2f}", color="grey", fontsize=8,
            va="bottom", ha="center", clip_on=False)
    ax.text(1.04, computed_tc_thr + 1.5,
            f"{computed_tc_thr:.0f}%", color="grey", fontsize=8,
            va="bottom", ha="right", clip_on=False)

    ax.set_xlabel("Prediction margin (T1 − T2)", fontsize=10)
    ax.set_ylabel(r"Tumour cell % ($T_{1,\,\mathrm{undil}} \times f_{\mathrm{dil}} \times 100$)", fontsize=9)
    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(-3, 105)
    ax.spines[["top", "right"]].set_visible(False)

    eval_handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=EVAL_PAL_F[c], markersize=8, label=c)
        for c in EVAL_ORDER_F if c in df["class_eval"].values
    ]
    sample_handles = [
        plt.Line2D([0], [0], marker=pat_marker[p], color="w",
                   markerfacecolor="#555555", markersize=8, label=pat_label[p])
        for p in patients
    ]

    leg1 = ax.legend(handles=eval_handles, title="Evaluation",
                     loc="upper left", bbox_to_anchor=(1.01, 0.80),
                     fontsize=9, title_fontsize=9,
                     frameon=False)
    ax.add_artist(leg1)
    ax.legend(handles=sample_handles, title="Sample",
              loc="upper left", bbox_to_anchor=(1.01, 0.42),
              fontsize=9, title_fontsize=9,
              frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out_path}")


# ─── dilution mode ────────────────────────────────────────────────────────────
def inject_dilution_labels(group_df, subtype_dfs, subtype_map):
    """Rename sample columns to encode ground-truth labels derived from undiluted predictions.

    For each sample base (D<digits> prefix), finds the undiluted column
    (no 'dilution' in the name), takes the Stage-2 subtype prediction (or
    Stage-1 class if no Stage-2 atlas exists), and renames every column
    belonging to that sample from 'D<digits>...' to '<subtype>_DNA<digits>...'
    so that _extract_true_label() can extract the label normally.
    """
    sample_to_label = {}

    for col in group_df.columns:
        if 'dilution' in col.lower():
            continue
        m = re.match(r'(D)(\d+)(.*)', col)
        if not m:
            continue
        base   = m.group(1) + m.group(2)   # e.g. D1234567
        digits = m.group(2)                 # e.g. 1234567

        # Stage 1 top prediction
        [(t1c, _)] = _top_non_contr(group_df[col], n=1)

        # Stage 2 subtype if atlas available for the Stage-1 class
        s2_dir = subtype_map.get(t1c)
        s2_df  = subtype_dfs.get(s2_dir) if s2_dir else None
        if s2_df is not None and col in s2_df.columns:
            [(st1c, _)] = _top_non_contr(s2_df[col], n=1)
            label = st1c if st1c else t1c
        else:
            label = t1c

        sample_to_label[base] = label
        print(f"  dilution mode: {base} → true label = {label}")

    def rename(col):
        m = re.match(r'(D)(\d+)(.*)', col)
        if not m:
            return col
        base = m.group(1) + m.group(2)
        label = sample_to_label.get(base)
        if label is None:
            return col
        return f'{label}_DNA{m.group(2)}{m.group(3)}'

    group_df.columns    = [rename(c) for c in group_df.columns]
    for df in subtype_dfs.values():
        df.columns = [rename(c) for c in df.columns]

    return group_df, subtype_dfs


# ─── repro mode ───────────────────────────────────────────────────────────────
def repro_consistency(pred_df, group_df, key_path, out, plots_dir, dpi):
    """Consistency of the calls between replicates of the same tumour (no ground truth).

    The consensus of a tumour is the most frequent call among its replicates (ties: the call with the highest mean
    fraction). Every pair of replicates of a tumour is an intra-run pair (same sequencing run) or an inter-run pair.
    Adds replicate_group / sequencing_run / consensus and agreement columns to pred_df and returns it.
    """
    key = pd.read_csv(key_path, sep="\t", dtype=str)
    for c in ("sample_id", "tumour", "sequencing_run"):
        if c not in key.columns:
            sys.exit(f"ERROR: --repro-key needs a column '{c}'")
    key = key.sort_values("sample_id", key=lambda v: -v.str.len())            # longest id first, for suffix matching
    def _row(name):
        hit = key[[name == k or str(name).endswith("_" + k) for k in key["sample_id"]]]
        return hit.iloc[0] if len(hit) else None
    d = pred_df.copy(); rows = [_row(x) for x in d["sample_id"]]
    d["replicate_group"] = [r["tumour"] if r is not None else None for r in rows]
    d["sequencing_run"] = [r["sequencing_run"] if r is not None else None for r in rows]
    col_of = {}                                                               # pred sample_id -> column of the fractions table
    for c in group_df.columns:
        r = _row(c)
        if r is not None:
            for sid in d["sample_id"]:
                rr = _row(sid)
                if rr is not None and rr["sample_id"] == r["sample_id"]: col_of[sid] = c
    for c in ("true_label", "true_macro_class", "class_eval", "class_eval_rank", "subclass_eval"):
        if c in d.columns: d[c] = np.nan                                      # no ground truth in a replicate series
    n_unmatched = int(d["replicate_group"].isna().sum())
    if n_unmatched: print(f"  repro mode: {n_unmatched} samples not in --repro-key (left out of the consistency tables)")

    def _frac_of(row, label, level):                                          # fraction this replicate gives to a label
        names = ("s1_T%d_class", "s1_T%d_fraction") if level == "class" else ("s2_T%d_subtype", "s2_T%d_fraction")
        for k in (1, 2, 3):
            if row.get(names[0] % k) == label: return float(row[names[1] % k])
        return 0.0
    def _consensus(g, lab_col, frac_col):
        t = g.groupby(lab_col)[frac_col].agg(["size", "mean"]).sort_values(["size", "mean"], ascending=False)
        return t.index[0] if len(t) else None

    d["consensus_class"] = None; d["consensus_subclass"] = None; per, pairs = [], []
    for tum, g in d.dropna(subset=["replicate_group"]).groupby("replicate_group", sort=True):
        cc = _consensus(g, "s1_T1_class", "s1_T1_fraction"); cs = _consensus(g.dropna(subset=["final_label"]), "final_label", "s1_T1_fraction")
        d.loc[g.index, "consensus_class"] = cc; d.loc[g.index, "consensus_subclass"] = cs
        fc = np.array([_frac_of(r, cc, "class") for _, r in g.iterrows()])
        fs = np.array([_frac_of(r, cs, "subclass") if r["s1_T1_class"] == cc and pd.notna(r.get("s2_T1_subtype")) else np.nan for _, r in g.iterrows()])
        mg = pd.to_numeric(g["s1_prediction_margin"], errors="coerce")
        per.append(dict(tumour=tum, replicates=len(g), runs=g["sequencing_run"].nunique(), consensus_class=cc,
                        class_agree=int((g["s1_T1_class"] == cc).sum()), consensus_subclass=cs, subclass_agree=int((g["final_label"] == cs).sum()),
                        class_fraction_mean=round(float(fc.mean()), 3), class_fraction_sd=round(float(fc.std(ddof=1)) if len(fc) > 1 else 0.0, 3),
                        class_fraction_min=round(float(fc.min()), 3), class_fraction_max=round(float(fc.max()), 3),
                        class_margin_min=round(float(mg.min()), 3),
                        subclass_fraction_mean=round(float(np.nanmean(fs)), 3) if np.isfinite(fs).any() else np.nan,
                        subclass_fraction_sd=round(float(np.nanstd(fs, ddof=1)), 3) if np.isfinite(fs).sum() > 1 else np.nan,
                        subclass_fraction_min=round(float(np.nanmin(fs)), 3) if np.isfinite(fs).any() else np.nan,
                        subclass_fraction_max=round(float(np.nanmax(fs)), 3) if np.isfinite(fs).any() else np.nan))
        idx = list(g.index)
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                a, b = g.loc[idx[i]], g.loc[idx[j]]; ca, cb = col_of.get(a["sample_id"]), col_of.get(b["sample_id"])
                r = float(np.corrcoef(group_df[ca].astype(float), group_df[cb].astype(float))[0, 1]) if ca and cb else np.nan
                pairs.append(dict(tumour=tum, sample_a=a["sample_id"], sample_b=b["sample_id"], run_a=a["sequencing_run"], run_b=b["sequencing_run"],
                                  comparison="intra-run" if a["sequencing_run"] == b["sequencing_run"] else "inter-run",
                                  same_class=bool(a["s1_T1_class"] == b["s1_T1_class"]), same_subclass=bool(a["final_label"] == b["final_label"]),
                                  abs_diff_class_fraction=round(abs(fc[i] - fc[j]), 3),
                                  abs_diff_subclass_fraction=round(abs(fs[i] - fs[j]), 3) if np.isfinite(fs[[i, j]]).all() else np.nan,
                                  pearson_r_fractions=round(r, 4)))
    d["class_agrees_with_consensus"] = np.where(d["replicate_group"].notna(), d["s1_T1_class"] == d["consensus_class"], np.nan)
    d["subclass_agrees_with_consensus"] = np.where(d["replicate_group"].notna(), d["final_label"] == d["consensus_subclass"], np.nan)
    per, pairs = pd.DataFrame(per), pd.DataFrame(pairs)
    per.to_csv(out / "repro.consistency.tsv", sep="\t", index=False); pairs.to_csv(out / "repro.pairs.tsv", sep="\t", index=False)

    L = ["Replicate consistency (no ground truth: agreement with the consensus call of each tumour)", ""]
    n = int(per["replicates"].sum())
    L.append(f"Tumours: {len(per)}; replicates: {n}")
    L.append(f"Class call equal to the consensus of the tumour    : {int(per['class_agree'].sum())}/{n}")
    L.append(f"Subclass call equal to the consensus of the tumour : {int(per['subclass_agree'].sum())}/{n}")
    L.append("")
    for comp in ("intra-run", "inter-run"):
        q = pairs[pairs["comparison"] == comp] if len(pairs) else pairs
        if not len(q): L.append(f"{comp} pairs: none"); continue
        L.append(f"{comp} pairs: {len(q)}")
        L.append(f"  same class    : {int(q['same_class'].sum())}/{len(q)}")
        L.append(f"  same subclass : {int(q['same_subclass'].sum())}/{len(q)}")
        L.append(f"  difference in class fraction    : median {q['abs_diff_class_fraction'].median():.3f}, max {q['abs_diff_class_fraction'].max():.3f}")
        if q["abs_diff_subclass_fraction"].notna().any():
            L.append(f"  difference in subclass fraction : median {q['abs_diff_subclass_fraction'].median():.3f}, max {q['abs_diff_subclass_fraction'].max():.3f}")
        L.append(f"  correlation of the fraction profiles (Pearson r) : median {q['pearson_r_fractions'].median():.3f}, min {q['pearson_r_fractions'].min():.3f}")
    L += ["", "Per tumour:", per.to_string(index=False)]
    (out / "repro.summary.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))
    for f in ("repro.consistency.tsv", "repro.pairs.tsv", "repro.summary.txt"): print(f"  -> {out / f}")

    # figure: fraction given to the consensus call, per replicate, coloured by sequencing run
    g_all = d.dropna(subset=["replicate_group"]); tums = list(per["tumour"]); runs = sorted(g_all["sequencing_run"].unique(), key=lambda v: (len(v), v))
    pal = ["#1e5fa8", "#e08a1e", "#3a9a5c", "#8a5fb5", "#c0504d", "#5b6770", "#b8a11a", "#2aa1a8"]; col = {r: pal[i % len(pal)] for i, r in enumerate(runs)}
    fig, axes = plt.subplots(1, 2, figsize=(max(7.5, 2.2 * len(tums) + 3), 4.2), sharey=True)
    for ax, level in zip(axes, ("class", "subclass")):
        for x, tum in enumerate(tums):
            g = g_all[g_all["replicate_group"] == tum]; cons = per.loc[per["tumour"] == tum, f"consensus_{level}"].iloc[0]
            for r in runs:
                gr = g[g["sequencing_run"] == r]
                if not len(gr): continue
                off = (runs.index(r) - (len(runs) - 1) / 2) * 0.16; xs = x + off + (np.arange(len(gr)) - (len(gr) - 1) / 2) * 0.045
                ys = [_frac_of(rw, cons, level) for _, rw in gr.iterrows()]
                agree = (gr["s1_T1_class"] if level == "class" else gr["final_label"]).values == cons
                ax.scatter(xs[agree], np.array(ys)[agree], s=42, color=col[r], edgecolor="white", linewidth=0.6, zorder=3)
                ax.scatter(xs[~agree], np.array(ys)[~agree], s=48, marker="X", color=col[r], edgecolor="black", linewidth=0.6, zorder=4)
        ax.set_xticks(range(len(tums)))
        ax.set_xticklabels([f"{t}\n{_fmt_label(per.loc[per['tumour'] == t, f'consensus_{level}'].iloc[0])}" for t in tums], fontsize=9)
        ax.set_ylim(0, 1.02); ax.set_xlim(-0.6, len(tums) - 0.4); ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.set_title(f"{level.capitalize()} level", fontsize=10); ax.set_xlabel("Tumour and consensus call")
    axes[0].set_ylabel("Fraction assigned to the consensus call")
    h = [plt.Line2D([], [], marker="o", linestyle="", color=col[r], markeredgecolor="white", markersize=7, label=f"Run {r}") for r in runs]
    h.append(plt.Line2D([], [], marker="X", linestyle="", color="#888888", markeredgecolor="black", markersize=7, label="Call differs from consensus"))
    fig.legend(handles=h, loc="center left", bbox_to_anchor=(0.995, 0.5), frameon=False, fontsize=9); fig.tight_layout()
    fig.savefig(plots_dir / "repro_consistency.png", dpi=dpi, bbox_inches="tight"); plt.close(fig); print(f"  -> {plots_dir / 'repro_consistency.png'}")
    return d


# ─── main ─────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    base = args.output_dir.resolve()
    base.mkdir(parents=True, exist_ok=True)

    # ── legacy mode ──────────────────────────────────────────────────────────
    if args.input_files and not args.group_file:
        for path in args.input_files:
            p = Path(path).resolve()
            results = pd.read_csv(p, index_col=0)
            ranking = rank_results(results)
            label = p.parent.name
            out_file = base / f"{label}.csv"
            ranking.to_csv(out_file, index=False)
            print(f"Wrote {out_file}")
        return

    # ── comprehensive mode ───────────────────────────────────────────────────
    if not args.group_file:
        print("ERROR: provide --group-file (or --input-files for legacy mode)", file=sys.stderr)
        sys.exit(1)

    out = base / "eval"
    out.mkdir(parents=True, exist_ok=True)
    plots_dir = out / "plots"
    plots_dir.mkdir(exist_ok=True)

    ranked_dir = base / "ranked"
    ranked_dir.mkdir(exist_ok=True)

    print("Loading group deconv output ...")
    group_df = pd.read_csv(args.group_file, index_col=0)

    if args.flat_regroup and args.subtype_dir and not args.hybrid:
        print("  [note] --flat-regroup set: ignoring --subtype-dir "
              "(no dedicated subclassifier atlases in this mode)")

    # Load subtype atlases
    subtype_dfs  = {}
    subtype_map  = {}
    ranked_inputs = [(args.group_file.resolve(), "group")]
    if args.subtype_dir and (not args.flat_regroup or args.hybrid):
        subtype_dir = args.subtype_dir.resolve()
        for sub_path in sorted(subtype_dir.glob("*/samples_methAtlas_deconv_output.csv")):
            dir_name = sub_path.parent.name
            if dir_name in ("group", "ranked", "eval"):
                continue
            subtype_dfs[dir_name] = pd.read_csv(sub_path, index_col=0)
            ranked_inputs.append((sub_path, dir_name))
            print(f"  Loaded subtype atlas: {dir_name} ({len(subtype_dfs[dir_name])} tissue types)")

        # Build group-class → subtype-dir mapping
        for cls in group_df.index:
            if cls.startswith("CONTR"):
                continue
            dir_name = _class_to_dir(cls)
            if dir_name in subtype_dfs:
                subtype_map[cls] = dir_name

    # Dilution mode: inject ground-truth labels from undiluted sample predictions
    if args.dilution_mode:
        print("Dilution mode: deriving true labels from undiluted samples ...")
        group_df, subtype_dfs = inject_dilution_labels(group_df, subtype_dfs, subtype_map)

    # Write ranked CSVs
    print("Writing ranked CSVs ...")
    for rank_path, label in ranked_inputs:
        results = pd.read_csv(rank_path, index_col=0)
        ranking = rank_results(results)
        out_file = ranked_dir / f"{label}.csv"
        ranking.to_csv(out_file, index=False)
        print(f"  -> {out_file}")

    # Load groupList for subtype→macro mapping
    groups_df = None
    if args.groups_file and args.groups_file.exists():
        groups_df = pd.read_csv(args.groups_file)
        print(f"Loaded groupList: {len(groups_df)} subtypes")

    # Build predictions table
    print("Building predictions table ...")
    if args.flat_regroup:
        if groups_df is None:
            print("ERROR: --flat-regroup requires --groups-file", file=sys.stderr)
            sys.exit(1)
        print("  [flat-regroup] regrouping/renormalising per-subtype fractions "
              f"using {args.groups_file.name} (no dedicated subclassifiers)")
        subtype_to_class = groups_df.set_index("subtype")["class"].to_dict()
        class_to_dir = {}
        if args.hybrid:
            class_to_dir = {c: _class_to_dir(c) for c in set(subtype_to_class.values()) if _class_to_dir(c) in subtype_dfs}
            print(f"  [hybrid] Stage 2 from dedicated subclassifiers for {len(class_to_dir)} classes: {sorted(class_to_dir)}")
        pred_df = build_predictions_flat_regroup(group_df, subtype_to_class, subtype_dfs, class_to_dir)
    else:
        pred_df = build_predictions(group_df, subtype_dfs, subtype_map)
    pred_df = add_true_macro_class(pred_df, groups_df)
    pred_df = add_eval_columns(pred_df)

    if args.repro_mode:
        if not args.repro_key:
            print("ERROR: --repro-mode requires --repro-key", file=sys.stderr); sys.exit(1)
        print("Repro mode: consistency between replicates (no ground truth) ...")
        pred_df = repro_consistency(pred_df, group_df, args.repro_key, out, plots_dir, args.dpi)

    pred_df.to_csv(out / "predictions.tsv", sep="\t", index=False)
    print(f"  -> {out / 'predictions.tsv'}")

    # Fractions table
    fractions_df = build_fractions_tsv(group_df)
    fractions_df.to_csv(out / "predictions.fractions.tsv", sep="\t")
    print(f"  -> {out / 'predictions.fractions.tsv'}")

    # ── tables (only when true labels available) ──────────────────────────────
    has_true = pred_df["true_macro_class"].notna().any()

    if has_true:
        # Top-1 confusion + stats
        cm_top1 = build_confusion(pred_df, "true_macro_class", "s1_T1_class")
        cm_top1.to_csv(out / "predictions.confusion.tsv", sep="\t")
        print(f"  -> {out / 'predictions.confusion.tsv'}")

        st_top1 = build_stats(pred_df, "true_macro_class", "s1_T1_class")
        st_top1.to_csv(out / "predictions.stats.tsv", sep="\t", index=False)
        print(f"  -> {out / 'predictions.stats.tsv'}")

        # Top-3 confusion + stats
        pred_df["_top3_pred"] = macro_top3_pred_col(pred_df)
        cm_top3 = build_confusion(pred_df, "true_macro_class", "_top3_pred")
        cm_top3.to_csv(out / "predictions.confusion.macro_top3.tsv", sep="\t")
        print(f"  -> {out / 'predictions.confusion.macro_top3.tsv'}")

        st_top3 = build_stats(pred_df, "true_macro_class", "_top3_pred")
        st_top3.to_csv(out / "predictions.stats.macro_top3.tsv", sep="\t", index=False)
        print(f"  -> {out / 'predictions.stats.macro_top3.tsv'}")

        # Subclass confusion + stats
        cm_sub = None
        sub_df = pred_df.dropna(subset=["s2_subclassifier", "s2_T1_subtype", "true_label"])
        if not sub_df.empty:
            cm_sub = build_confusion(sub_df, "true_label", "s2_T1_subtype")
            if groups_df is not None:
                # Order labels by subclassifier (group) membership, then alphabetically
                # within each group, so the block-diagonal structure is visible.
                subtype_to_class = groups_df.set_index("subtype")["class"].to_dict()
                ordered = sorted(cm_sub.index,
                                 key=lambda s: (subtype_to_class.get(s, s), s))
                cm_sub = cm_sub.loc[ordered, ordered]
            cm_sub.to_csv(out / "predictions.confusion.subclass.tsv", sep="\t")
            print(f"  -> {out / 'predictions.confusion.subclass.tsv'}")

            st_sub = build_stats(sub_df, "true_label", "s2_T1_subtype")
            st_sub.to_csv(out / "predictions.stats.subclass.tsv", sep="\t", index=False)
            print(f"  -> {out / 'predictions.stats.subclass.tsv'}")

    # ── summary stats ─────────────────────────────────────────────────────────
    if has_true:
        _n = len(pred_df)
        _top1 = (pred_df["class_eval"] == "correct").sum()
        _top3 = pred_df["class_eval"].isin(["correct", "2nd correct", "3rd correct"]).sum()
        _sub_df2 = pred_df[pred_df["subclass_eval"].notna() & (pred_df["subclass_eval"] != "")]
        _sub_n = len(_sub_df2)
        _sub_ok = (_sub_df2["subclass_eval"] == "correct").sum() if _sub_n > 0 else 0

        _margin = pd.to_numeric(pred_df["s1_prediction_margin"], errors="coerce")
        _t1_col = pd.to_numeric(pred_df["s1_T1_fraction"], errors="coerce")
        _is_false = pred_df["class_eval"] == "false"

        # AUC
        try:
            from sklearn.metrics import roc_auc_score as _roc_auc
            _y_true = (pred_df["class_eval"] == "correct").astype(int)
            _auc = _roc_auc(_y_true, _margin.fillna(0))
        except Exception:
            _auc = float("nan")

        # Auto threshold (margin)
        _max_false_m = _margin[_is_false].max() if _is_false.any() else 0.0
        _auto_m = float(np.ceil(_max_false_m / 0.05) * 0.05) if _is_false.any() else 0.0
        # sens/spec at auto threshold
        _above = _margin >= _auto_m
        _sens = (_above & ~_is_false).sum() / (~_is_false).sum() if (~_is_false).any() else float("nan")
        _spec = (~_above & _is_false).sum() / _is_false.sum() if _is_false.any() else float("nan")

        # T1 < 30%
        _low_t1 = _t1_col < 0.30
        _low_n = _low_t1.sum()
        _low_ok = ((~_is_false) & _low_t1).sum()

        # Above both thresholds
        _auto_t1 = float(np.ceil((_t1_col[_is_false] * 100).max() / 5) * 5) / 100 if _is_false.any() else 0.0
        _both = (_margin >= _auto_m) & (_t1_col >= _auto_t1)
        _both_n = _both.sum()
        _both_false = (_both & _is_false).sum()

        _summary_lines = [
            "=" * 60,
            "SUMMARY",
            "=" * 60,
            f"  Total samples   : {_n}",
            f"  Top-1 accuracy  : {_top1}/{_n} ({_top1/_n*100:.1f}%)",
            f"  Top-3 accuracy  : {_top3}/{_n} ({_top3/_n*100:.1f}%)",
        ]
        if _sub_n > 0:
            _summary_lines.append(f"  Subclass acc    : {_sub_ok}/{_sub_n} ({_sub_ok/_sub_n*100:.1f}%)  (all samples routed to a subclassifier)")
        # same breakdowns as Fig. 3b: class outcome over all samples; subclass outcome over composite-class samples
        # with a correct class call; end-to-end subclass accuracy over all samples
        if "class_eval_rank" in pred_df.columns:
            _ce = pred_df["class_eval_rank"].dropna(); _nc = len(_ce)
            _summary_lines.append("  Class outcome   : " + ", ".join(
                f"{c} {int((_ce == c).sum())} ({(_ce == c).mean() * 100:.1f}%)" for c in PAPER_ORDER4))
        if {"subclass_eval", "s2_subclassifier", "true_macro_class"} <= set(pred_df.columns):
            _sc = pred_df.loc[pred_df["subclass_eval"].notna() & (pred_df["true_macro_class"] == pred_df["s2_subclassifier"]), "subclass_eval"]
            if len(_sc):
                _summary_lines.append(f"  Subclass acc, correct class (composite classes): {int((_sc == 'correct').sum())}/{len(_sc)} "
                                      f"({(_sc == 'correct').mean() * 100:.1f}%); " + ", ".join(
                                          f"{c} {int((_sc == c).sum())} ({(_sc == c).mean() * 100:.1f}%)" for c in PAPER_ORDER4))
                _s3 = _sc.isin(["correct", "2nd correct", "3rd correct"])
                _summary_lines.append(f"  Subclass top-3, correct class (composite classes): {int(_s3.sum())}/{len(_sc)} ({_s3.mean() * 100:.1f}%)")
        if {"final_label", "true_label"} <= set(pred_df.columns):
            _e2e = (pred_df["final_label"] == pred_df["true_label"]); _e2e = _e2e[pred_df["true_label"].notna()]
            if len(_e2e):
                _summary_lines.append(f"  Subclass acc, end to end: {int(_e2e.sum())}/{len(_e2e)} ({_e2e.mean() * 100:.1f}%)")
                if {"class_eval_rank", "subclass_eval"} <= set(pred_df.columns):
                    _x = pred_df[pred_df["true_label"].notna()]
                    _t3 = (_x["final_label"] == _x["true_label"]) | ((_x["class_eval_rank"] == "correct") & _x["subclass_eval"].isin(["2nd correct", "3rd correct"]))
                    _summary_lines.append(f"  Subclass top-3, end to end: {int(_t3.sum())}/{len(_t3)} ({_t3.mean() * 100:.1f}%)  (correct class at rank 1, correct subclass within the subclassifier's top 3)")
        _summary_lines += [
            f"  Margin AUC      : {_auc:.3f}  (chance that a randomly chosen correct call has a higher margin than a randomly chosen incorrect one)",
            f"  Max false margin: {_max_false_m:.3f}  ->  guarantee threshold: {_auto_m:.2f}",
            f"  At margin>={_auto_m:.2f}  : sens {_sens*100:.1f}%, spec {_spec*100:.1f}%",
            (f"  T1 < 30%        : {_low_ok}/{_low_n} within top-3 ({_low_ok/_low_n*100:.1f}%)"
             if _low_n > 0 else "  T1 < 30%        : no samples"),
            f"  Above margin>={_auto_m:.2f} AND T1>={_auto_t1*100:.0f}%: {_both_n - _both_false}/{_both_n} correct (0 false)",
        ]
        if "control_dominant" in pred_df.columns:
            _cd = pred_df[pred_df["control_dominant"].fillna(False).astype(bool)]
            _cd_ok = int((_cd["class_eval_rank"] == "correct").sum()) if "class_eval_rank" in _cd else 0
            _summary_lines.append(f"  Control-dominant: {len(_cd)} samples (control fractions exceed the best tumor class); "
                                  f"{_cd_ok} correct at rank 1")
        _summary_lines += [
            "=" * 60,
        ]
        _summary_text = "\n".join(_summary_lines) + "\n"
        print("\n" + _summary_text)
        _summary_path = out / "predictions.summary.txt"
        _summary_path.write_text(_summary_text)
        print(f"  -> {_summary_path}")

    # ── plots ─────────────────────────────────────────────────────────────────
    print("Generating plots ...")
    r, t1 = auto_quadrant_thresholds(pred_df)
    print(f"  auto quadrant thresholds (S1): margin ≥ {r:.2f}, T1 ≥ {t1*100:.0f}%")
    r2, t1_2 = auto_quadrant_thresholds(
        pred_df, eval_col="subclass_eval",
        margin_col="s2_prediction_margin", t1_col="s2_T1_fraction")
    print(f"  auto quadrant thresholds (S2): margin ≥ {r2:.2f}, T1 ≥ {t1_2*100:.0f}%")

    if has_true:
        scatter_true_vs_T1(pred_df, plots_dir / "scatter_true_vs_T1.png", args.dpi)
    scatter_margin_vs_T1(pred_df, plots_dir / "scatter_margin_vs_T1.png", args.dpi, r, t1)
    if has_true:
        scatter_subclass_true_vs_T1(pred_df, plots_dir / "scatter_subclass_true_vs_T1.png", args.dpi)
    scatter_subclass_margin_vs_T1(pred_df, plots_dir / "scatter_subclass_margin_vs_T1.png", args.dpi, r2, t1_2)
    roc_curve_plot(pred_df, plots_dir / "roc_prediction_margin.png", args.dpi)
    if has_true:
        misclassification_plot(pred_df, plots_dir / "misclassification.png", args.dpi,
                               margin_thr=r, t1_thr=t1)
        _comp = None
        if groups_df is not None:
            _g = groups_df[~groups_df["subtype"].astype(str).str.startswith("CONTR")]
            _sz = _g.groupby("class")["subtype"].nunique(); _comp = set(_sz[_sz > 1].index)
        confusion_heatmap(cm_top1, plots_dir / "confusion_heatmap.png", args.dpi, composite=_comp)
        f1_barplot(st_top1, plots_dir / "f1_barplot.png", args.dpi)
        if cm_sub is not None:
            confusion_heatmap(cm_sub, plots_dir / "confusion_heatmap_subclass.png", args.dpi,
                              groups=(groups_df.set_index("subtype")["class"].to_dict() if groups_df is not None else None))

    # ── load Heidelberg metadata if provided ─────────────────────────────────
    heidelberg_meta = None
    if args.heidelberg_scores and args.heidelberg_scores.exists():
        print(f"Loading Heidelberg metadata from {args.heidelberg_scores} ...")
        heidelberg_meta = _load_heidelberg_meta(args.heidelberg_scores)
        print(f"  {len(heidelberg_meta)} samples with Heidelberg scores loaded")

    calibration_tier_map = None
    if args.calibration_tier_map and args.calibration_tier_map.exists():
        print(f"Loading calibration tier map from {args.calibration_tier_map} ...")
        calibration_tier_map = load_calibration_tier_map(args.calibration_tier_map)
        print(f"  {len(calibration_tier_map)} subtypes with a matched hierarchy tier")

    # ── paper figures ─────────────────────────────────────────────────────────
    if has_true:
        paper_dir = plots_dir / "paper_figures"
        paper_dir.mkdir(exist_ok=True)
        if args.dilution_mode:
            # Dilution mode: only fig7 (supfig3/4/5/6 are not meaningful for dilution series)
            print("Generating fig7 (dilution series) ...")
            fig7_dilution(pred_df, paper_dir / "fig7.tiff", args.dpi,
                          margin_thr=args.margin_threshold, tc_thr=0.25)
        else:
            print("Generating fig3ab ...")
            fig3ab(pred_df, paper_dir / "fig3ab.tiff", args.dpi)
            print("Generating supfig3 (subclass scatter) ...")
            supfig3_subclass_scatter(pred_df, paper_dir / "supfig3_subclass_scatter.tiff",
                                     args.dpi, meta_df=heidelberg_meta)
            if groups_df is not None:
                print("Generating supfigZ (coverage) ...")
                _atl = set(group_df.index.astype(str))
                for _f in Path(args.subtype_dir).glob("*/samples_methAtlas_deconv_output.csv") if args.subtype_dir else []:
                    _atl |= set(pd.read_csv(_f, index_col=0, usecols=[0]).index.astype(str))
                _gs = groups_df[~groups_df["subtype"].astype(str).str.startswith("CONTR")]
                _single = _gs.groupby("class")["subtype"].transform("nunique") == 1   # hierarchical atlases list these by class
                _atl |= set(_gs.loc[_single & _gs["class"].isin(_atl), "subtype"])
                supfigZ_coverage(pred_df, groups_df, _atl, paper_dir / "supfigZ_coverage.tiff", args.dpi, ref_counts=args.reference_counts)
            print("Generating supfig4 (ROC) ...")
            supfig4_roc(pred_df, paper_dir / "supfig4_roc.tiff", args.dpi, margin_thr=r)
            print("Generating supfig5 (margin vs T1) ...")
            supfig5_margin_vs_T1(pred_df, paper_dir / "supfig5_margin_vs_T1.tiff",
                                  args.dpi, margin_thr=r, t1_thr=t1)
            if "subclass_eval" in pred_df.columns:
                # data-derived thresholds for the subclass level, from the same rule, on the plotted samples
                _s2 = pred_df[pred_df["subclass_eval"].notna() & (pred_df["true_macro_class"] == pred_df["s2_subclassifier"])]
                r2s, t1_2s = auto_quadrant_thresholds(_s2, eval_col="subclass_eval",
                                                      margin_col="s2_prediction_margin", t1_col="s2_T1_fraction")
                print(f"Generating supfig5 subclass (margin >= {r2s:.2f}, T1 >= {t1_2s * 100:.0f}%) ...")
                supfig5_margin_vs_T1(pred_df, paper_dir / "supfig5_margin_vs_T1_subclass.tiff",
                                      args.dpi, margin_thr=r2s, t1_thr=t1_2s, level="subclass")
                print("Generating supfig4 subclass (ROC, subclassifier margin) ...")
                supfig4_roc(pred_df, paper_dir / "supfig4_roc_subclass.tiff", args.dpi, margin_thr=r2s, level="subclass")
            if heidelberg_meta is not None:
                class_tier_map = None
                if calibration_tier_map and groups_df is not None and "true_macro_class" in pred_df.columns:
                    class_tier_map = derive_class_tier_map(groups_df, calibration_tier_map)
                    if args.calibration_tier_map_class and args.calibration_tier_map_class.exists():
                        _c = pd.read_csv(args.calibration_tier_map_class)
                        class_tier_map.update(dict(zip(_c.iloc[:, 0], _c["score_column"])))   # first column = class name
                        print(f"  class-level tier map from {args.calibration_tier_map_class} ({len(_c)} classes)")
                    _t = groups_df[~groups_df["subtype"].astype(str).str.startswith("CONTR")].copy()
                    _t["subtype_score_tier"] = _t["subtype"].map(calibration_tier_map).fillna("heidelberg_class_score")
                    _t["class_score_tier"] = _t["class"].map(class_tier_map)
                    _t[["class", "subtype", "subtype_score_tier", "class_score_tier"]].to_csv(
                        out / "calibration_score_tiers_used.tsv", sep="\t", index=False)
                print("Generating supfig6 (Heidelberg score, class outcome vs class-matched score tier) ...")
                supfig6_heidelberg_score(pred_df, heidelberg_meta,
                                         paper_dir / "supfig6_heidelberg_score.tiff", args.dpi,
                                         tier_map=class_tier_map or calibration_tier_map,
                                         label_col="true_macro_class" if class_tier_map else "true_label")
                print("Generating supfig6 subclass (Heidelberg score, subclass outcome vs subclass-matched score tier) ...")
                supfig6_heidelberg_score(pred_df, heidelberg_meta,
                                         paper_dir / "supfig6_heidelberg_score_subclass.tiff", args.dpi,
                                         tier_map=calibration_tier_map, label_col="true_label", level="subclass")
                print("Generating supfigX_calibration_bracket (class and subclass outcome by score bracket) ...")
                # one figure, two panels: a = class outcome vs class-matched tier, b = subtype outcome vs subtype-matched tier
                with plt.rc_context(_PAPER_RC):
                    _fig, _axs = plt.subplots(1, 2, figsize=(13, 5), dpi=args.dpi)
                    supfig_calibration_bracket(pred_df, heidelberg_meta, None, args.dpi,
                                               tier_map=class_tier_map or calibration_tier_map, level="class",
                                               label_col="true_macro_class" if class_tier_map else "true_label",
                                               ax=_axs[0], panel="a")
                    supfig_calibration_bracket(pred_df, heidelberg_meta, None, args.dpi,
                                               tier_map=calibration_tier_map, level="subclass", label_col="true_label",
                                               ax=_axs[1], panel="b")
                    _fig.tight_layout()
                    _fig.savefig(paper_dir / "supfigX_calibration_bracket.tiff", dpi=args.dpi, bbox_inches="tight")
                    plt.close(_fig)
                print(f"  -> {paper_dir / 'supfigX_calibration_bracket.tiff'}")
                # ROC curves restricted to samples with a confident Heidelberg call (calibration score >= 0.9 at the
                # matching level: class-matched tier for the class curve, subclass-matched tier for the subclass curve)
                print("Generating supfig4 ROC curves for samples with a Heidelberg calibration score >= 0.9 ...")
                _m = pred_df.copy(); _m["_dna_key"] = _m["sample_id"].str.split(r"[_.]").str[0]
                _m = _m.merge(heidelberg_meta[["dna_key"] + HEIDELBERG_SCORE_COLS], left_on="_dna_key", right_on="dna_key", how="left")
                _ctm = class_tier_map or calibration_tier_map
                _sc = (matched_calibration_score(_m, "true_macro_class" if class_tier_map else "true_label", _ctm)
                       if _ctm else _m["heidelberg_class_score"])
                supfig4_roc(_m[_sc >= 0.9], paper_dir / "supfig4_roc_cal09.tiff", args.dpi, margin_thr=r)
                if "subclass_eval" in pred_df.columns:
                    _ss = (matched_calibration_score(_m, "true_label", calibration_tier_map)
                           if calibration_tier_map else _m["heidelberg_class_score"])
                    supfig4_roc(_m[_ss >= 0.9], paper_dir / "supfig4_roc_subclass_cal09.tiff", args.dpi, margin_thr=r2s, level="subclass")

    print("Done.")


if __name__ == "__main__":
    main()
