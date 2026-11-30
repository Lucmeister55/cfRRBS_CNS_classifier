"""Prepare reference samples (Illumina array data) for deconvolution with methAtlas.

Applies per-cluster count filtering, merges with a consistently covered (min 30x)
cluster index, selects differentially methylated regions, and writes group-level and
subtype-level reference atlases in methAtlas-compatible format.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare methAtlas reference files.")
    parser.add_argument("--samples-file", type=Path, default=None, help="Path to the clustered samples input CSV file")
    parser.add_argument("--metadata-file", type=Path, default=None, help="Path to the metadata CSV file")
    parser.add_argument("--groups-file", type=Path, default=None, help="Path to the group definitions CSV file")
    parser.add_argument("--cluster-index-file", type=Path, default=None, help="Path to the cluster index CSV used for the 30x filter")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory where methAtlas reference CSV files will be written")
    parser.add_argument("--n-var", type=int, default=7000,
                        help="Number of most-variable CpG clusters to retain (default: 7000)")
    parser.add_argument("--n-hypo-hyper", type=int, default=400,
                        help="Top-N hypo- and hypermethylated clusters per reference tissue (default: 400)")
    parser.add_argument("--n-hypo", type=int, default=None,
                        help="Top-N hypomethylated clusters per tissue (overrides --n-hypo-hyper for hypo)")
    parser.add_argument("--n-hyper", type=int, default=None,
                        help="Top-N hypermethylated clusters per tissue (overrides --n-hypo-hyper for hyper)")
    parser.add_argument("--save-intermediate", type=Path, default=None,
                        help="If set, save the group-median matrix (before feature selection) to this CSV path")
    parser.add_argument("--l2-lambda", type=float, default=0.0,
                        help="L2 regularisation lambda for deconvolution (written to deconv_config.json "
                             "in the output dir so Phase 2 can pick it up; default: 0.0 = no regularisation)")
    # subclassifier atlases (stage 2) may use their own groupList and feature-selection settings
    parser.add_argument("--subclassifier-groups-file", type=Path, default=None,
                        help="groupList whose multi-member classes get a subclassifier atlas (default: --groups-file). "
                             "Published model: --groups-file = groupList_sturgeonv2_flat.csv (class-level atlas, one column per "
                             "subclass) and this = groupList_sturgeonv2_hd128sf.csv")
    parser.add_argument("--sub-n-var", type=int, default=None, help="n_var for subclassifier atlases (default: --n-var)")
    parser.add_argument("--sub-n-hypo", type=int, default=None, help="n_hypo for subclassifier atlases (default: stage-1 value)")
    parser.add_argument("--sub-n-hyper", type=int, default=None, help="n_hyper for subclassifier atlases (default: stage-1 value)")
    # feature selection: "var" = n_var most-variable clusters + n_hypo/n_hyper per column (default, unchanged);
    # "dmr" = limma-style one-vs-rest differentially methylated clusters with FDR control, k per column
    parser.add_argument("--feature-selection", choices=["var", "dmr"], default="var",
                        help="feature selection for the group/class atlas (default: var = --n-var/--n-hypo/--n-hyper)")
    parser.add_argument("--sub-feature-selection", choices=["var", "dmr"], default=None,
                        help="feature selection for subclassifier atlases (default: same as --feature-selection)")
    parser.add_argument("--dmr-k", type=int, default=25,
                        help="dmr: significant DMRs kept per atlas column (k/2 hypo + k/2 hyper), group atlas (default 25)")
    parser.add_argument("--dmr-min-dbeta", type=float, default=0.1,
                        help="dmr: minimum |delta beta| vs the rest, group atlas (default 0.1)")
    parser.add_argument("--sub-dmr-k", type=int, default=100, help="dmr: DMRs per subtype in subclassifiers (default 100)")
    parser.add_argument("--sub-dmr-min-dbeta", type=float, default=0.05,
                        help="dmr: minimum |delta beta| vs the sibling subtypes, subclassifiers (default 0.05)")
    parser.add_argument("--dmr-fdr", type=float, default=0.05, help="dmr: Benjamini-Hochberg FDR threshold (default 0.05)")
    parser.add_argument("--sub-controls", choices=["merged", "separate"], default="merged",
                        help="control tissue in subclassifier atlases: one merged column (median over all control samples; "
                             "default) or one column per control tissue type")
    parser.add_argument("--sub-l2-lambda", type=float, default=None,
                        help="L2 lambda for deconvolution against subclassifier atlases (default: --l2-lambda); "
                             "written to deconv_config.json as sub_l2_lambda")
    return parser.parse_args()

args = parse_args()

samples_file = args.samples_file.resolve() if args.samples_file else None
metadata_file = args.metadata_file.resolve() if args.metadata_file else None
groups_file = args.groups_file.resolve() if args.groups_file else None
cluster_index_file = args.cluster_index_file.resolve() if args.cluster_index_file else None
output_dir = args.output_dir.resolve() if args.output_dir else Path.cwd()
N_VAR        = args.n_var
N_HYPO_HYPER = args.n_hypo_hyper
N_HYPO  = args.n_hypo  if args.n_hypo  is not None else N_HYPO_HYPER
N_HYPER = args.n_hyper if args.n_hyper is not None else N_HYPO_HYPER
SUB_N_VAR   = args.sub_n_var   if args.sub_n_var   is not None else N_VAR
SUB_N_HYPO  = args.sub_n_hypo  if args.sub_n_hypo  is not None else N_HYPO
SUB_N_HYPER = args.sub_n_hyper if args.sub_n_hyper is not None else N_HYPER
SUB_L2      = args.sub_l2_lambda if args.sub_l2_lambda is not None else args.l2_lambda
sub_groups_file = args.subclassifier_groups_file.resolve() if args.subclassifier_groups_file else None
FS = args.feature_selection
SUB_FS = args.sub_feature_selection or FS


# ─── DMR feature selection (limma-style, Smyth 2004) ────────────────────────────────────────────────────────────────────
# Per atlas column: two-group linear model on M-values (that column's samples vs all other samples of the atlas), pooled
# residual variance, empirical-Bayes prior (d0, s0^2) fitted with limma's fitFDist moment estimator, moderated t on
# d + d0 df, two-sided p-value, Benjamini-Hochberg FDR across clusters. A cluster is a DMR if FDR < fdr and
# |delta beta| >= min_dbeta; the k/2 most significant hypo- and k/2 hypermethylated DMRs are kept per column
# (per-column quota: rare subtypes always get their own markers). Validated in the reference nested / repeated-split CV
# (results/classifier/predictions/ref_CV/dmr_*).
def _trigamma_inverse(x):
    from scipy.special import polygamma
    y = 0.5 + 1.0 / x
    for _ in range(50):
        tri = polygamma(1, y); dif = tri * (1 - tri / x) / polygamma(2, y); y = y + dif
        if np.max(-dif / y) < 1e-8: break
    return y


def _fit_f_dist(s2, d):
    from scipy.special import digamma, polygamma
    ok = np.isfinite(s2) & (s2 > 0) & (d > 0); s2, d = s2[ok], d[ok]
    if len(s2) < 3: return np.inf, float(np.median(s2)) if len(s2) else 1.0
    e = np.log(s2) - digamma(d / 2) + np.log(d / 2); emean = e.mean()
    evar = ((e - emean) ** 2).sum() / (len(e) - 1) - np.mean(polygamma(1, d / 2))
    if evar > 0:
        d0 = 2 * _trigamma_inverse(evar); return float(d0), float(np.exp(emean + digamma(d0 / 2) - np.log(d0 / 2)))
    return np.inf, float(np.exp(emean))


def _bh(p):
    n = len(p)
    if n == 0: return p
    o = np.argsort(p); r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]
    q = np.empty(n); q[o] = np.minimum(r, 1.0); return q


def dmr_select(values, sample_groups, columns, k, min_dbeta, fdr, eps=0.01):
    """values: clusters x samples beta matrix (NaN allowed); sample_groups: atlas column of each sample.
    Returns the cluster row positions selected for the atlas (union over columns) and per-column DMR counts."""
    from scipy import stats as st
    B = np.asarray(values, dtype=np.float64); lab = np.asarray(sample_groups)
    ok = ~np.isnan(B); Bc = np.clip(np.where(ok, B, 0.5), 0, 1); M = np.log2((Bc + eps) / (1 - Bc + eps))
    stats = {}
    for c in columns:
        idx = lab == c
        stats[c] = (ok[:, idx].sum(1).astype(float), np.where(ok[:, idx], B[:, idx], 0).sum(1),
                    np.where(ok[:, idx], M[:, idx], 0).sum(1), np.where(ok[:, idx], M[:, idx] ** 2, 0).sum(1))
    tot = [sum(stats[c][i] for c in columns) for i in range(4)]
    half = max(k // 2, 1); rows = set(); counts = {}
    with np.errstate(all="ignore"):
        for c in columns:
            n1, sb, sm, smm = stats[c]; n2 = tot[0] - n1
            m1, m2 = sm / n1, (tot[2] - sm) / n2
            ss = (smm - n1 * m1 ** 2) + ((tot[3] - smm) - n2 * m2 ** 2); d = n1 + n2 - 2; s2 = ss / d
            good = (n1 >= 2) & (n2 >= 2) & (s2 > 0) & np.isfinite(s2)
            d0, s02 = _fit_f_dist(s2[good], d[good])
            post = (d0 * s02 + d * s2) / (d0 + d) if np.isfinite(d0) else np.full_like(s2, s02)
            t = (m1 - m2) / np.sqrt(post * (1 / n1 + 1 / n2))
            p = 2 * st.t.sf(np.abs(t), d + (d0 if np.isfinite(d0) else 1e6))
            q = np.full(len(t), np.nan); q[good] = _bh(p[good])
            db = sb / n1 - (tot[1] - sb) / n2
            sig = good & (q < fdr) & (np.abs(db) >= min_dbeta)
            hypo = np.where(sig & (db < 0))[0]; hyper = np.where(sig & (db > 0))[0]
            rows.update(hypo[np.argsort(t[hypo])[:half]].tolist()); rows.update(hyper[np.argsort(-t[hyper])[:half]].tolist())
            counts[c] = int(sig.sum())
    return np.array(sorted(rows), dtype=np.int64), counts


def select_dmrs(df, n_var, n_hypo, n_hyper):
    """Top n_var clusters by variance across the columns, then the n_hypo lowest / n_hyper highest per column.
    n_hypo = n_hyper = 0 keeps all top-n_var clusters (same convention as the tuning / CV scripts)."""
    inter_var = df.var(axis=1).nlargest(n_var)
    df = df[df.index.isin(inter_var.index)]
    if n_hypo == 0 and n_hyper == 0:
        return df
    parts = []
    for ref in list(df):
        if n_hypo > 0: parts.append(df.nsmallest(n_hypo, ref))
        if n_hyper > 0: parts.append(df.nlargest(n_hyper, ref))
    return pd.concat(parts).drop_duplicates()


if samples_file is None:
    raise FileNotFoundError("Please provide --samples-file")
if metadata_file is None:
    raise FileNotFoundError("Please provide --metadata-file")
if groups_file is None:
    raise FileNotFoundError("Please provide --groups-file")
if cluster_index_file is None:
    raise FileNotFoundError("Please provide --cluster-index-file")

output_dir.mkdir(parents=True, exist_ok=True)

print(f"Using samples file: {samples_file}")
print(f"Using metadata file: {metadata_file}")
print(f"Using groups file: {groups_file}")
print(f"Using cluster index file: {cluster_index_file}")
print(f"Using output directory: {output_dir}")

filter = 3

samples_df = pd.read_csv(samples_file, index_col='clusterID')
samples_df.sort_values(by='clusterID', inplace=True)
# calculate the amount of clusters in each sample
cluster_amount = dict.fromkeys(list(samples_df))
for sample in list(samples_df):
    cluster_amount[sample] = len(samples_df)-samples_df[sample].isna().sum()
    print(f"The amount of clusters in {sample}: {cluster_amount[sample]}")
# remove clusters with low coverage/count and calculate amount of remaining clusters
metadata_df = pd.read_csv(metadata_file, index_col='clusterID')
filter_df = metadata_df.filter(regex='count') # if NGS: regex='depth', if array: regex='count'
filter_df.rename(columns = lambda x: x.rsplit(' count', 1)[0], inplace=True)
for sample in list(samples_df):
    samples_df[sample] = samples_df[sample].mask(filter_df[sample] < filter)
    remaining_clusters = len(samples_df)-samples_df[sample].isna().sum()
    print(f"The amount of clusters in {sample} with coverage/count lower than {filter}: {cluster_amount[sample] - remaining_clusters}")
    print(f"The amount of remaining clusters in {sample}: {remaining_clusters}")
samples_df.dropna(how='all', inplace=True)

## merge with consistently covered (min 30x) clusters
index = pd.read_csv(cluster_index_file)
samples_df = index.merge(samples_df, on='clusterID', how='left')
samples_df.index = samples_df['clusterID']
samples_df.drop(columns=['clusterID'], inplace=True)
samples_df.dropna(how='all', inplace=True)
samples_df = samples_df[samples_df.index < 203098]

samples_df.columns = [re.split(r'_(DNA|GSM)\d+|_\d{10,12}_R\d+C\d+', c)[0] for c in samples_df.columns]

## make a separate dataframe with larger groups (for hierarchical classification)
# rename samples
group_df = pd.read_csv(groups_file, sep=',', index_col=["subtype"])
groups_df = samples_df.rename(columns=group_df["class"])
# take median per group
groups_df = groups_df.groupby(by=groups_df.columns, axis=1).median()
# optionally save the pre-feature-selection group medians for hyperparameter tuning
if args.save_intermediate:
    Path(args.save_intermediate).parent.mkdir(parents=True, exist_ok=True)
    groups_df.to_csv(args.save_intermediate)
    print(f"Saved intermediate group medians to {args.save_intermediate}")
if FS == "dmr":
    # significant one-vs-rest DMRs per atlas column, computed on individual samples
    _cols_lab = np.array([group_df["class"].get(c, c) for c in samples_df.columns])
    _rows, _counts = dmr_select(samples_df.values, _cols_lab, list(groups_df.columns), args.dmr_k, args.dmr_min_dbeta, args.dmr_fdr)
    groups_df = groups_df.iloc[_rows]
    print(f"DMR selection (group atlas): k={args.dmr_k}, min |dbeta|={args.dmr_min_dbeta}, FDR<{args.dmr_fdr}: "
          f"{len(_rows)} clusters; significant DMRs per column min {min(_counts.values())}, median {int(np.median(list(_counts.values())))}")
else:
    # highest inter variance, then top N hypo-/hypermethylated per group
    groups_df = select_dmrs(groups_df, N_VAR, N_HYPO, N_HYPER)

groups_df['CpGs'] = 'cg' + groups_df.index.astype(str)
groups_df = groups_df.set_index("CpGs")

output_dir.mkdir(parents=True, exist_ok=True)
_hypo_str  = f"{N_HYPO}HYPO"
_hyper_str = f"{N_HYPER}HYPER"
_fs_tag = (f"DMRk{args.dmr_k}-dbeta{args.dmr_min_dbeta}-fdr{args.dmr_fdr}" if FS == "dmr"
           else f"top{_hypo_str}-{_hyper_str}mostVar{N_VAR}")
groups_df.to_csv(output_dir / f'HBgroup-count3-30xindex-{_fs_tag}_refs-methAtlas.csv')

## per-class subtype atlases (for hierarchical classification)
sub_group_df = pd.read_csv(sub_groups_file, sep=',', index_col=["subtype"]) if sub_groups_file else group_df
if sub_groups_file:
    print(f"Using subclassifier groups file: {sub_groups_file}")
_sub_hypo_str, _sub_hyper_str = f"{SUB_N_HYPO}HYPO", f"{SUB_N_HYPER}HYPER"
if SUB_FS == "dmr":
    print(f"Subclassifier feature selection: DMR k={args.sub_dmr_k}, min |dbeta|={args.sub_dmr_min_dbeta}, FDR<{args.dmr_fdr}, L2={SUB_L2}")
    _sub_tag = f"DMRk{args.sub_dmr_k}-dbeta{args.sub_dmr_min_dbeta}-fdr{args.dmr_fdr}"
else:
    print(f"Subclassifier feature selection: n_var={SUB_N_VAR}, n_hypo={SUB_N_HYPO}, n_hyper={SUB_N_HYPER}, L2={SUB_L2}")
    _sub_tag = f"top{_sub_hypo_str}-{_sub_hyper_str}mostVar{SUB_N_VAR}"
# find which groups need further subtyping: classes with >= 2 subtypes present in the reference data
class_dfs = {}
for class_value, members in sub_group_df.groupby("class").groups.items():
    subtypes = [s for s in members if s in samples_df.columns]
    missing = [s for s in members if s not in samples_df.columns]
    if missing:
        print(f"  {class_value}: no reference samples for {missing}, skipped")
    if len(subtypes) < 2:
        continue
    class_dfs[class_value] = samples_df[subtypes]

# unique names: samples_df has one column per sample named by its label, so a name selects all samples of that tissue
_all_contr_cols = sorted({c for c in samples_df.columns if c.startswith("CONTR")})

for class_value in class_dfs:
    subtypes_df = class_dfs[class_value]
    _sample_vals, _sample_lab = subtypes_df.values, np.array(subtypes_df.columns)
    # Build a merged CONTR sink from all CONTRs NOT already in this subclassifier.
    # Excluded from feature selection (added after DMR step) but present in the NNLS
    # solve as a healthy-tissue absorber; ignored by _top_non_contr during prediction.
    _contr_already_here = {c for c in subtypes_df.columns if c.startswith("CONTR")}
    _sink_cols = [c for c in _all_contr_cols if c not in _contr_already_here]
    if not _sink_cols:
        merged_contr_sink = None
    elif args.sub_controls == "separate":   # one median column per control tissue type (named CONTR_*)
        _c = samples_df[_sink_cols]; merged_contr_sink = _c.groupby(by=_c.columns, axis=1).median()
    else:
        merged_contr_sink = samples_df[_sink_cols].median(axis=1).rename("CONTR")
    # take median per group
    subtypes_df = subtypes_df.groupby(by=subtypes_df.columns, axis=1).median()
    # feature selection on tumor subtypes only — CONTR sink added after to keep it out of feature selection
    if SUB_FS == "dmr":
        _rows, _counts = dmr_select(_sample_vals, _sample_lab, list(subtypes_df.columns), args.sub_dmr_k,
                                    args.sub_dmr_min_dbeta, args.dmr_fdr)
        subtypes_df = subtypes_df.iloc[_rows]
        print(f"  {class_value}: significant DMRs per subtype {_counts}")
    else:
        subtypes_df = select_dmrs(subtypes_df, SUB_N_VAR, SUB_N_HYPO, SUB_N_HYPER)
    # add merged CONTR sink after feature selection
    if merged_contr_sink is not None:
        subtypes_df = subtypes_df.join(merged_contr_sink, how='left')
    subtypes_df['CpGs'] = 'cg' + subtypes_df.index.astype(str)
    subtypes_df = subtypes_df.set_index("CpGs")
    class_value_clean = class_value.replace(" ", "").replace(",", "").replace("-", "G")
    subtypes_df.to_csv(output_dir / f'HBsubtype-count3-30xindex-{_sub_tag}_refs-methAtlas_{class_value_clean}.csv')
    print(f"  subclassifier {class_value}: {subtypes_df.shape[1]} columns x {subtypes_df.shape[0]} clusters")

# Write deconv config so Phase 2 can pick up the l2-lambda value
_cfg = {"l2_lambda": args.l2_lambda, "n_var": N_VAR, "n_hypo": N_HYPO, "n_hyper": N_HYPER,
        "sub_l2_lambda": SUB_L2, "sub_n_var": SUB_N_VAR, "sub_n_hypo": SUB_N_HYPO, "sub_n_hyper": SUB_N_HYPER,
        "groups_file": str(groups_file), "subclassifier_groups_file": str(sub_groups_file or groups_file),
        "feature_selection": FS, "sub_feature_selection": SUB_FS, "dmr_fdr": args.dmr_fdr,
        "dmr_k": args.dmr_k, "dmr_min_dbeta": args.dmr_min_dbeta, "sub_dmr_k": args.sub_dmr_k,
        "sub_dmr_min_dbeta": args.sub_dmr_min_dbeta}
_cfg_path = output_dir / "deconv_config.json"
with open(_cfg_path, "w") as _fh:
    json.dump(_cfg, _fh, indent=2)
print(f"Wrote deconv config to {_cfg_path}")
