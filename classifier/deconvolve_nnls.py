#!/usr/bin/env python3
"""Deconvolve samples against a reference atlas with non-negative least squares (NNLS), optionally L2-penalised.

Input and output formats follow methAtlas (Moss et al., 2018), so atlases from prepMeth_atlas_refs.py and samples from
prepMeth_atlas_BT.py / prepMeth_atlas_array.py can be used directly:
  atlas   CSV, first column feature IDs (cg<clusterID>), one column per reference profile (median beta)
  samples CSV, first column feature IDs, one column per sample (beta); missing values allowed
For every sample, only features with a value in both the sample and the atlas are used. The coefficients x >= 0 minimise
||Ax - b||^2 + lambda ||x||^2 (solved as plain NNLS on A augmented with sqrt(lambda) * I and b with zeros) and are
normalised to sum to 1.

Output: <out_dir>/<samples file name without .csv>_deconv_output.csv, rows = atlas columns, columns = samples.

Usage:
  python deconvolve_nnls.py --atlas atlas.csv --out-dir out/ [--l2-lambda 0] samples_methAtlas.csv
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls


def read_matrix(path):
    """CSV with feature IDs in the first column; sorted, duplicate IDs dropped (first kept)."""
    df = pd.read_csv(path)
    df = df.rename(columns={df.columns[0]: "acc"}).sort_values("acc").drop_duplicates("acc")
    return df.set_index("acc")


def deconvolve_one(b, atlas, l2_lambda=0.0):
    """NNLS (optionally L2-penalised) of one sample (Series) against the atlas; returns fractions summing to 1."""
    data = pd.concat([b.rename("_sample"), atlas], axis=1, join="inner").dropna()
    if data.empty:
        return np.full(atlas.shape[1], np.nan), 0
    A, y = data[atlas.columns].to_numpy(float), data["_sample"].to_numpy(float)
    if l2_lambda > 0:
        A = np.vstack([A, np.sqrt(l2_lambda) * np.eye(A.shape[1])])
        y = np.concatenate([y, np.zeros(A.shape[1])])
    x, _ = nnls(A, y)
    if x.sum() > 0:
        x = x / x.sum()
    return x, data.shape[0]


def _work(args):
    name, b, atlas, l2 = args
    return name, deconvolve_one(b, atlas, l2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("samples", type=Path, help="samples CSV (first column feature IDs)")
    p.add_argument("--atlas", type=Path, required=True, help="atlas CSV (first column feature IDs)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--l2-lambda", type=float, default=0.0, help="L2 penalty (default 0 = plain NNLS)")
    p.add_argument("--threads", type=int, default=None, help="worker processes (default: all cores)")
    a = p.parse_args()

    atlas, samples = read_matrix(a.atlas), read_matrix(a.samples)
    jobs = [(c, samples[c], atlas, a.l2_lambda) for c in samples.columns]
    with Pool(a.threads) as pool:
        res = dict(pool.map(_work, jobs))
    for c in samples.columns:
        n = res[c][1]
        print(f"{c}: {n} features" if n else f"Warning: {c} has no features shared with the atlas", file=sys.stderr)
    out = pd.DataFrame({c: res[c][0] for c in samples.columns}, index=atlas.columns)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    stem = a.samples.name[:-3] if a.samples.name.endswith(".gz") else a.samples.name
    stem = stem[:-4] if stem.endswith(".csv") else stem
    out_path = a.out_dir / f"{stem}_deconv_output.csv"
    out.to_csv(out_path, float_format="%.3f")
    print(f"-> {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
