"""Prepare array (EPIC/450k) test samples for methAtlas deconvolution.

Array counterpart of prepMeth_atlas_BT.py. Arrays have no sequencing depth, so the filter is the one used for the
reference: a cluster value is kept when at least --min-count probes of the cluster have a value; clusters are limited
to the 30x cluster index. Several cluster folders (samples_clustered.csv + metadata_clusters.csv) can be combined.
Columns can be renamed from <label>_<array id> to <label>_<sample id>_EPIC with --id-map (TSV with file_stem and the
sample id column), so that downstream scripts recognise the same sample ids as for the sequenced samples.
"""
import argparse
from pathlib import Path
import pandas as pd, numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--clusters-dir", type=Path, nargs="+", required=True)
p.add_argument("--cluster-index-file", type=Path, required=True)
p.add_argument("--output-file", type=Path, required=True)
p.add_argument("--min-count", type=int, default=3)
p.add_argument("--id-map", type=Path, default=None); p.add_argument("--id-col", default="dna")
a = p.parse_args()
valid = set(pd.read_csv(a.cluster_index_file)["clusterID"].values); parts = []
for d in a.clusters_dir:
    s = pd.read_csv(d / "samples_clustered.csv", index_col="clusterID", dtype=np.float32)
    c = pd.read_csv(d / "metadata_clusters.csv", index_col="clusterID").filter(regex="count"); c.columns = [x.rsplit(" count", 1)[0] for x in c.columns]
    for col in s.columns.intersection(c.columns): s[col] = s[col].where(c[col] >= a.min_count)
    print(f"{d.name}: {s.shape[1]} arrays"); parts.append(s)
S = pd.concat(parts, axis=1); S = S.loc[S.index.isin(valid) & (S.index < 203098)].dropna(how="all").sort_index()
if a.id_map:
    m = pd.read_csv(a.id_map, sep="\t"); ren = {}
    for col in S.columns:
        hit = m[[col.endswith("_" + fs) for fs in m.file_stem]]
        if len(hit) == 1: ren[col] = col[: -len(hit.file_stem.iloc[0])] + f"{hit[a.id_col].iloc[0]}_EPIC"
    S = S[list(ren)].rename(columns=ren); print(f"renamed {len(ren)} arrays to sample ids")
S.index = "cg" + S.index.astype(int).astype(str); S.index.name = "CpGs"; a.output_file.parent.mkdir(parents=True, exist_ok=True); S.to_csv(a.output_file)
print(f"written {S.shape} -> {a.output_file}")
