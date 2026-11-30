#!/usr/bin/env python3
"""Generate the fictional toy dataset in example/toy_data/ (fixed seed; all values simulated, no real samples).

Design: 400 clusters; three tumor classes with six subclasses (ALPHA_1-3, BETA_1-2, GAMMA_1) and two control tissues
(CONTR_X, CONTR_Y). Each subclass profile is its class profile with a subclass-specific subset of clusters changed.
  reference/  15 simulated array samples per subclass and control (beta + probe count per cluster)
  test/       12 simulated sequencing samples: tumor profile mixed with a control profile at a known tumor fraction,
              plus noise, missing clusters and read depths partly below 30x
  groupList_toy_flat.csv     one class per subclass (class-level atlas of all subclasses)
  groupList_toy_classes.csv  subclass -> class (summing fractions per class, and the subclassifiers)
  cluster_index.csv          clusters retained for deconvolution (all 400)
  test/truth.tsv             true subclass, class and tumor fraction of each test sample
"""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
OUT = Path(__file__).resolve().parent / "toy_data"
N = 400
clusters = np.sort(rng.choice(np.arange(1, 200000), N, replace=False))      # fictional cluster IDs (< 203,098)
CLASSES = {"ALPHA": ["ALPHA_1", "ALPHA_2", "ALPHA_3"], "BETA": ["BETA_1", "BETA_2"], "GAMMA": ["GAMMA_1"]}
CONTROLS = ["CONTR_X", "CONTR_Y"]

def beta_profile(n): return rng.beta(0.6, 0.6, n)
def perturb(p, frac):
    q = p.copy(); idx = rng.choice(len(p), int(frac * len(p)), replace=False); q[idx] = beta_profile(len(idx)); return q

profiles = {}
for cls, subs in CLASSES.items():
    base = beta_profile(N)
    for s in subs:
        profiles[s] = perturb(base, 0.15) if len(subs) > 1 else base
for c in CONTROLS:
    profiles[c] = beta_profile(N)

# reference: 15 arrays per profile; column names <label>_<12-digit slide>_R<row>C01 (all-zero slide numbers: fictional)
ref_beta, ref_count, k = {}, {}, 0
for lab, p in profiles.items():
    for r in range(15):
        k += 1
        name = f"{lab}_{k:012d}_R{(r % 8) + 1:02d}C01"
        ref_beta[name] = np.clip(p + rng.normal(0, 0.05, N), 0, 1)
        cnt = rng.integers(1, 12, N); ref_count[name] = cnt          # probes per cluster; < 3 is filtered out
ref_beta = pd.DataFrame(ref_beta, index=pd.Index(clusters, name="clusterID")).round(4)
ref_meta = pd.DataFrame({f"{c} count": v for c, v in ref_count.items()}, index=ref_beta.index)

# test: 12 samples, true subclass x tumor fraction, mixed with a control profile
tumor_labels = [s for subs in CLASSES.values() for s in subs]
test_beta, test_depth, truth = {}, {}, []
for i in range(12):
    lab = tumor_labels[i % len(tumor_labels)]
    tf = [0.9, 0.7, 0.5, 0.35][i // 3 % 4] if i < 12 else 0.5
    ctrl = profiles[CONTROLS[i % 2]]
    x = np.clip(tf * profiles[lab] + (1 - tf) * ctrl + rng.normal(0, 0.07, N), 0, 1)
    x[rng.random(N) < 0.15] = np.nan                                      # clusters not captured
    name = f"{lab}_DNA{i + 1:06d}"
    test_beta[name] = x; test_depth[name] = rng.integers(5, 300, N)        # some clusters below 30x
    truth.append(dict(sample_id=f"DNA{i + 1:06d}", true_subclass=lab, true_class=next(c for c, s in CLASSES.items() if lab in s), tumor_fraction=tf))
test_beta = pd.DataFrame(test_beta, index=pd.Index(clusters, name="clusterID")).round(4)
test_meta = pd.DataFrame({f"{c} depth": v for c, v in test_depth.items()}, index=test_beta.index)

(OUT / "reference").mkdir(parents=True, exist_ok=True); (OUT / "test").mkdir(parents=True, exist_ok=True)
ref_beta.to_csv(OUT / "reference/samples_clustered.csv"); ref_meta.to_csv(OUT / "reference/metadata_clusters.csv")
test_beta.to_csv(OUT / "test/samples_clustered.csv"); test_meta.to_csv(OUT / "test/metadata_clusters.csv")
pd.DataFrame(truth).to_csv(OUT / "test/truth.tsv", sep="\t", index=False)
pd.DataFrame({"clusterID": clusters}).to_csv(OUT / "cluster_index.csv", index=False)
labels = tumor_labels + CONTROLS
pd.DataFrame({"class": labels, "subtype": labels}).to_csv(OUT / "groupList_toy_flat.csv", index=False)
cls_of = {s: c for c, subs in CLASSES.items() for s in subs} | {c: c for c in CONTROLS}
pd.DataFrame({"class": [cls_of[l] for l in labels], "subtype": labels}).to_csv(OUT / "groupList_toy_classes.csv", index=False)
print(f"toy data written to {OUT}: reference {ref_beta.shape}, test {test_beta.shape}")
