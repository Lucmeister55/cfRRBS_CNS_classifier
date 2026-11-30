# cfRRBSvsEPIC

DNA methylation-based classification of CNS tumors from cf-RRBS data by NNLS deconvolution against reference profiles built from methylation arrays.

Each sample is deconvolved against a class-level atlas that holds one reference profile per subclass. The class call is the sum of the fractions of the subclasses of each class, and the difference between the two highest class scores (T1 − T2 margin) is the confidence measure. For classes with several subclasses, a class-specific subclassifier atlas then assigns the subclass. Classes follow the superfamilies of the Heidelberg v12.8 hierarchy; subclasses are SturgeonV2 labels.

---

## Installation

```bash
pip install -r requirements.txt
```

Test samples and reference arrays are first aggregated into CpG clusters with `cluster_samples.py` from [`clusters/`](../clusters), which also needs pybedtools and BEDTools.

## Quick start: toy example

`example/` contains a small, fully simulated dataset (400 clusters, six subclasses in three classes, two control tissues; no real samples) and a script that runs the complete pipeline on it:

```bash
bash example/run_example.sh            # outputs in example/output/
```

The script prints the class and subclass call, T1 − T2 margin and T1 score for each of the 12 test samples next to their simulated truth (`example/toy_data/test/truth.tsv`); all 12 are classified correctly at both levels. `example/make_toy_data.py` regenerates the data (fixed seed).

---

## Pipeline

```
cluster_samples.py (cfRRBS_clusters)
   ├─ reference arrays → prepMeth_atlas_refs.py   → class-level atlas + subclassifier atlases
   └─ test samples     → prepMeth_atlas_BT.py     → test matrix (clusters with ≥ 30× depth)
                         prepMeth_atlas_array.py  → test matrix from array samples (optional)
deconvolve_nnls.py (each atlas) → results_methAtlas.py --flat-regroup --hybrid → calls, evaluation, figures
```

| File | Description |
|---|---|
| `prepMeth_atlas_refs.py` | Build the class-level atlas and the subclassifier atlases from clustered reference samples |
| `prepMeth_atlas_BT.py` | Prepare clustered cf-RRBS test samples (coverage filter) |
| `prepMeth_atlas_array.py` | Prepare clustered array samples as test samples (probe-count filter) |
| `deconvolve_nnls.py` | NNLS deconvolution, optionally L2-penalised; methAtlas input/output format |
| `results_methAtlas.py` | Class and subclass calls, evaluation tables and figures |
| `cfRRBSclusters_v3_min30x_hg38.csv` / `_hg19.csv` | Cluster index: clusters covered ≥ 30× in all of 63 cf-RRBS samples (25,592 in hg38); requiring ≥ 3 array probes per cluster in step 2 leaves 13,044 autosomal clusters for the SturgeonV2 reference |
| `groupLists/groupList_sturgeonv2_flat.csv` | One class per SturgeonV2 subclass (columns of the class-level atlas) |
| `groupLists/groupList_sturgeonv2_hd128sf.csv` | SturgeonV2 subclass → class (Heidelberg v12.8 superfamily; 27 tumor classes, 9 control tissues) |
| `sampleList.tsv` | GEO sample list of the Capper et al. (2018) reference set (GSE90496), for users building a public reference |
| `example/` | Toy dataset and end-to-end example |

---

## Step 1 — Cluster samples

Run `cluster_samples.py` from cfRRBS_clusters separately for the reference arrays (`--array` or `--dat`) and for the cf-RRBS test samples (`--NGS`). Each run writes `samples_clustered.csv` (mean β per cluster; columns `<subclass>_<sample id>`) and `metadata_clusters.csv` (probe count per cluster for arrays, `<sample> count`; read depth for sequencing data, `<sample> depth`).

Reference column names must start with the SturgeonV2 label followed by the sample identifier (`_GSM…`, `_DNA…` or a Sentrix ID `_<10–12 digits>_R..C..`); the label is used to group samples into atlas columns.

## Step 2 — Reference atlases (`prepMeth_atlas_refs.py`)

```bash
python prepMeth_atlas_refs.py \
  --samples-file ref/samples_clustered.csv --metadata-file ref/metadata_clusters.csv \
  --groups-file groupLists/groupList_sturgeonv2_flat.csv \
  --subclassifier-groups-file groupLists/groupList_sturgeonv2_hd128sf.csv \
  --cluster-index-file cfRRBSclusters_v3_min30x_hg38.csv --output-dir atlases/ \
  --n-var 500 --n-hypo 0 --n-hyper 0 --l2-lambda 0 \
  --sub-n-var 1000 --sub-n-hypo 0 --sub-n-hyper 0 --sub-l2-lambda 0
```

Values are kept where at least three array probes fall in the cluster, and only clusters of the cluster index are used. Each atlas column is the median β per cluster over the reference samples of that subclass.

- **Class-level atlas** (`HBgroup-…_refs-methAtlas.csv`): one column per subclass and control tissue, restricted to the `--n-var` clusters with the largest variance across columns.
- **Subclassifier atlases** (`HBsubtype-…_refs-methAtlas_<CLASS>.csv`): one per class with at least two subclasses, with the `--sub-n-var` most variable clusters among the subclasses of that class, plus one merged control column (median over all control samples) added after feature selection to absorb non-tumor signal.
- `deconv_config.json` records the settings, including the L2 penalties for step 4.

The values above are those of the published model. `--n-hypo`/`--n-hyper` (extra most hypo-/hypermethylated clusters per column) and `--feature-selection dmr` are available but were not used.

## Step 3 — Test samples (`prepMeth_atlas_BT.py`)

```bash
python prepMeth_atlas_BT.py --sample-file test/samples_clustered.csv --metadata-file test/metadata_clusters.csv \
  --output-file test/samples_methAtlas.csv --coverage 30
```

Cluster values with a read depth below `--coverage` are set to missing. For array samples, use `prepMeth_atlas_array.py` instead.

## Step 4 — Deconvolution (`deconvolve_nnls.py`)

Run every atlas against the test matrix; the class-level output goes to `group/`, each subclassifier output to a folder named after its class (the suffix of the atlas file name):

```bash
for atlas in atlases/*refs-methAtlas*.csv; do
  label=$(basename "$atlas" .csv | sed 's/.*refs-methAtlas//; s/^_//'); label="${label:-group}"
  python deconvolve_nnls.py --atlas "$atlas" --out-dir predictions/$label --l2-lambda 0 test/samples_methAtlas.csv
done
```

For each sample, only clusters with a value in both the sample and the atlas are used; the non-negative coefficients are normalised to sum to 1. The input and output formats are those of methAtlas (Moss et al., *Nat Commun* 2018), so the reference implementation can be used as well.

## Step 5 — Calls and evaluation (`results_methAtlas.py`)

```bash
python results_methAtlas.py \
  --group-file predictions/group/samples_methAtlas_deconv_output.csv --flat-regroup --hybrid \
  --subtype-dir predictions/ --groups-file groupLists/groupList_sturgeonv2_hd128sf.csv \
  --output-dir predictions/
```

| Output | Description |
|---|---|
| `eval/predictions.tsv` | Per sample: top-3 tumor classes with fractions (T1–T3; control profiles excluded, no renormalization), T1 − T2 margin, subclassifier top-3, final subclass, summed control fraction and a `control_dominant` flag (controls exceed T1); with true labels: outcome (correct, 2nd, 3rd, false) |
| `eval/predictions.fractions.tsv` | All class-level fractions per sample |
| `eval/predictions.confusion*.tsv`, `eval/predictions.stats*.tsv` | Confusion matrices and per-class / per-subclass precision, recall and F1 |
| `eval/predictions.summary.txt` | Accuracy, margin AUC and data-derived thresholds |
| `eval/plots/`, `eval/plots/paper_figures/` | Figures (paper figures as 600 dpi TIFF) |

True labels are taken from the sample column names (`<subclass>_<sample id>`); without them, only the calls are reported. Further options: `--dilution-mode` (dilution series, truth from the undiluted sample), `--repro-mode --repro-key` (agreement between replicates), `--heidelberg-scores` with `--calibration-tier-map` (relation with Heidelberg calibration scores; expects the metadata layout of the original study), `--reference-counts` (reference samples per subclass in the coverage figure).

---

## Data availability

The SturgeonV2 reference cohort (9,950 arrays) is not distributed with this repository. The atlases can be rebuilt from any array reference whose sample labels follow the group lists, for example the public Capper et al. (2018) reference set listed in `sampleList.tsv` with a corresponding group list.

## License

MIT (see [`LICENSE`](../LICENSE)).
