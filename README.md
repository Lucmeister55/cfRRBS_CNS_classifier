# cf-RRBS CNS tumor classifier

Code accompanying *cf-RRBS for probe-independent methylation profiling and classification of paraffin-embedded CNS tumors* (Dedeurwaerdere, De Wilde, Visser et al., in preparation).

The classifier assigns CNS tumors to methylation classes and subclasses from cell-free reduced representation bisulfite sequencing (cf-RRBS) data. Array-derived reference profiles are summarized onto cf-RRBS-compatible CpG clusters, and each sample is deconvolved against these reference atlases by non-negative least squares (NNLS): a class-level atlas of all subclasses (fractions summed per class), followed by a class-specific subclassifier.

## Contents

| Folder | Contents |
|---|---|
| [`clusters/`](clusters) | CpG cluster definitions (GRCh38 and GRCh37) and `cluster_samples.py`, which aggregates methylation data (cf-RRBS coverage files or array β values) per cluster |
| [`classifier/`](classifier) | Reference atlas construction, test-sample preparation, NNLS deconvolution, class and subclass calls and evaluation, and a simulated toy dataset with an end-to-end example |

Each folder has its own README with the options of every script.

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.9.19 (classifier) and Python 3.11 (cluster aggregation). `clusters/cluster_samples.py` also needs the BEDTools binaries on `PATH` (tested 2.31).

## Quick start

```bash
bash classifier/example/run_example.sh /tmp/cfrrbs_toy_output
```

Runs the complete workflow on a small simulated dataset (no real samples) and prints the calls next to the simulated truth; all 12 test samples are classified correctly at class and subclass level.

## Workflow

1. `clusters/cluster_samples.py`: aggregate reference arrays and cf-RRBS samples onto the CpG clusters.
2. `classifier/prepMeth_atlas_refs.py`: build the class-level atlas and the subclassifier atlases (median β per cluster and subclass, most variable clusters).
3. `classifier/prepMeth_atlas_BT.py`: prepare the cf-RRBS test matrix (clusters covered by at least 30 reads per sample).
4. `classifier/deconvolve_nnls.py`: NNLS deconvolution of each sample against each atlas.
5. `classifier/results_methAtlas.py --flat-regroup --hybrid`: class and subclass calls, T1 − T2 margin and, with true labels, evaluation.

Settings of the published model: class-level atlas of the 500 most variable clusters, subclassifiers of the 1,000 most variable clusters, no L2 penalty, classes as in `classifier/groupLists/groupList_sturgeonv2_hd128sf.csv`.

## Data

The SturgeonV2 reference cohort (9,950 arrays) is not distributed here; part of it is the publicly available reference set of Capper et al. (2018; GEO GSE90496, listed in `classifier/sampleList.tsv`), from which atlases can be rebuilt. The cf-RRBS and EPIC data of the study cohort cannot be shared.

## Citation

If you use this code, please cite the paper (reference to follow) and the archived version of this repository: Zenodo, https://doi.org/10.5281/zenodo.XXXXXXX.

## License

MIT (see [`LICENSE`](LICENSE)).
