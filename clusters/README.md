# cfRRBS_clusters

CpG cluster definitions for cfRRBS methylation profiling, and a script to aggregate sample methylation values per cluster.

## Installation

```bash
pip install -r requirements.txt
```

pybedtools requires the BEDTools binaries on `PATH` (tested with BEDTools 2.31 and pybedtools 0.10.0). The clustered output is the input of [`classifier/`](../classifier), which contains a toy example of the full classification pipeline.

## Contents

| File | Description |
|---|---|
| `cfRRBSclusters_v3_hg38.csv` | Cluster definitions — GRCh38 coordinates |
| `cfRRBSclusters_v3_hg19.csv` | Cluster definitions — GRCh37/hg19 coordinates |
| `cluster_samples.py` | Assign sample CpGs to clusters and export a beta matrix |

---

## Cluster files

Each file contains 209,418 annotated CpG clusters derived from consistently covered regions across cfRRBS samples. Columns:

| Column | Description |
|---|---|
| `chr` | Chromosome |
| `start` / `stop` | Cluster coordinates (0-based half-open) |
| `strand` | Strand |
| `annotation` | Nearest TSS, transcript, gene name, or IGR with distance |
| `cluster type` | `island` (≥200 bp), `shore` (≤2 kb from island), or `shelf` (>2 kb) |
| `clusterID` | Integer cluster identifier (sorted by chr → start) |

Clusters with `clusterID > 203,097` map to sex chromosomes, mitochondrial DNA, or unplaced contigs; exclude them if only autosomal clusters are needed.

When sorted by `clusterID` the rows follow chromosome order (1–22, X, Y, MT, contigs) then by start position within each chromosome.

---

## cluster_samples.py

Reads methylation sample files, intersects CpG positions with the cluster BED, and outputs a per-cluster mean-beta matrix.

### Usage

```bash
python cluster_samples.py \
  --input <dir/> [<dir2/> ...] \
  --clusterfile cfRRBSclusters_v3_hg38.csv \
  --output <out_dir/> \
  (--NGS | --array | --dat) \
  [--manifest <manifest.tsv> [<manifest2.tsv>]] \
  [--metadata <metadata.tsv>] \
  [--metadata-id-col sample_id] \
  [--label-col subtype]
```

### Input format flags

**`--NGS`** — Bismark coverage files (`.cov` / `.cov.gz`).  
Expected columns (no header): `chr`, `start`, `stop`, `beta_pct`, `meth`, `unmeth`.

**`--array`** — Illumina array beta files (`.txt`).  
Requires `--manifest` pointing to the Infinium 450k manifest CSV (header on row 8). Tested with the HumanMethylation450 v1.2 manifest; other array manifests have not been validated.

**`--dat`** — Binary float16 probe files (`.dat` / `.dat.gz`) or probe-value text files (`.txt.gz`).  
Requires `--manifest` pointing to a TSV with columns `chrom`, `start`, `end`, `probe_id`.  
Multiple manifests can be supplied if samples from different array versions are mixed; the script matches each file to the manifest with the best probe overlap.  
Requires `--metadata`.

### `--metadata`

A TSV or CSV mapping sample file stem to its class label. Required for `--dat`; optional for `--NGS` (if omitted, the label is derived from the filename).

```
sample_id    subtype
SAMPLE001    GBM_RTK_I
SAMPLE002    HGAP
```

Use `--metadata-id-col` and `--label-col` to change the column names (defaults: `sample_id`, `subtype`).

### Outputs

Two files are written to the directory specified by `--output`:

- **`samples_clustered.csv`** — rows = clusters, columns = samples; values are mean beta per cluster.
- **`metadata_clusters.csv`** — same shape; values are per-cluster CpG count (and read depth for `--NGS`).

### Parallelisation

The script uses `multiprocessing.Pool`. On a SLURM cluster it reads `SLURM_CPUS_PER_TASK`; locally it uses all available cores.

---

## License

MIT (see [`LICENSE`](../LICENSE)).
