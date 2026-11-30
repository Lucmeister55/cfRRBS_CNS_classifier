"""
cluster_samples.py — assign CpGs from methylation sample files to cfRRBS clusters.

Supported input formats:
  --NGS    Bismark coverage files (.cov / .cov.gz)
  --array  Illumina array beta files (.txt)
  --dat    Binary float16 probe files (.dat / .dat.gz) or probe-value text files (.txt.gz)

The script intersects each sample's CpG positions with the supplied cluster BED file
and computes the mean beta value per cluster. All samples are processed in parallel
and merged into a single output matrix.
"""
import glob
import gzip
import os
import sys
import time
import datetime
import multiprocessing
import argparse

import numpy as np
import pandas as pd
import pybedtools
from pybedtools import BedTool
pybedtools.cleanup()


def _ts():
    return datetime.datetime.now().strftime('%H:%M:%S')


def _log(msg):
    print(f'[{_ts()}] {msg}', flush=True)


# ── CPU count (respects SLURM allocation) ─────────────────────────────────────
cpuCount = int(os.environ.get('SLURM_CPUS_PER_TASK', multiprocessing.cpu_count()))

# ── Argument parsing ───────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--input', '-i', nargs='+', help='path(s) to sample files')
parser.add_argument('--clusterfile', '-c', help='path to cluster file')
parser.add_argument('--manifest', '-m', nargs='+',
                    help='path(s) to manifest file(s); in --dat mode multiple manifests '
                         'are matched to files by probe count (dat/dat.gz) or probe-ID overlap (txt.gz)')
parser.add_argument('--output', '-o', help='output directory')
parser.add_argument('--NGS', action='store_true',
                    help='input files are Bismark coverage files (.cov / .cov.gz)')
parser.add_argument('--array', action='store_true',
                    help='input files are Illumina array beta files (.txt)')
parser.add_argument('--dat', action='store_true',
                    help='input files are binary .dat/.dat.gz array files or .txt.gz probe-value files')
parser.add_argument('--metadata',
                    help='TSV/CSV mapping sample ID to label; required for --dat, optional for --NGS')
parser.add_argument('--metadata-id-col', default='sample_id',
                    help='column in metadata file containing the sample ID')
parser.add_argument('--label-col', default='subtype',
                    help='column in metadata file containing the label')
args = parser.parse_args()
NGS   = args.NGS
array = args.array
dat   = args.dat

# ── Collect input files ────────────────────────────────────────────────────────
inputs = args.input
if array:
    samples = [f for d in inputs for f in glob.glob(d + '*.txt')]
elif NGS:
    samples = [f for d in inputs for f in glob.glob(d + '*.cov') + glob.glob(d + '*.cov.gz')]
elif dat:
    samples = [f for d in inputs for f in glob.glob(d + '*.dat.gz') + glob.glob(d + '*.dat')
                                       + glob.glob(d + '*.txt.gz')]
else:
    sys.exit("Specify input format: --NGS, --array, or --dat")

manifests = args.manifest or []
manifest  = manifests[0] if len(manifests) == 1 else None

clusterfile = args.clusterfile

# ── Optional label lookup (required for --dat) ────────────────────────────────
label_lookup = {}
if args.metadata:
    _sep = '\t' if args.metadata.endswith(('.tsv', '.txt')) else ','
    _meta = pd.read_csv(args.metadata, sep=_sep, dtype=str)
    label_lookup = _meta.set_index(args.metadata_id_col)[args.label_col].to_dict()

# ── Output paths ───────────────────────────────────────────────────────────────
output          = args.output
sample_output   = os.path.join(output, "samples_clustered.csv")
metadata_output = os.path.join(output, "metadata_clusters.csv")

# ── Mode-specific setup ────────────────────────────────────────────────────────
if array:
    _log("array mode")
    array450k = pd.read_csv(manifest, dtype={"CHR": str}, header=7,
                             usecols=(0, 10, 11, 12), index_col="IlmnID", low_memory=False)
    array450k = array450k.dropna()
    array450k[['MAPINFO', 'Genome_Build']] = array450k[['MAPINFO', 'Genome_Build']].astype(int)
    array450k = array450k[array450k['Genome_Build'] == 37].drop(['Genome_Build'], axis=1)
    array450k[['CHR', 'MAPINFO']] = array450k[['CHR', 'MAPINFO']].astype(str)
    array450k.index.name = None

elif NGS:
    _log("NGS mode")

elif dat:
    _log("dat mode")
    if not args.metadata:
        sys.exit("--metadata is required for --dat mode")

    def _load_manifest(path):
        """Load probe-position TSV (chrom, start, end, probe_id as index)."""
        return pd.read_csv(path, sep='\t',
                           dtype={'chrom': str, 'start': int, 'end': int, 'probe_id': str},
                           index_col='probe_id')

    def _build_ptc_arr(pos_df, probe_order, clusters_BEDfile_local):
        """Return a probe-to-cluster index array aligned to probe_order."""
        po_set = set(probe_order)
        ppos   = pos_df[pos_df.index.isin(po_set)].copy()
        probes_bed = BedTool.from_dataframe(
            ppos.reset_index()[['chrom', 'start', 'end', 'probe_id']]).sort()
        isect = clusters_BEDfile_local.intersect(probes_bed, sorted=True, wa=True, wb=True)
        isect_df = isect.to_dataframe(
            disable_auto_names=True, header=None,
            names=['chr', 'c_start', 'c_end', 'clusterID',
                   'p_chr', 'p_start', 'p_end', 'probe_id'])
        ptc = isect_df.drop_duplicates('probe_id').set_index('probe_id')['clusterID']
        arr = np.array([ptc.get(p, -1) for p in probe_order])
        _log(f"  {(arr >= 0).sum()} of {len(probe_order)} probes assigned to a cluster")
        return arr

    # Collect all probe_order*.txt files from input directories
    probe_orders = {}
    for d in inputs:
        for po_file in sorted(glob.glob(os.path.join(d, 'probe_order*.txt'))):
            with open(po_file) as _f:
                po = [l.strip() for l in _f if l.strip()]
            n = len(po)
            if n not in probe_orders:
                probe_orders[n] = po
                _log(f"Probe order: {po_file} ({n} probes)")
    if not probe_orders:
        sys.exit("No probe_order*.txt found in any input directory")

    if len(manifests) == 1:
        n_probes    = list(probe_orders.keys())[0]
        probe_order = list(probe_orders.values())[0]
        pos_df      = _load_manifest(manifests[0])
        pos_df      = pos_df[pos_df.index.isin(set(probe_order))]
        dat_mappings = None
    else:
        dat_mappings   = {}
        txt_manifest_dfs = []
        for mf in manifests:
            pos_mf       = _load_manifest(mf)
            probe_id_set = set(pos_mf.index)
            best_n = max(probe_orders.keys(),
                         key=lambda n: len(probe_orders[n]) and
                             sum(1 for p in probe_orders[n][:500] if p in probe_id_set))
            po = probe_orders[best_n]
            _log(f"Manifest '{mf}' matched to probe_order of {best_n} probes")
            dat_mappings[best_n] = (po, pos_mf)
            txt_manifest_dfs.append((pos_mf, probe_id_set))
        n_probes, probe_order = next(iter(probe_orders.items()))
        pos_df = list(dat_mappings.values())[0][1]

# ── Load cluster BED ───────────────────────────────────────────────────────────
clusters_df = pd.read_csv(clusterfile, header=0, sep='\t',
                           usecols=['chr', 'start', 'stop', 'clusterID'], low_memory=False)

# Normalise chromosome naming convention to match sample files
if dat and len(pos_df) > 0:
    _ref_chr = str(pos_df['chrom'].iloc[0])
elif samples:
    _ref_chr = str(pd.read_csv(samples[0], sep="\t", header=None, nrows=1, usecols=[0]).iloc[0, 0])
else:
    _ref_chr = None

if _ref_chr is not None:
    _cluster_chr = str(clusters_df['chr'].iloc[0])
    if _ref_chr.startswith("chr") and not _cluster_chr.startswith("chr"):
        clusters_df['chr'] = 'chr' + clusters_df['chr'].astype(str)
    elif not _ref_chr.startswith("chr") and _cluster_chr.startswith("chr"):
        clusters_df['chr'] = clusters_df['chr'].str.replace(r'^chr', '', regex=True)

clusters_BEDfile = BedTool.from_dataframe(clusters_df).sort()

# ── NGS: build per-chromosome searchsorted lookup (avoids per-sample BEDtools calls) ──
if NGS:
    ngs_chrom_lookup = {}
    for _chrom, _grp in clusters_df.groupby('chr'):
        _grp_s    = _grp.sort_values('start').reset_index(drop=True)
        _is_zero  = (_grp_s['start'] == _grp_s['stop']).values
        _eff_start = _grp_s['start'].values.copy(); _eff_start[_is_zero] -= 1
        _eff_stop  = _grp_s['stop'].values.copy();  _eff_stop[_is_zero]  += 1
        ngs_chrom_lookup[_chrom] = (_eff_start, _eff_stop, _grp_s['clusterID'].values)
    _log(f"NGS lookup built for {len(ngs_chrom_lookup)} chromosomes")

# ── dat: compute probe→cluster mapping (once, before parallel workers) ────────
if dat:
    _log("Computing probe-to-cluster mapping(s) ...")
    if dat_mappings is None:
        probe_to_cluster_arr = _build_ptc_arr(pos_df, probe_order, clusters_BEDfile)
    else:
        for _n, (_po, _pos) in list(dat_mappings.items()):
            dat_mappings[_n] = _build_ptc_arr(_pos, _po, clusters_BEDfile)
        txt_manifest_df = max(txt_manifest_dfs, key=lambda t: len(t[0]))[0]


# ── Per-sample clustering function (called in parallel) ───────────────────────
def cluster_samples(file):
    file_name = os.path.basename(file)
    for _ext in ('.dat.gz', '.txt.gz', '.dat', '.txt', '.cov.gz', '.cov'):
        if file_name.endswith(_ext):
            file_name = file_name[:-len(_ext)]
            break

    if array:
        name  = file_name.split('.')[0]
        ID    = file_name.split('.')[4]
        label = ID.replace('TCGA', name)
        sample_df = pd.read_csv(file, sep="\t",
                                usecols=['Composite Element REF', 'Beta_value'],
                                index_col=0, low_memory=False)
        sample_df = pd.merge(array450k, sample_df, how="inner",
                             left_index=True, right_index=True)
        sample_df.dropna(inplace=True)
        sample_df["MAPINFO_Stop"] = sample_df["MAPINFO"]
        sample_df = sample_df[["CHR", "MAPINFO", "MAPINFO_Stop", "Beta_value"]]
        sample_df.sort_values(by=["CHR", "MAPINFO"], inplace=True)

    elif NGS:
        if label_lookup:
            subtype = label_lookup.get(file_name)
            if subtype is None:
                _log(f'[skip] {file_name}: not in metadata')
                return
            label = f'{subtype}_{file_name}'
        else:
            label = file_name.split('_')[0]
        _log(f'start  {file_name}')
        sample_df = pd.read_csv(file, sep="\t", header=None,
                                names=['chr', 'start', 'stop', 'beta_value', 'meth', 'unmeth'],
                                low_memory=False)
        sample_df['beta_value'] = sample_df['beta_value'] / 100

    elif dat:
        _lookup_name = file_name
        for _sfx in ('_betas_with_purity', '_betas'):
            if _lookup_name.endswith(_sfx):
                _lookup_name = _lookup_name[:-len(_sfx)]
                break
        subtype = label_lookup.get(_lookup_name) or label_lookup.get(file_name)
        if subtype is None:
            _log(f'[skip] {file_name}: not in metadata')
            return
        label = f'{subtype}_{file_name}'

        if file.endswith('.txt.gz'):
            sample_df = pd.read_csv(file, index_col=0)
            sample_df.columns = ['beta_value']
            sample_df.index.name = 'probe_id'
            _mdf   = txt_manifest_df if dat_mappings is not None else pos_df
            joined = sample_df.join(_mdf, how='inner').dropna(subset=['beta_value'])
            if joined.empty:
                _log(f'[warn] {file_name}: no probe overlap with manifest, skipping')
                return
            probes_bed = BedTool.from_dataframe(
                joined.reset_index()[['chrom', 'start', 'end', 'probe_id']]).sort()
            isect = clusters_BEDfile.intersect(probes_bed, sorted=True, wa=True, wb=True)
            isect_df = isect.to_dataframe(
                disable_auto_names=True, header=None,
                names=['chr', 'c_start', 'c_end', 'clusterID',
                       'p_chr', 'p_start', 'p_end', 'probe_id'])
            if isect_df.empty:
                _log(f'[warn] {file_name}: no cluster intersections, skipping')
                return
            probe_beta = joined['beta_value'].to_dict()
            isect_df['beta'] = isect_df['probe_id'].map(probe_beta)
            agg = isect_df.groupby('clusterID').agg(
                beta=('beta', 'mean'), count=('beta', 'count')).reset_index()
            _log(f'{file_name}: {len(agg)} clusters')
            return pd.DataFrame({
                'clusterID':      agg['clusterID'],
                label:            agg['beta'].astype(float),
                label + ' count': agg['count'],
            })

        # binary .dat / .dat.gz
        if file.endswith('.dat.gz'):
            with gzip.open(file, 'rb') as fh:
                arr = np.frombuffer(fh.read(), dtype=np.float16).astype(np.float32)
        else:
            arr = np.fromfile(file, dtype=np.float16).astype(np.float32)

        file_n = len(arr)
        if dat_mappings is not None:
            if file_n not in dat_mappings:
                _log(f'[warn] {file_name}: no manifest for {file_n} probes '
                     f'(known: {list(dat_mappings.keys())}), skipping')
                return
            _po, _ptc_arr = probe_orders[file_n], dat_mappings[file_n]
        else:
            if file_n != n_probes:
                _log(f'[warn] {file_name}: expected {n_probes} probes, got {file_n}, skipping')
                return
            _po, _ptc_arr = probe_order, probe_to_cluster_arr

        valid        = (_ptc_arr >= 0) & ~np.isnan(arr)
        cids         = _ptc_arr[valid]
        betas        = arr[valid].astype(np.float64)
        unique_cids, inverse = np.unique(cids, return_inverse=True)
        counts = np.bincount(inverse)
        means  = np.bincount(inverse, weights=betas) / counts
        _log(f'{file_name}: {len(unique_cids)} clusters')
        clusteredSample_df = pd.DataFrame({
            'clusterID':      unique_cids,
            label:            means,
            label + ' count': counts,
        })
        clusteredSample_df[label] = clusteredSample_df[label].astype(float)
        return clusteredSample_df

    _log(f'read   {file_name}: {len(sample_df):,} CpGs')
    _t0 = time.time()

    if NGS:
        pieces = []
        for _chrom, _grp in sample_df.groupby('chr'):
            if _chrom not in ngs_chrom_lookup:
                continue
            _c_starts, _c_stops, _c_ids = ngs_chrom_lookup[_chrom]
            _pos     = _grp['start'].values
            _betas   = _grp['beta_value'].values
            _meths   = _grp['meth'].values
            _unmeths = _grp['unmeth'].values
            _idx     = np.searchsorted(_c_starts, _pos, side='right') - 1
            _primary = (_idx >= 0) & (_pos <= _c_stops[np.maximum(_idx, 0)])
            _prev    = _idx - 1
            _also_prev = _primary & (_prev >= 0) & (_pos <= _c_stops[np.maximum(_prev, 0)])
            _all_cid  = np.concatenate([_c_ids[_idx[_primary]],  _c_ids[_prev[_also_prev]]])
            _all_beta = np.concatenate([_betas[_primary],         _betas[_also_prev]])
            _all_meth = np.concatenate([_meths[_primary],         _meths[_also_prev]])
            _all_un   = np.concatenate([_unmeths[_primary],       _unmeths[_also_prev]])
            if len(_all_cid):
                pieces.append(pd.DataFrame({
                    'clusterID': _all_cid, 'beta': _all_beta,
                    'meth': _all_meth, 'unmeth': _all_un,
                }))
        if not pieces:
            _log(f'done   {file_name}: 0 clusters (no intersections)')
            return
        combined = pd.concat(pieces, ignore_index=True)
        agg = combined.groupby('clusterID').agg(
            beta  =('beta',   'mean'),
            count =('beta',   'count'),
            meth  =('meth',   'sum'),
            unmeth=('unmeth', 'sum'),
        ).reset_index()
        agg['depth'] = agg['meth'] + agg['unmeth']
        clusteredSample_df = pd.DataFrame({
            'clusterID':      agg['clusterID'],
            label:            agg['beta'].astype(float),
            label + ' count': agg['count'],
            label + ' depth': agg['depth'].astype(float),
        })
        _log(f'done   {file_name}: {len(clusteredSample_df):,} clusters  ({time.time()-_t0:.0f}s)')
        return clusteredSample_df

    # array mode: BEDtools intersection
    sample_BEDfile = BedTool.from_dataframe(sample_df).sort()
    sample_clusters_intersect = clusters_BEDfile.intersect(
        sample_BEDfile, sorted=True, wa=True, wb=True
    ).groupby(g=[4], c=[8], o=['mean', 'count'])
    clusteredSample_df = sample_clusters_intersect.to_dataframe(
        disable_auto_names=True, header=None,
        names=['clusterID', label, label + ' count'])
    _log(f'done   {file_name}: {len(clusteredSample_df):,} clusters  ({time.time()-_t0:.0f}s)')
    clusteredSample_df[label] = clusteredSample_df[label].astype(float)
    return clusteredSample_df


# ── Parallel dispatch ──────────────────────────────────────────────────────────
_log(f'Dispatching {len(samples)} samples across {cpuCount} workers ...')
_t_pool = time.time()
pool    = multiprocessing.Pool(cpuCount)
results = pool.map(cluster_samples, samples)
pool.close(); pool.join()
file_list = [r for r in results if r is not None]
_log(f'All workers done: {len(file_list)}/{len(samples)} samples  '
     f'({(time.time()-_t_pool)/60:.1f} min)')

# ── Merge results into output matrices ────────────────────────────────────────
_log(f'Building output matrices from {len(file_list)} result DataFrames ...')

all_ids    = np.sort(np.unique(np.concatenate([df['clusterID'].values for df in file_list])))
n_clusters = len(all_ids)

_first       = file_list[0]
_label0      = next(c for c in _first.columns
                    if c != 'clusterID' and ' count' not in c and ' depth' not in c)
_meta_suffixes = [c[len(_label0):] for c in _first.columns
                  if c != 'clusterID' and c != _label0]

n_samples = len(file_list)
beta_arr  = np.full((n_clusters, n_samples), np.nan, dtype=np.float64)
meta_arrs = {suf: np.zeros((n_clusters, n_samples), dtype=np.float64)
             for suf in _meta_suffixes}
labels = []

for i, df in enumerate(file_list):
    label = next(c for c in df.columns
                 if c != 'clusterID' and ' count' not in c and ' depth' not in c)
    labels.append(label)
    row_idx = np.searchsorted(all_ids, df['clusterID'].values)
    beta_arr[row_idx, i] = df[label].values
    for suf in _meta_suffixes:
        meta_arrs[suf][row_idx, i] = df[label + suf].values

_log(f'Total clusters: {n_clusters}')

_log(f'Writing metadata → {metadata_output}')
meta_cols = [l + suf for suf in _meta_suffixes for l in labels]
meta_data = np.hstack([meta_arrs[suf] for suf in _meta_suffixes])
metadata_df = pd.DataFrame(meta_data, index=all_ids, columns=meta_cols)
metadata_df.index.name = 'clusterID'
metadata_df.to_csv(metadata_output)

_log(f'Writing samples → {sample_output}')
samples_df = pd.DataFrame(beta_arr, index=all_ids, columns=labels)
samples_df.index.name = 'clusterID'
samples_df.to_csv(sample_output)
_log('Done.')
