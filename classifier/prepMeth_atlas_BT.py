"""Prepare test samples for deconvolution with methAtlas.

Applies per-cluster coverage filtering and adds a methAtlas-compatible CpG index
to the clustered sample output from cluster_samples.py.
"""
import argparse
from pathlib import Path

import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description="Prepare methAtlas reference files.")
    parser.add_argument("--sample-file", required=True, help="Path to the clustered samples CSV file")
    parser.add_argument("--metadata-file", required=True, help="Path to the metadata CSV file")
    parser.add_argument("--output-file", required=True, help="Path where the output methAtlas CSV should be written")
    parser.add_argument("--coverage", type=int, default=30, help="Minimum coverage threshold")
    return parser.parse_args()

args = parse_args()
sample_file = Path(args.sample_file).resolve()
metadata_file = Path(args.metadata_file).resolve()
output = Path(args.output_file).resolve()
coverage = args.coverage

output.parent.mkdir(parents=True, exist_ok=True)

print(f"Using sample file: {sample_file}")
print(f"Using metadata file: {metadata_file}")
print(f"Using output file: {output}")
print(f"Using coverage threshold: {coverage}")

samples_df = pd.read_csv(sample_file, index_col='clusterID')
samples_df.sort_index(inplace=True)
metadata_df = pd.read_csv(metadata_file, index_col='clusterID')
depth_df = metadata_df.filter(regex='depth')
depth_df.rename(columns=lambda x: x.rsplit(' depth', 1)[0], inplace=True)

cluster_amount = samples_df.notna().sum()
for sample in samples_df.columns:
    print(f"The amount of clusters in {sample}: {cluster_amount[sample]}")

samples_df = samples_df.where(depth_df[samples_df.columns] >= coverage)

for sample in samples_df.columns:
    remaining = samples_df[sample].notna().sum()
    print(f"The amount of clusters in {sample} with coverage lower than {coverage}: {cluster_amount[sample] - remaining}")
    print(f"The amount of remaining clusters in {sample}: {remaining}")

samples_df.dropna(how='all', inplace=True)

samples_df['CpGs'] = 'cg' + samples_df.index.astype(str)
samples_df.set_index("CpGs", inplace = True)

samples_df.to_csv(output)
