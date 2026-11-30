#!/usr/bin/env bash
# End-to-end run of the classifier on the fictional toy dataset (example/toy_data, made by make_toy_data.py).
# Same steps and options as the published model (class-level atlas of all subclasses with fractions summed per class,
# subclassifiers for classes with several subclasses, variance-based feature selection only, no L2 penalty); only the
# atlas sizes are scaled down to the 400 toy clusters (published model: --n-var 500 --sub-n-var 1000).
#
# Usage: bash example/run_example.sh [output_dir]      (default: example/output)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; TOOL="$(dirname "$HERE")"; D="$HERE/toy_data"
OUT="${1:-$HERE/output}"; PY="${PYTHON:-python}"
mkdir -p "$OUT"

echo "1/4  reference atlases"
"$PY" "$TOOL/prepMeth_atlas_refs.py" \
  --samples-file "$D/reference/samples_clustered.csv" --metadata-file "$D/reference/metadata_clusters.csv" \
  --groups-file "$D/groupList_toy_flat.csv" --subclassifier-groups-file "$D/groupList_toy_classes.csv" \
  --cluster-index-file "$D/cluster_index.csv" --output-dir "$OUT/atlases" \
  --n-var 200 --n-hypo 0 --n-hyper 0 --sub-n-var 150 --sub-n-hypo 0 --sub-n-hyper 0 --l2-lambda 0 > "$OUT/atlases.log"

echo "2/4  test samples (clusters with >= 30x depth)"
"$PY" "$TOOL/prepMeth_atlas_BT.py" --sample-file "$D/test/samples_clustered.csv" \
  --metadata-file "$D/test/metadata_clusters.csv" --output-file "$OUT/test/samples_methAtlas.csv" --coverage 30 > "$OUT/test.log"

echo "3/4  NNLS deconvolution"
for atlas in "$OUT"/atlases/*refs-methAtlas*.csv; do
  label=$(basename "$atlas" .csv | sed 's/.*refs-methAtlas//; s/^_//'); label="${label:-group}"
  "$PY" "$TOOL/deconvolve_nnls.py" --atlas "$atlas" --out-dir "$OUT/predictions/$label" --l2-lambda 0 \
    "$OUT/test/samples_methAtlas.csv" 2> /dev/null
done

echo "4/4  class and subclass calls"
"$PY" "$TOOL/results_methAtlas.py" \
  --group-file "$OUT/predictions/group/samples_methAtlas_deconv_output.csv" --flat-regroup --hybrid \
  --subtype-dir "$OUT/predictions" --groups-file "$D/groupList_toy_classes.csv" \
  --output-dir "$OUT/predictions" > "$OUT/results.log" 2>&1

"$PY" - "$OUT/predictions/eval/predictions.tsv" "$D/test/truth.tsv" <<'EOF'
import sys, pandas as pd
p = pd.read_csv(sys.argv[1], sep="\t").set_index("sample_id"); t = pd.read_csv(sys.argv[2], sep="\t").set_index("sample_id")
p = p.join(t)
cols = ["true_class", "s1_T1_class", "s1_prediction_margin", "true_subclass", "final_label", "tumor_fraction", "s1_T1_fraction"]
print(p[cols].round(2).to_string())
print(f"\nclass correct {(p.s1_T1_class == p.true_class).sum()}/{len(p)}, subclass correct {(p.final_label == p.true_subclass).sum()}/{len(p)}")
EOF
echo "outputs: $OUT/predictions/eval/"
