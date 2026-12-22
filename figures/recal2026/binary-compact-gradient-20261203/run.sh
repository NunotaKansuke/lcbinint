set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$PWD/cache XDG_CACHE_HOME=$PWD/cache MPLCONFIGDIR=$PWD/cache/mpl
mkdir -p "$TMPDIR"
python provenance.py
pids=()
for profile in uniform linear; do
 for g in 0 1; do
  taskset -c "$((20+${#pids[@]}))" python measure.py "$profile" "$g" > "$profile-$g.log" 2>&1 &
  pids+=("$!")
 done
done
for pid in "${pids[@]}"; do wait "$pid"; done
python render.py
gs -q -dBATCH -dNOPAUSE -sDEVICE=pdfwrite -sOutputFile=binary-four-modes.pdf uniform_value_*.pdf uniform_gradient_*.pdf linear_value_*.pdf linear_gradient_*.pdf
