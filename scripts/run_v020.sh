#!/usr/bin/env bash
# Rerun every v0.2.0 result from a clean, committed tree.
#
# Usage (from the repository root):
#     scripts/run_v020.sh [LOG_DIR]
#
# Inputs that are not in git (see docs/DATASETS.md, models/gears/README.md):
#   - the Norman 2019 datasets in the download cache (scfmbench download ...);
#   - GEARS predictions per seed in data/gears/runs/seed{1,2,3}/
#     (predictions.h5ad, predicted_means.parquet, compute.json), written by
#     models/gears (GEARS is not retrained here: about 17 CPU hours per seed);
#   - the scGPT gene embeddings used by the linear_scgpt_* predictors
#     (models/scgpt, scfmbench_scgpt.embeddings).
#
# Runs, each into a new results/<dataset>/<UTC time>_<config hash>/ directory:
#   1. baselines on the GEARS split, fit on train (headline). They use a copy
#      of configs/norman2019-baselines.yaml whose only change is prepared_dir,
#      pointed at an empty cache, so that the recorded preparation CPU time
#      includes building the splits and the real-DE tables. prepared_dir is
#      not part of the config hash, so the copy has the committed config's
#      hash. The rebuilt split.json files are compared with data/prepared.
#   2. GEARS seeds 1-3 scored on their predicted means (same config);
#   3. scGPT-embedding linear models (fit on train);
#   4. sensitivity: baselines, GEARS and scGPT-embedding models with the
#      baselines fit on train + val;
#   5. the Ahlmann-Eltze double-perturbation protocol on the paper's data
#      copy (reproduction check of the published additive and no-change L2).
# Wall-clock and peak memory of each step: /usr/bin/time output in LOG_DIR.
set -euo pipefail

export UV_NO_CONFIG=1 UV_NATIVE_TLS=1

if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
	echo "Refusing to run: the working tree has uncommitted changes." >&2
	exit 1
fi

commit="$(git rev-parse --short HEAD)"
log_dir="${1:-data/logs/v020-${commit}}"
mkdir -p "${log_dir}"
echo "${commit}" >"${log_dir}/commit.txt"

case "$(uname)" in
Darwin) timer=(/usr/bin/time -l) ;;
*) timer=(/usr/bin/time -v) ;;
esac

step() {
	local name="$1"
	shift
	echo "$(date -u +%FT%TZ) ${name}" | tee -a "${log_dir}/steps.txt"
	"${timer[@]}" "$@" >"${log_dir}/${name}.out" 2>"${log_dir}/${name}.err"
}

gears_runs=data/gears/runs
evaluate_gears() {
	local config="$1" prefix="$2"
	for seed in 1 2 3; do
		step "${prefix}${seed}" uv run scfmbench evaluate --config "${config}" \
			--predictions "${gears_runs}/seed${seed}/predictions.h5ad" \
			--compute "${gears_runs}/seed${seed}/compute.json" \
			--means "${gears_runs}/seed${seed}/predicted_means.parquet" \
			--name gears
	done
}

# 1. Baselines (headline), with a fresh preparation cache.
fresh="data/prepared_fresh/${commit}"
if [[ -e "${fresh}" ]]; then
	echo "Refusing to reuse ${fresh}: the preparation cache must be empty." >&2
	exit 1
fi
fresh_config="${log_dir}/norman2019-baselines-freshprep.yaml"
sed "s#^prepared_dir: .*#prepared_dir: ${fresh}#" \
	configs/norman2019-baselines.yaml >"${fresh_config}"
step baselines uv run scfmbench run --config "${fresh_config}"
for split in "${fresh}"/norman2019/gears_simulation_seed*/split.json; do
	cmp "${split}" "data/prepared/${split#"${fresh}/"}"
done

# 2-3. GEARS and scGPT-embedding linear models (headline, fit on train).
evaluate_gears configs/norman2019-baselines.yaml gears
step scgpt uv run scfmbench run --config configs/norman2019-scgpt-embeddings.yaml

# 4. Sensitivity: baselines fit on train + val.
step baselines_tv uv run scfmbench run --config configs/norman2019-baselines-trainval.yaml
evaluate_gears configs/norman2019-baselines-trainval.yaml gears_tv
step scgpt_tv uv run scfmbench run \
	--config configs/norman2019-scgpt-embeddings-trainval.yaml

# 5. Ahlmann-Eltze protocol, paper's data copy (reproduction check).
step ae_paper_copy uv run scfmbench run --config configs/norman2019-ahlmann-eltze.yaml

echo "$(date -u +%FT%TZ) done" | tee -a "${log_dir}/steps.txt"
