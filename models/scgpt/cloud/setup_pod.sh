#!/usr/bin/env bash
# Prepare a rented Linux GPU pod (RunPod PyTorch template, Ubuntu, CUDA 12.x
# driver) for the scGPT runner. Idempotent: safe to run again, e.g. after the
# pod was stopped and restarted.
#
# Usage:  bash setup_pod.sh [REF]
#   REF   git branch, tag or commit of sc-fm-bench to check out
#         (default: $REF, else main)
#
# Environment (defaults in common.sh): WORK_DIR (/workspace), REPO_DIR,
# REPO_URL, UV_VERSION.
#
# Steps: OS tools (git, curl, tmux) -> uv (pinned release, installed on the
# volume) -> clone/fetch the public repository at REF -> core environment
# (uv sync --locked) -> scGPT environment (uv sync --locked; on linux x86_64
# the locked PyPI torch 2.3.0 wheel is the CUDA 12.1 build and pulls the
# nvidia-*-cu12 runtime wheels, so no extra index is needed) -> check that
# torch sees the GPU and supports its architecture. flash-attn is not
# installed (the runner uses torch.nn.TransformerEncoder, as on the laptop).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The checkout below may rewrite these files while bash is reading them: run
# from a temporary copy.
if [[ -z "${SETUP_POD_COPY:-}" ]]; then
	copy_dir="$(mktemp -d)"
	cp "${SCRIPT_DIR}/setup_pod.sh" "${SCRIPT_DIR}/common.sh" "${copy_dir}/"
	SETUP_POD_COPY=1 exec bash "${copy_dir}/setup_pod.sh" "$@"
fi
# shellcheck source=SCRIPTDIR/common.sh
source "${SCRIPT_DIR}/common.sh"

ensure_os_tools() {
	local missing=()
	local tool
	for tool in git curl tmux; do
		command -v "${tool}" >/dev/null 2>&1 || missing+=("${tool}")
	done
	if ((${#missing[@]} == 0)); then
		return
	fi
	if [[ "$(id -u)" -ne 0 ]] || ! command -v apt-get >/dev/null 2>&1; then
		die "missing ${missing[*]}; install them (no root/apt-get here)"
	fi
	log "Installing ${missing[*]}"
	DEBIAN_FRONTEND=noninteractive apt-get update -qq
	DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${missing[@]}" >/dev/null
}

ensure_uv() {
	if command -v uv >/dev/null 2>&1 &&
		[[ "$(uv --version | cut -d' ' -f2)" == "${UV_VERSION}" ]]; then
		log "uv $(uv --version | cut -d' ' -f2) already installed"
		return
	fi
	log "Installing uv ${UV_VERSION} into ${UV_BIN_DIR}"
	mkdir -p "${UV_BIN_DIR}"
	curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" |
		env UV_INSTALL_DIR="${UV_BIN_DIR}" UV_NO_MODIFY_PATH=1 sh
	command -v uv >/dev/null 2>&1 || die "uv installation failed"
	uv --version
}

checkout() {
	local ref="$1"
	if [[ ! -d "${REPO_DIR}/.git" ]]; then
		log "Cloning ${REPO_URL} into ${REPO_DIR}"
		git clone --quiet "${REPO_URL}" "${REPO_DIR}"
	fi
	if ! git -C "${REPO_DIR}" diff --quiet HEAD --; then
		die "${REPO_DIR} has local changes; commit, stash or discard them first"
	fi
	log "Checking out ${ref}"
	git -C "${REPO_DIR}" fetch --quiet origin "${ref}"
	git -C "${REPO_DIR}" checkout --quiet --detach FETCH_HEAD
	log "sc-fm-bench at $(git -C "${REPO_DIR}" rev-parse HEAD)"
}

sync_envs() {
	[[ "$(uname -s)/$(uname -m)" == "Linux/x86_64" ]] ||
		die "the locked CUDA wheels are for Linux x86_64 only"
	log "Core environment (uv sync --locked)"
	(cd "${REPO_DIR}" && uv sync --locked)
	log "scGPT environment (uv sync --locked; ~3 GB of torch/CUDA wheels)"
	(cd "${REPO_DIR}/models/scgpt" && uv sync --locked)
}

verify_cuda() {
	command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found: no GPU?"
	nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
	log "Checking torch + CUDA in the scGPT environment"
	scgpt_uv python - <<'PY'
import math
import warnings

warnings.filterwarnings("ignore")

import scgpt  # noqa: F401  (imports the model code; flash-attn is optional)
import torch
import torch_geometric  # noqa: F401

assert torch.__version__.startswith("2.3.0"), torch.__version__
assert torch.version.cuda is not None, "CPU-only torch build installed"
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
major, minor = torch.cuda.get_device_capability(0)
arch = f"sm_{major}{minor}"
supported = torch.cuda.get_arch_list()
assert arch in supported, (
    f"{torch.cuda.get_device_name(0)} is {arch}; torch 2.3.0+cu121 supports "
    f"{supported}. Pick another GPU (e.g. RTX 4090, A100, L40S, H100)."
)
x = torch.randn(256, 256, device="cuda")
with torch.autocast(device_type="cuda"):
    y = (x @ x).float().sum().item()
assert math.isfinite(y), "CUDA AMP matmul is not finite"
print(
    f"torch {torch.__version__} CUDA {torch.version.cuda} "
    f"cuDNN {torch.backends.cudnn.version()} | {torch.cuda.get_device_name(0)} "
    f"({arch}, {torch.cuda.get_device_properties(0).total_memory / 1024**3:.0f} GB)"
)
PY
}

main() {
	local ref="${1:-${REF:-main}}"
	mkdir -p "${WORK_DIR}"
	ensure_os_tools
	ensure_uv
	checkout "${ref}"
	sync_envs
	verify_cuda
	log "Setup done. Next: bash ${REPO_DIR}/models/scgpt/cloud/fetch_inputs.sh"
}

main "$@"
