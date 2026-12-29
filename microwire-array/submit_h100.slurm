#!/bin/bash
#SBATCH --job-name=warpx_nanowire
#SBATCH --account=acc-c-fiz-26-004
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=microwire-array/runs/%x_%j.out
#SBATCH --error=microwire-array/runs/%x_%j.err

# Usage:
#   export WARPX_BUILD_DIR=/path/to/WarpX/build   # or set WARPX_BIN directly
#   sbatch microwire-array/submit_h100.slurm                                     # 2D nanowire
#   sbatch --export=ALL,DIM=2d,TARGET=foil microwire-array/submit_h100.slurm     # 2D flat foil
#   sbatch --export=ALL,DIM=3d,TARGET=nanowire microwire-array/submit_h100.slurm # quasi-2D3V
#   sbatch --export=ALL,DIM=2d,EXTRA_ARGS="my_constants.s_wire=5.0*lambda0" microwire-array/submit_h100.slurm

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
BASE_DIR="${REPO_ROOT}/microwire-array"
DIM="${DIM:-2d}"
TARGET="${TARGET:-nanowire}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
CUDA_MODULE="${CUDA_MODULE:-cuda/13.5.1}"
MPI_MODULE="${MPI_MODULE:-mpi/openmpi/5.0.11}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

case "${DIM}" in
    2d)
        LINE_DIAG="diag_ez_xt"
        FWD_ARGS="elec_spec_fwd.path=diags/reducedfiles/"
        case "${TARGET}" in
            nanowire) INPUT_FILE="${BASE_DIR}/inputs_nanowire_2d" ;;
            foil)     INPUT_FILE="${BASE_DIR}/inputs_flat_foil_2d" ;;
            *) echo "ERROR: TARGET must be 'nanowire' or 'foil'" >&2; exit 1 ;;
        esac
        ;;
    3d)
        LINE_DIAG="diag_ey_xt"
        FWD_ARGS=""
        case "${TARGET}" in
            nanowire) INPUT_FILE="${BASE_DIR}/inputs_nanowire_q2d" ;;
            foil)     INPUT_FILE="${BASE_DIR}/inputs_flat_foil_control" ;;
            *) echo "ERROR: TARGET must be 'nanowire' or 'foil'" >&2; exit 1 ;;
        esac
        ;;
    *)
        echo "ERROR: DIM must be '2d' or '3d' (got '${DIM}')" >&2
        exit 1
        ;;
esac

if [[ -n "${WARPX_BIN:-}" ]]; then
    RESOLVED_BIN="${WARPX_BIN}"
elif [[ -n "${WARPX_BUILD_DIR:-}" ]]; then
    RESOLVED_BIN="${WARPX_BUILD_DIR}/bin/warpx.${DIM}"
elif command -v "warpx.${DIM}" >/dev/null 2>&1; then
    RESOLVED_BIN="$(command -v "warpx.${DIM}")"
else
    echo "ERROR: Could not locate warpx.${DIM}." >&2
    echo "Set WARPX_BUILD_DIR=/path/to/WarpX/build, WARPX_BIN=/path/to/warpx.${DIM}, or add it to PATH." >&2
    exit 1
fi

if [[ ! -x "${RESOLVED_BIN}" ]]; then
    echo "ERROR: WarpX binary not executable: ${RESOLVED_BIN}" >&2
    exit 1
fi

RUN_DIR="${BASE_DIR}/runs/${DIM}_${TARGET}_${SLURM_JOB_ID:-local}"
mkdir -p "${RUN_DIR}"

if command -v module >/dev/null 2>&1; then
    [[ -n "${CUDA_MODULE}" ]] && module load "${CUDA_MODULE}"
    [[ -n "${MPI_MODULE}" ]] && module load "${MPI_MODULE}"
fi

echo "=== WarpX H100 Job ==="
echo "Job ID:     ${SLURM_JOB_ID:-local}"
echo "Node:       $(hostname)"
echo "GPU(s):     ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Binary:     ${RESOLVED_BIN}"
echo "Dim/Target: ${DIM} / ${TARGET}"
echo "Input:      ${INPUT_FILE}"
echo "Run dir:    ${RUN_DIR}"
echo "Extra args: ${EXTRA_ARGS}"
echo "======================"

cd "${RUN_DIR}"

# shellcheck disable=SC2086
srun "${RESOLVED_BIN}" "${INPUT_FILE}" \
    diag_fields.file_prefix=diags/diag_fields \
    "${LINE_DIAG}.file_prefix=diags/${LINE_DIAG}" \
    elec_spec.path=diags/reducedfiles/ \
    ${FWD_ARGS} \
    field_energy.path=diags/reducedfiles/ \
    part_energy.path=diags/reducedfiles/ \
    field_max.path=diags/reducedfiles/ \
    part_num.path=diags/reducedfiles/ \
    ${EXTRA_ARGS}

echo "=== Run complete ==="
echo "Output directory: ${RUN_DIR}"
echo "Analyze with:"
echo "  ${PYTHON_BIN} ${BASE_DIR}/analyze_diagnostics.py ${RUN_DIR}"
