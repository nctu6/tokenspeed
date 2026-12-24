#!/usr/bin/env bash
# Build the UnieAI AMD ROCm 10 image (Dockerfile.amd.unieai) from the repo root.
#
# Tag convention:
#   nctu6/tokenspeed:rocm10-<short-commit>-<YYYYMMDD>
# Example:
#   nctu6/tokenspeed:rocm10-64595bc3-20261224
#
# DATE is the build day in BUILD_TZ (default Asia/Taipei), independent of the
# build host clock zone. Override with:  BUILD_DATE=20261224 ./docker/unieai.amd.sh
#                                 or:  BUILD_TZ=UTC ./docker/unieai.amd.sh
# Pass-through docker build args:
#   MAX_JOBS=32 ./docker/unieai.amd.sh
#   BASE_IMAGE=rocm/pytorch:rocm10.2.0_ubuntu26.04_py3.14_pytorch_release_2.15.0 ./docker/unieai.amd.sh
#   IMAGE_TAG=rocm10.2-custom ./docker/unieai.amd.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Populate smg/ submodule if empty so the Dockerfile builds the local fork.
if [[ ! -f smg/bindings/python/pyproject.toml ]]; then
  git submodule update --init --recursive smg || true
fi
if [[ ! -f smg/bindings/python/pyproject.toml ]]; then
  echo "WARNING: smg/ is not populated; the image will keep the published tokenspeed-smg wheels." >&2
  SMG_COMMIT="(not built; wheel kept)"
else
  SMG_COMMIT="$(git -C smg rev-parse --short=8 HEAD 2>/dev/null || echo "local")"
fi

COMMIT="$(git rev-parse --short=8 HEAD)"
BUILD_TZ="${BUILD_TZ:-Asia/Taipei}"
DATE="${BUILD_DATE:-$(TZ="${BUILD_TZ}" date +%Y%m%d)}"
IMAGE_TAG="${IMAGE_TAG:-rocm10-${COMMIT}-${DATE}}"
IMAGE="nctu6/tokenspeed:${IMAGE_TAG}"

BUILD_ARGS=()
if [[ -n "${MAX_JOBS:-}" ]]; then
  BUILD_ARGS+=(--build-arg "MAX_JOBS=${MAX_JOBS}")
fi
if [[ -n "${BASE_IMAGE:-}" ]]; then
  BUILD_ARGS+=(--build-arg "BASE_IMAGE=${BASE_IMAGE}")
fi

echo "Building ${IMAGE}"
echo "  Dockerfile: docker/Dockerfile.amd.unieai"
echo "  context:    ${REPO_ROOT}"
echo "  commit:     ${COMMIT}"
echo "  smg:        ${SMG_COMMIT}"
echo "  date:       ${DATE} (${BUILD_TZ})"

docker build \
  -f docker/Dockerfile.amd.unieai \
  -t "${IMAGE}" \
  "${BUILD_ARGS[@]}" \
  .

echo "IMAGE=${IMAGE}"
docker images --format '{{.Repository}}:{{.Tag}}\t{{.ID}}\t{{.Size}}\t{{.CreatedSince}}' \
  | awk -v img="${IMAGE}" '$1 == img { print; found=1 } END { if (!found) exit 1 }'
