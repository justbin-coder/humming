#!/usr/bin/env bash
# Bootstrap Ascend 950 CATLASS Python agent knowledge base (cannbot-knowledge)
# Usage: bash scripts/setup_ascend_agent_env.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KB_DIR="${ROOT_DIR}/.cannbot/cannbot-knowledge"
KB_SUBPATH="knowledge/ops/catlass-dsl"

mkdir -p "${ROOT_DIR}/.cannbot"

if [[ -d "${KB_DIR}/${KB_SUBPATH}" ]]; then
  echo "[OK] cannbot-knowledge already present at ${KB_DIR}/${KB_SUBPATH}"
else
  echo "[INFO] Sparse-cloning cannbot-knowledge (${KB_SUBPATH})..."
  git -c http.version=HTTP/1.1 clone --depth 1 --filter=blob:none --sparse \
    https://atomgit.com/cann/cannbot-knowledge.git "${KB_DIR}"
  (cd "${KB_DIR}" && git -c http.version=HTTP/1.1 sparse-checkout set "${KB_SUBPATH}")
  echo "[OK] Installed ${KB_DIR}/${KB_SUBPATH}"
fi

echo ""
echo "Export in your shell or agent env:"
echo "  export CANNBOT_KNOWLEDGE_ROOT=\"${KB_DIR}/${KB_SUBPATH}\""
