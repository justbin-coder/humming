#!/usr/bin/env bash
# Upstream PR Zero-Pollution Guard for vllm-project/humming
# Verifies that the Backend Abstraction PR touches zero CUDA kernel files,
# introduces zero NPU/Ascend hardcoding in core, and passes lint + mock plugin tests.
set -euo pipefail

REPO_DIR="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
BASE_REF="${1:-upstream/main}"

cd "$REPO_DIR"
echo "=== [1/4] Checking diff against $BASE_REF ==="
CHANGED_FILES="$(git diff --name-only "$BASE_REF"...HEAD)"
if [ -z "$CHANGED_FILES" ]; then
  echo "(No committed diff against $BASE_REF yet; also checking working tree...)"
  CHANGED_FILES="$(git status --porcelain | awk '{print $NF}')"
fi
echo "$CHANGED_FILES"

echo "=== [2/4] Guarding forbidden CUDA kernel/runtime paths ==="
FORBIDDEN='^(humming/include/|humming/csrc/|humming/jit/|humming/kernel/|humming/tune/sm|humming/tune/ppu)'
if echo "$CHANGED_FILES" | grep -qE "$FORBIDDEN"; then
  echo "ERROR: Forbidden CUDA kernel/runtime files were modified:"
  echo "$CHANGED_FILES" | grep -E "$FORBIDDEN"
  exit 1
fi
echo "OK: Zero CUDA kernel/runtime files touched."

echo "=== [3/4] Guarding against Ascend/NPU/CANN hardcoding in core humming/ ==="
CORE_DIFF="$(git diff "$BASE_REF" -- humming/ || true)"
if echo "$CORE_DIFF" | grep -E '^\+' | grep -vE '^\+\+\+' | grep -qiE 'torch_npu|ascend|catlass|cann|humming_npu'; then
  echo "ERROR: Found Ascend/NPU-specific terms in core humming/ diff:"
  echo "$CORE_DIFF" | grep -E '^\+' | grep -vE '^\+\+\+' | grep -iE 'torch_npu|ascend|catlass|cann|humming_npu'
  exit 1
fi
echo "OK: Zero vendor-specific hardcoding in core humming/."

echo "=== [4/4] Running lint & mock backend unit tests (if installed) ==="
if command -v ruff >/dev/null 2>&1; then
  CHANGED_PY="$(echo "$CHANGED_FILES" | grep -E '\.py$' || true)"
  if [ -d humming/backends ]; then
    CHANGED_PY="$(printf "%s\n%s\n" "$CHANGED_PY" "$(find humming/backends -name '*.py')" | sed '/^$/d' | sort -u)"
  fi
  if [ -n "$CHANGED_PY" ]; then
    # shellcheck disable=SC2086
    ruff check $CHANGED_PY
    # shellcheck disable=SC2086
    ruff format --check $CHANGED_PY
  else
    echo "INFO: No changed Python files to lint."
  fi
else
  echo "SKIP: ruff not installed in current shell."
fi

if [ -f tests/test_backend_abstraction.py ] && command -v pytest >/dev/null 2>&1; then
  pytest -q tests/test_backend_abstraction.py
elif [ -f tests/test_backend_plugin.py ] && command -v pytest >/dev/null 2>&1; then
  pytest -q tests/test_backend_plugin.py
else
  echo "INFO: tests/test_backend_abstraction.py not yet created or pytest unavailable."
fi

echo "=== ALL PR GUARD CHECKS PASSED ==="
