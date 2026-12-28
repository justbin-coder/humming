"""Thread-safe and multi-process-safe CATLASS TLA compile cache.

CATLASS ``tla.compile`` writes artifacts directly into
``$CATLASS_DSL_CACHE_DIR/<tla_key>/`` with no locking and no atomic writes, and
its documentation explicitly says concurrent compilation into a shared cache
directory is unsupported.  This module wraps ``tla.compile`` with:

1. A 5-part cache key: (extra_signature, catlass_version + cann_version,
   compile_options, epilogue_id, source_digest).
2. Process-local per-key ``threading.RLock`` so one thread compiles a key while
   other threads for the same key wait and reuse the result.
3. A process-global compile serialization guard around ``tla.compile`` (and the
   ``CATLASS_DSL_CACHE_DIR`` environment variable mutation it depends on).
4. A cross-process ``filelock.FileLock`` per cache key at
   ``<cache_root>/.locks/<key>.lock`` (``fcntl.flock`` on Linux).
5. Compilation into an isolated per-process staging directory inside
   ``<cache_root>/.tmp/``, recursive ``fsync``, then atomic ``os.rename`` to
   ``<cache_root>/<key>``.

The published directory ``<cache_root>/<key>`` is itself a valid
``CATLASS_DSL_CACHE_DIR`` (it contains ``<tla_key>/{manifest.json,kernel.o,...}``).
A disk hit re-runs ``tla.compile`` with ``CATLASS_DSL_CACHE_DIR`` pointed at the
published directory, so TLA loads the cached manifest/binary and skips the
device compile (hivmc-a5).  An in-process memory cache additionally skips even
that lowering on repeated calls.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from filelock import FileLock

logger = logging.getLogger(__name__)

# Serializes CATLASS_DSL_CACHE_DIR mutation + tla.compile across threads in one
# process (the env var is process-global).
_COMPILE_LOCK = threading.RLock()

_KEY_LOCKS_GUARD = threading.Lock()
_KEY_LOCKS: dict[str, threading.RLock] = {}

# Process-local memory cache: (resolved_cache_root, cache_key) -> artifact.
_MEMORY_CACHE_LOCK = threading.RLock()
_MEMORY_CACHE: dict[tuple[str, str], Any] = {}

_METADATA_FILENAME = ".humming_npu_cache.json"


def compute_cache_key(
    *,
    extra_signature: str,
    toolchain_version: str,
    compile_options: str,
    source_digest: str,
    post_hook_id: str = "",
) -> str:
    """Build the 5-part cache key.

    Parts: ``extra_signature``, ``toolchain_version`` (catlass + CANN/torch_npu),
    ``compile_options``, ``post_hook_id`` (epilogue id), ``source_digest``.
    """
    h = hashlib.sha256()
    for part in (extra_signature, toolchain_version, compile_options, post_hook_id, source_digest):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:32]


def get_cache_root() -> Path:
    """Resolve the humming-npu cache root.

    Priority: ``HUMMING_NPU_CACHE_DIR`` > ``CATLASS_DSL_CACHE_DIR``/humming-npu >
    ``XDG_CACHE_HOME``/catlass/humming-npu > ``~/.cache/catlass/humming-npu``.
    """
    env_root = os.environ.get("HUMMING_NPU_CACHE_DIR")
    if env_root:
        return Path(env_root).expanduser().resolve()
    catlass_root = os.environ.get("CATLASS_DSL_CACHE_DIR")
    if catlass_root:
        return (Path(catlass_root).expanduser().resolve() / "humming-npu").resolve()
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return (Path(xdg).expanduser().resolve() / "catlass" / "humming-npu").resolve()
    return (Path.home() / ".cache" / "catlass" / "humming-npu").resolve()


def get_toolchain_version() -> str:
    """Identify the compiler toolchain (CATLASS version + CANN/torch_npu version)."""
    parts: list[str] = []
    for dist in ("ascend-catlass", "torch_npu"):
        try:
            parts.append(f"{dist}=={importlib.metadata.version(dist)}")
        except Exception:
            parts.append(f"{dist}==unknown")
    try:
        import torch_npu  # noqa: PLC0415

        cann = getattr(getattr(torch_npu, "version", None), "cann", None)
        if cann:
            parts.append(f"cann=={cann}")
    except Exception:
        pass
    return "|".join(parts)


def _resolve_bc_source_dir(cache_root: Path) -> Path | None:
    """Locate the precompiled CATLASS HIVM template bitcode directory (``.../bc``).

    ``catlass.bc_compile`` resolves ``$CATLASS_DSL_CACHE_DIR/bc``.  When
    ``SafeCatlassCompileCache`` isolates compilation into a temporary staging
    directory by setting ``CATLASS_DSL_CACHE_DIR``, symlink the shared
    precompiled ``bc`` directory into staging so ``bc_compile`` finds it.
    """
    candidates: list[Path] = []
    env_bc = os.environ.get("CATLASS_BC_CACHE_DIR")
    if env_bc:
        candidates.append(Path(env_bc).expanduser().resolve())
    env_dsl = os.environ.get("CATLASS_DSL_CACHE_DIR")
    if env_dsl:
        candidates.append(Path(env_dsl).expanduser().resolve() / "bc")
    candidates.append(cache_root.parent / "bc")
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        candidates.append((Path(xdg) / "catlass" / "bc").expanduser().resolve())
    candidates.append((Path.home() / ".cache" / "catlass" / "bc").expanduser().resolve())

    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _get_key_lock(path_key: str) -> threading.RLock:
    with _KEY_LOCKS_GUARD:
        lock = _KEY_LOCKS.get(path_key)
        if lock is None:
            lock = threading.RLock()
            _KEY_LOCKS[path_key] = lock
        return lock


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_tree(root: Path) -> None:
    """fsync every file then every directory (bottom-up) under ``root``."""
    dirs: list[Path] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        dirs.append(d)
        for name in filenames:
            _fsync_file(d / name)
    for d in reversed(dirs):
        _fsync_dir(d)


def _artifact_binary_path(artifact: Any) -> Path | None:
    path = getattr(artifact, "kernel_binary_path", None)
    if path is None:
        return None
    return Path(path)


def _artifact_ok(artifact: Any) -> bool:
    binary = _artifact_binary_path(artifact)
    return binary is not None and binary.is_file()


class SafeCatlassCompileCache:
    """Thread-safe, multi-process-safe cache around ``tla.compile``."""

    def __init__(self, cache_root: Path | str | None = None) -> None:
        if cache_root is None:
            self.cache_root = get_cache_root()
        else:
            self.cache_root = Path(cache_root).expanduser().resolve()
        self.locks_dir = self.cache_root / ".locks"
        self.tmp_dir = self.cache_root / ".tmp"

    def entry_dir(self, key: str) -> Path:
        return self.cache_root / key

    def lock_path(self, key: str) -> Path:
        return self.locks_dir / f"{key}.lock"

    def compile_or_load(
        self,
        *,
        key: str,
        compile_fn: Callable[[], Any],
        metadata: dict[str, Any] | None = None,
        force_recompile: bool = False,
    ) -> tuple[Any, str]:
        """Return ``(artifact, status)``.

        ``status`` is one of ``"memory_hit"``, ``"disk_hit"``, ``"compiled"``.
        ``compile_fn`` must call ``tla.compile(...)``; this cache manages
        ``CATLASS_DSL_CACHE_DIR`` around it.
        """
        target = self.entry_dir(key)
        mem_key = (str(self.cache_root), key)

        if not force_recompile:
            with _MEMORY_CACHE_LOCK:
                cached = _MEMORY_CACHE.get(mem_key)
            if cached is not None and _artifact_ok(cached):
                return cached, "memory_hit"

        key_lock = _get_key_lock(str(target))
        with key_lock:
            if not force_recompile:
                with _MEMORY_CACHE_LOCK:
                    cached = _MEMORY_CACHE.get(mem_key)
                if cached is not None and _artifact_ok(cached):
                    return cached, "memory_hit"

                # Atomic publish means a visible entry is complete; skip the
                # cross-process lock on the warm path.
                if self._is_valid_entry(target):
                    artifact = self._load_from_disk(target, compile_fn)
                    self._store_memory(mem_key, artifact)
                    return artifact, "disk_hit"

            self.locks_dir.mkdir(parents=True, exist_ok=True)
            with FileLock(str(self.lock_path(key))):
                if not force_recompile and self._is_valid_entry(target):
                    artifact = self._load_from_disk(target, compile_fn)
                    self._store_memory(mem_key, artifact)
                    return artifact, "disk_hit"

                self.tmp_dir.mkdir(parents=True, exist_ok=True)
                staging = self.tmp_dir / f"{key}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
                staging.mkdir(parents=True, exist_ok=False)
                started = time.perf_counter()
                try:
                    self._run_compile(staging, compile_fn, link_bc=True, force_tla_recompile=True)
                    elapsed = time.perf_counter() - started
                    if not self._is_valid_entry(staging):
                        raise RuntimeError(
                            f"tla.compile produced no valid artifact under staging dir {staging}"
                        )
                    self._write_metadata(staging, key, metadata or {}, elapsed)
                    _fsync_tree(staging)
                    self._publish(staging, target)
                except Exception:
                    shutil.rmtree(staging, ignore_errors=True)
                    raise

                # Re-resolve the artifact against the published directory so its
                # kernel_binary_path no longer points at the renamed staging dir.
                artifact = self._load_from_disk(target, compile_fn)
                self._store_memory(mem_key, artifact)
                return artifact, "compiled"

    def _run_compile(
        self,
        cache_dir: Path,
        compile_fn: Callable[[], Any],
        *,
        link_bc: bool = False,
        force_tla_recompile: bool = False,
    ) -> Any:
        with _COMPILE_LOCK:
            prev_dir = os.environ.get("CATLASS_DSL_CACHE_DIR")
            prev_force = os.environ.get("CATLASS_DSL_FORCE_RECOMPILE")
            bc_link: Path | None = None
            if link_bc:
                bc_src = _resolve_bc_source_dir(self.cache_root)
                if bc_src is not None:
                    candidate_link = cache_dir / "bc"
                    if not candidate_link.exists() and not candidate_link.is_symlink():
                        os.symlink(bc_src, candidate_link)
                        bc_link = candidate_link
            os.environ["CATLASS_DSL_CACHE_DIR"] = str(cache_dir)
            # On staging compile, force TLA to emit fresh artifacts into staging
            # instead of returning a cached artifact from another cache_root via
            # TLA's process-global _MEMORY_COMPILE_CACHE. On published-dir disk
            # loads, keep force_recompile=0 so TLA loads manifest.json/kernel.o.
            os.environ["CATLASS_DSL_FORCE_RECOMPILE"] = "1" if force_tla_recompile else "0"
            try:
                return compile_fn()
            finally:
                if bc_link is not None:
                    try:
                        bc_link.unlink()
                    except OSError:
                        pass
                if prev_dir is None:
                    os.environ.pop("CATLASS_DSL_CACHE_DIR", None)
                else:
                    os.environ["CATLASS_DSL_CACHE_DIR"] = prev_dir
                if prev_force is None:
                    os.environ.pop("CATLASS_DSL_FORCE_RECOMPILE", None)
                else:
                    os.environ["CATLASS_DSL_FORCE_RECOMPILE"] = prev_force

    def _load_from_disk(self, target: Path, compile_fn: Callable[[], Any]) -> Any:
        artifact = self._run_compile(target, compile_fn)
        binary = _artifact_binary_path(artifact)
        if binary is None or not binary.is_file():
            raise RuntimeError(
                f"tla.compile failed to load artifact from cache dir {target} "
                f"(kernel_binary_path={binary})"
            )
        return artifact

    @staticmethod
    def _is_valid_entry(directory: Path) -> bool:
        if not directory.is_dir():
            return False
        for child in directory.iterdir():
            if not child.is_dir() or child.name.startswith("."):
                continue
            manifest = child / "manifest.json"
            if not manifest.is_file():
                continue
            try:
                data = json.loads(manifest.read_text())
            except Exception:
                continue
            binary_name = data.get("kernel_binary")
            mlir_name = data.get("lowered_mlir")
            if not binary_name or not mlir_name:
                continue
            if (child / str(binary_name)).is_file() and (child / str(mlir_name)).is_file():
                return True
        return False

    def _write_metadata(self, staging: Path, key: str, metadata: dict[str, Any], elapsed: float) -> None:
        payload = {
            "key": key,
            "compile_seconds": elapsed,
            "created_unix": time.time(),
            "pid": os.getpid(),
            "toolchain": get_toolchain_version(),
            **metadata,
        }
        (staging / _METADATA_FILENAME).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def _publish(self, staging: Path, target: Path) -> None:
        if not target.exists():
            try:
                os.rename(staging, target)
            except OSError:
                if target.is_dir():
                    shutil.rmtree(staging, ignore_errors=True)
                    return
                raise
            _fsync_dir(self.cache_root)
            return

        # A stale/invalid entry occupies the target (we hold the cross-process
        # lock). Move it aside, publish, then delete the old copy.
        trash = self.tmp_dir / f"{target.name}.trash-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        os.rename(target, trash)
        try:
            os.rename(staging, target)
        except OSError:
            # Best-effort restore of the old entry if publish fails.
            if not target.exists():
                try:
                    os.rename(trash, target)
                except OSError:
                    pass
            raise
        finally:
            shutil.rmtree(trash, ignore_errors=True)
        _fsync_dir(self.cache_root)

    @staticmethod
    def _store_memory(mem_key: tuple[str, str], artifact: Any) -> None:
        with _MEMORY_CACHE_LOCK:
            _MEMORY_CACHE[mem_key] = artifact

    def read_metadata(self, key: str) -> dict[str, Any] | None:
        path = self.entry_dir(key) / _METADATA_FILENAME
        try:
            return json.loads(path.read_text())
        except Exception:
            return None

    @staticmethod
    def clear_memory_cache() -> None:
        with _MEMORY_CACHE_LOCK:
            _MEMORY_CACHE.clear()
