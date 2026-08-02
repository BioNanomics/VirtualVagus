"""Run manifests and provenance.

Implements the `run.json` contract in RESEARCH_PLAN.md section 4.3, the
clean-worktree requirement for gate-eligible runs, and the rule that a failed or
interrupted run must never be mistakable for a completed one.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

from .hashing import sha256_file, sha256_obj

STATUS_RUNNING = "RUNNING"
STATUS_COMPLETE = "COMPLETE"
STATUS_FAILED = "FAILED"

REQUIRED_FIELDS = (
    "run_id",
    "git_commit",
    "git_dirty",
    "protocol_id",
    "protocol_commit",
    "config_sha256",
    "dataset_sha256",
    "model_id",
    "model_revision",
    "tokenizer_revision",
    "device",
    "dtype",
    "seed",
    "python",
    "torch",
    "transformers",
    "started_at",
    "completed_at",
    "status",
    "outputs",
)


class DirtyWorktreeError(RuntimeError):
    """Raised when a gate-eligible run is attempted from a dirty worktree."""


def _git(*args: str, cwd: str | Path | None = None) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def git_commit(cwd: str | Path | None = None) -> str:
    return _git("rev-parse", "HEAD", cwd=cwd)


def git_dirty(cwd: str | Path | None = None) -> bool:
    """True when tracked files differ from HEAD or untracked files exist."""
    return bool(_git("status", "--porcelain", cwd=cwd))


def file_commit(path: str | Path, cwd: str | Path | None = None) -> str:
    """The commit that last touched a path — used for the protocol commit hash."""
    out = _git("log", "-1", "--format=%H", "--", str(path), cwd=cwd)
    if not out:
        raise ValueError(f"path is not committed, so it has no protocol commit: {path}")
    return out


def library_versions() -> dict[str, str]:
    import torch
    import transformers

    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "platform": platform.platform(),
    }
    try:
        import transformer_lens

        versions["transformer_lens"] = getattr(transformer_lens, "__version__", "installed")
    except Exception:  # pragma: no cover - optional dependency
        versions["transformer_lens"] = "absent"
    return versions


def code_sha256(package_root: str | Path) -> str:
    """Hash the package source tree, so a code edit changes the run id."""
    root = Path(package_root)
    entries = {
        str(p.relative_to(root)): sha256_file(p)
        for p in sorted(root.rglob("*.py"))
        if "__pycache__" not in p.parts
    }
    return sha256_obj(entries)


@dataclass
class RunManifest:
    """A single run's provenance record.

    Written to disk as ``RUNNING`` on entry and only rewritten as ``COMPLETE``
    after outputs are hashed. A crash therefore leaves a manifest that is
    visibly incomplete, satisfying the G01 criterion that a failed or
    interrupted run cannot masquerade as complete.
    """

    run_id: str
    protocol_id: str
    protocol_commit: str
    config_sha256: str
    dataset_sha256: str
    model_id: str
    model_revision: str
    tokenizer_revision: str
    device: str
    dtype: str
    seed: int
    git_commit: str
    git_dirty: bool
    gate_eligible: bool
    determinism: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    started_at: str | None = None
    completed_at: str | None = None
    status: str = STATUS_RUNNING
    outputs: list[dict[str, str]] = field(default_factory=list)
    error: str | None = None

    _path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "git_commit": self.git_commit,
            "git_dirty": self.git_dirty,
            "gate_eligible": self.gate_eligible,
            "protocol_id": self.protocol_id,
            "protocol_commit": self.protocol_commit,
            "config_sha256": self.config_sha256,
            "dataset_sha256": self.dataset_sha256,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "tokenizer_revision": self.tokenizer_revision,
            "device": self.device,
            "dtype": self.dtype,
            "seed": self.seed,
            "determinism": self.determinism,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "status": self.status,
            "outputs": self.outputs,
        }
        payload.update(library_versions())
        if self.error:
            payload["error"] = self.error
        payload.update(self.extra)
        return payload

    def missing_fields(self) -> list[str]:
        payload = self.to_dict()
        return [f for f in REQUIRED_FIELDS if payload.get(f) is None]

    def add_output(self, path: str | Path) -> None:
        p = Path(path)
        self.outputs.append({"path": str(p), "sha256": sha256_file(p)})

    def write(self, path: str | Path | None = None) -> Path:
        """Atomically write the manifest so a reader never sees a partial file."""
        target = Path(path) if path is not None else self._path
        if target is None:
            raise ValueError("no manifest path given")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        with tempfile.NamedTemporaryFile(
            "w", dir=target.parent, delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp_path = Path(tmp.name)
        tmp_path.replace(target)
        self._path = target
        return target

    def __enter__(self) -> RunManifest:
        self.started_at = datetime.now(UTC).isoformat()
        self.status = STATUS_RUNNING
        self.write()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Record the outcome. Exceptions are never suppressed."""
        self.completed_at = datetime.now(UTC).isoformat()
        if exc_type is not None:
            self.status = STATUS_FAILED
            self.error = f"{exc_type.__name__}: {exc}"
        else:
            self.status = STATUS_COMPLETE
        self.write()


def require_clean_worktree(gate_eligible: bool, cwd: str | Path | None = None) -> bool:
    """Enforce the clean-worktree rule; returns the dirty flag for the manifest."""
    dirty = git_dirty(cwd)
    if dirty and gate_eligible:
        raise DirtyWorktreeError(
            "gate-eligible runs require a clean worktree (RESEARCH_PLAN.md section 4.1); "
            "commit or stash your changes, or set gate_eligible: false for an exploratory run"
        )
    return dirty


def load_manifest(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    return data


def is_complete(manifest: dict[str, Any]) -> bool:
    """A manifest counts as evidence only when it says so explicitly."""
    return manifest.get("status") == STATUS_COMPLETE and manifest.get("completed_at") is not None
