"""Content hashing.

Every dataset, configuration, and output file in this project carries a content
hash (RESEARCH_PLAN.md section 4.1). Hashes are computed over canonical bytes so
that a semantically identical object hashes identically regardless of key order
or incidental whitespace.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

_CHUNK = 1 << 20


def sha256_bytes(data: bytes) -> str:
    """Hash raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Hash a file's contents, streamed so large tensors do not enter memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(obj: Any) -> bytes:
    """Serialize to the canonical byte form used for every structural hash.

    Sorted keys and no incidental whitespace, so that two configs differing only
    in field order produce the same hash and therefore the same run identifier.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def sha256_obj(obj: Any) -> str:
    """Hash any JSON-serializable object via its canonical form."""
    return sha256_bytes(canonical_json(obj))


def run_id(
    *,
    code_sha256: str,
    config_sha256: str,
    dataset_sha256: str,
    model_revision: str,
    seed: int,
) -> str:
    """Derive the deterministic run identifier.

    Section 4.1 requires the identifier to be a function of code, configuration,
    data, model revision, and seed — so that re-running the same experiment on
    the same commit yields the same id, and changing any input yields a new one.
    """
    return "sha256:" + sha256_obj(
        {
            "code": code_sha256,
            "config": config_sha256,
            "dataset": dataset_sha256,
            "model_revision": model_revision,
            "seed": seed,
        }
    )
