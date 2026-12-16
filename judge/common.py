from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
from typing import Any, Iterable


MODEL_CACHE = os.environ.get("STRUCTPLAN_MODELS")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            rows.append(row)
    return rows


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def download(source: str, local: Path) -> None:
    """Copy an input archive from local storage into the work directory."""
    local.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, local)


def fetch_model(repo: str, revision: str) -> str:
    """Local path of the pinned snapshot repo@revision ($STRUCTPLAN_MODELS/<repo>@<rev12> or Hugging Face)."""
    if MODEL_CACHE:
        local = Path(MODEL_CACHE) / (repo.replace("/", "_") + "@" + revision[:12])
        if local.is_dir():
            return os.fspath(local)
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=repo, revision=revision, cache_dir=MODEL_CACHE)


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive) as handle:
        for member in handle.getmembers():
            target = (destination / member.name).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"archive member escapes destination: {member.name}")
        handle.extractall(destination, filter="data")


def archive_tree(local_root: Path, destination: str) -> None:
    """Archive a result directory as a tar at ``destination`` (a local path)."""
    archive = local_root.parent / (local_root.name + ".tar")
    temporary = archive.with_suffix(".tar.tmp")
    temporary.unlink(missing_ok=True)
    with tarfile.open(temporary, "w") as handle:
        handle.add(local_root, arcname=local_root.name)
    temporary.replace(archive)
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    if archive.resolve() != target.resolve():
        shutil.copyfile(archive, target)

