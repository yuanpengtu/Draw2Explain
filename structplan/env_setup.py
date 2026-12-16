"""Environment helpers shared by the StructPlan scripts.

* ``fetch_model`` resolves a pinned Hugging Face snapshot (or a pre-downloaded copy under
  ``$STRUCTPLAN_MODELS/<repo>@<revision12>``) and returns its local path.
* ``restore`` / ``store`` copy files between a local work directory and the result store.
  The result store is an ordinary directory (``--output-dir`` of each script); every script
  checkpoints its shard there so an interrupted shard resumes where it stopped.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil

MODEL_CACHE = os.environ.get("STRUCTPLAN_MODELS")


def staged_name(repo: str, revision: str) -> str:
    return repo.replace("/", "_") + "@" + revision[:12]


def fetch_model(repo: str, revision: str) -> str:
    """Return a local path of the pinned snapshot ``repo@revision``.

    A copy under ``$STRUCTPLAN_MODELS/<repo with / -> _>@<revision[:12]>`` is used if present
    (offline use); otherwise the snapshot is downloaded with ``huggingface_hub``.
    """
    if MODEL_CACHE:
        local = Path(MODEL_CACHE) / staged_name(repo, revision)
        if local.is_dir():
            return os.fspath(local)
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=repo, revision=revision, cache_dir=MODEL_CACHE)


def restore(source: str | os.PathLike, destination: str | os.PathLike) -> bool:
    """Copy a file or directory from the result store into the work directory.

    Returns False (and copies nothing) if ``source`` does not exist, e.g. on a fresh shard.
    """
    source, destination = Path(source), Path(destination)
    if source.is_dir():
        shutil.copytree(source, destination, dirs_exist_ok=True)
        return True
    if source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != destination.resolve():
            shutil.copyfile(source, destination)
        return True
    return False


def store(source: str | os.PathLike, destination: str | os.PathLike) -> None:
    """Copy a local file into the result store (parents are created; existing files are overwritten)."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != destination.resolve():
        tmp = destination.with_name(destination.name + ".partial")
        shutil.copyfile(source, tmp)
        os.replace(tmp, destination)
