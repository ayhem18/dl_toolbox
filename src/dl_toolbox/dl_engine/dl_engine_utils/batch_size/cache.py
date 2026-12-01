"""The batch-size index: one small JSON per fingerprint.

One file per key (no read-modify-write), so concurrent searches for different
configs never clash. Written atomically by ``json_io.write_object``.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from dl_toolbox.base.file_management.directory import Directory, DirectorySpec
from dl_toolbox.base.file_management.file import File
from dl_toolbox.base.hashing.identity import is_full_sha256
from dl_toolbox.base.input_output.json_io import JsonTextForm, read_object, write_object

_STRICT = ConfigDict(extra="forbid", frozen=True, strict=True)
_SUFFIX = ".json"


class BatchSizeRecord(BaseModel):
    model_config = _STRICT

    batch_size: int
    measured_peak_gib: float | None
    budget_gb: float
    margin: float
    device_name: str


def _require_fingerprint(fingerprint: str) -> str:
    if not is_full_sha256(fingerprint):
        raise ValueError(f"fingerprint must be a full sha256 digest, got {fingerprint!r}")
    return fingerprint


def read_batch_size(*, index: Directory, fingerprint: str) -> BatchSizeRecord | None:
    if not isinstance(index, Directory):
        raise TypeError(f"index must be Directory, got {type(index)!r}")
    digest = _require_fingerprint(fingerprint)
    path = index.path / f"{digest}{_SUFFIX}"
    if not path.is_file():
        return None
    payload = read_object(file=File.from_absolute(path=path))
    return BatchSizeRecord.model_validate(payload)


def write_batch_size(
    *, index: Directory, fingerprint: str, record: BatchSizeRecord
) -> File:
    if not isinstance(index, Directory):
        raise TypeError(f"index must be Directory, got {type(index)!r}")
    if index.spec != DirectorySpec.EXISTS:
        raise ValueError(f"index directory must exist: {index.path}")
    if not isinstance(record, BatchSizeRecord):
        raise TypeError(f"record must be BatchSizeRecord, got {type(record)!r}")
    digest = _require_fingerprint(fingerprint)
    return write_object(
        directory=index,
        name=f"{digest}{_SUFFIX}",
        payload=record.model_dump(mode="json"),
        form=JsonTextForm.ASCII_PRETTY,
    )
