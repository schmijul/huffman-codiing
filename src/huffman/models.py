from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

MAGIC = b"HUF1"
VERSION = 1


def _split_blob(blob: bytes) -> tuple[dict[str, Any], bytes]:
    if len(blob) < 8:
        raise ValueError("Encoded blob is too short.")
    if blob[:4] != MAGIC:
        raise ValueError("Encoded blob has an invalid magic header.")

    header_length = int.from_bytes(blob[4:8], "little")
    header_start = 8
    header_end = header_start + header_length
    if header_end > len(blob):
        raise ValueError("Encoded blob header is truncated.")

    header = json.loads(blob[header_start:header_end].decode("utf-8"))
    if header.get("version") != VERSION:
        raise ValueError(
            f"Unsupported encoded version {header.get('version')!r}; expected {VERSION}."
        )
    return header, blob[header_end:]


def _build_blob(header: dict[str, Any], payload: bytes) -> bytes:
    header = dict(header)
    header["version"] = VERSION
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return MAGIC + len(header_bytes).to_bytes(4, "little") + header_bytes + payload


@dataclass(frozen=True, slots=True)
class EncodedData:
    blob: bytes
    mode: str
    block_size: int
    input_kind: str
    symbol_count: int
    block_count: int
    alphabet_size: int
    bit_length: int

    def to_bytes(self) -> bytes:
        return self.blob

    @classmethod
    def from_bytes(cls, blob: bytes | bytearray | memoryview) -> "EncodedData":
        raw = bytes(blob)
        header, _ = _split_blob(raw)
        return cls(
            blob=raw,
            mode=header["mode"],
            block_size=header["block_size"],
            input_kind=header["input_kind"],
            symbol_count=header["symbol_count"],
            block_count=header["block_count"],
            alphabet_size=header["alphabet_size"],
            bit_length=header["bit_length"],
        )
