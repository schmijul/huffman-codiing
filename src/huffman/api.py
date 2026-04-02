from __future__ import annotations

import base64
import pickle
from collections.abc import Mapping, Sequence
from typing import Any

from . import _native
from .models import EncodedData, _build_blob, _split_blob

DEFAULT_ADAPTIVE_INTERVAL = 64


class _Normalized:
    __slots__ = (
        "ids",
        "weights",
        "symbol_table",
        "input_kind",
        "container_kind",
        "symbol_count",
        "block_count",
        "alphabet_size",
    )

    def __init__(
        self,
        ids: list[int],
        weights: list[int],
        symbol_table: list[Any],
        input_kind: str,
        container_kind: str,
        symbol_count: int,
        block_count: int,
        alphabet_size: int,
    ) -> None:
        self.ids = ids
        self.weights = weights
        self.symbol_table = symbol_table
        self.input_kind = input_kind
        self.container_kind = container_kind
        self.symbol_count = symbol_count
        self.block_count = block_count
        self.alphabet_size = alphabet_size


def encode(
    data: Any,
    prob_model: Mapping[Any, int] | None = None,
    *,
    mode: str = "static",
    block_size: int = 1,
) -> EncodedData:
    if mode not in {"static", "adaptive"}:
        raise ValueError("mode must be 'static' or 'adaptive'.")
    if block_size < 1:
        raise ValueError("block_size must be >= 1.")
    if mode == "adaptive" and prob_model is not None:
        raise ValueError("prob_model is only supported in static mode.")

    if _is_bytes_like(data) and block_size == 1:
        return _encode_raw_bytes(bytes(data), prob_model, mode)

    normalized = _normalize_input(data, block_size, prob_model, mode)

    if normalized.block_count == 0:
        return _assemble_encoded_data(
            header={
                "mode": mode,
                "input_kind": normalized.input_kind,
                "container_kind": normalized.container_kind,
                "block_size": block_size,
                "symbol_count": 0,
                "block_count": 0,
                "alphabet_size": normalized.alphabet_size,
                "bit_length": 0,
                "symbol_table_encoding": _symbol_table_encoding(normalized.input_kind),
                **_symbol_table_header(normalized.input_kind, normalized.symbol_table),
                **({"adaptive_interval": DEFAULT_ADAPTIVE_INTERVAL} if mode == "adaptive" else {}),
                **({"tree_b64": ""} if mode == "static" else {}),
            },
            payload=b"",
        )

    if mode == "static":
        payload, bit_length, tree_blob = _native.static_encode_ids(
            normalized.ids,
            normalized.alphabet_size,
            normalized.weights,
        )
        header = {
            "mode": "static",
            "input_kind": normalized.input_kind,
            "container_kind": normalized.container_kind,
            "block_size": block_size,
            "symbol_count": normalized.symbol_count,
            "block_count": normalized.block_count,
            "alphabet_size": normalized.alphabet_size,
            "bit_length": bit_length,
            "tree_b64": base64.b64encode(tree_blob).decode("ascii"),
            "symbol_table_encoding": _symbol_table_encoding(normalized.input_kind),
            **_symbol_table_header(normalized.input_kind, normalized.symbol_table),
        }
    else:
        payload, bit_length = _native.adaptive_encode_ids(
            normalized.ids,
            normalized.alphabet_size,
            DEFAULT_ADAPTIVE_INTERVAL,
        )
        header = {
            "mode": "adaptive",
            "input_kind": normalized.input_kind,
            "container_kind": normalized.container_kind,
            "block_size": block_size,
            "symbol_count": normalized.symbol_count,
            "block_count": normalized.block_count,
            "alphabet_size": normalized.alphabet_size,
            "bit_length": bit_length,
            "adaptive_interval": DEFAULT_ADAPTIVE_INTERVAL,
            "symbol_table_encoding": _symbol_table_encoding(normalized.input_kind),
            **_symbol_table_header(normalized.input_kind, normalized.symbol_table),
        }

    return _assemble_encoded_data(header=header, payload=payload)


def decode(encoded: EncodedData | bytes | bytearray | memoryview) -> Any:
    if isinstance(encoded, EncodedData):
        payload_obj = encoded
    else:
        payload_obj = EncodedData.from_bytes(encoded)

    header, payload = _split_blob(payload_obj.blob)
    if header["input_kind"] == "bytes" and header.get("fast_path") == "raw-bytes":
        return _decode_raw_bytes(header, payload)

    if header["mode"] == "static":
        ids = _native.static_decode_ids(
            payload,
            header["bit_length"],
            base64.b64decode(header["tree_b64"]),
            header["block_count"],
        )
    else:
        ids = _native.adaptive_decode_ids(
            payload,
            header["bit_length"],
            header["alphabet_size"],
            header["block_count"],
            header["adaptive_interval"],
        )
    return _restore_output(ids, header)


def _encode_raw_bytes(
    data: bytes,
    prob_model: Mapping[Any, int] | None,
    mode: str,
) -> EncodedData:
    weights = (
        _normalize_raw_byte_prob_model(prob_model, set(data)) if prob_model is not None else []
    )
    if mode == "static":
        if data:
            payload, bit_length, tree_blob = _native.static_encode_bytes(data, weights)
            tree_b64 = base64.b64encode(tree_blob).decode("ascii")
        else:
            payload, bit_length, tree_b64 = b"", 0, ""
        header = {
            "mode": "static",
            "input_kind": "bytes",
            "container_kind": "bytes",
            "block_size": 1,
            "symbol_count": len(data),
            "block_count": len(data),
            "alphabet_size": 256,
            "bit_length": bit_length,
            "tree_b64": tree_b64,
            "fast_path": "raw-bytes",
        }
    else:
        payload, bit_length = (
            _native.adaptive_encode_bytes(data, DEFAULT_ADAPTIVE_INTERVAL)
            if data
            else (b"", 0)
        )
        header = {
            "mode": "adaptive",
            "input_kind": "bytes",
            "container_kind": "bytes",
            "block_size": 1,
            "symbol_count": len(data),
            "block_count": len(data),
            "alphabet_size": 256,
            "bit_length": bit_length,
            "adaptive_interval": DEFAULT_ADAPTIVE_INTERVAL,
            "fast_path": "raw-bytes",
        }
    return _assemble_encoded_data(header=header, payload=payload)


def _decode_raw_bytes(header: dict[str, Any], payload: bytes) -> bytes:
    if header["block_count"] == 0:
        return b""
    if header["mode"] == "static":
        return _native.static_decode_bytes(
            payload,
            header["bit_length"],
            base64.b64decode(header["tree_b64"]),
            header["block_count"],
        )
    return _native.adaptive_decode_bytes(
        payload,
        header["bit_length"],
        header["block_count"],
        header["adaptive_interval"],
    )


def _assemble_encoded_data(header: dict[str, Any], payload: bytes) -> EncodedData:
    blob = _build_blob(header, payload)
    return EncodedData.from_bytes(blob)


def _is_bytes_like(data: Any) -> bool:
    return isinstance(data, (bytes, bytearray, memoryview))


def _normalize_input(
    data: Any,
    block_size: int,
    prob_model: Mapping[Any, int] | None,
    mode: str,
) -> _Normalized:
    if isinstance(data, str):
        input_kind = "str"
        container_kind = "str"
        base_symbols = list(data)
    elif _is_bytes_like(data):
        input_kind = "bytes"
        container_kind = "bytes"
        base_symbols = list(bytes(data))
    elif isinstance(data, Sequence):
        input_kind = "sequence"
        container_kind = "tuple" if isinstance(data, tuple) else "list"
        base_symbols = list(data)
    else:
        raise TypeError(
            "data must be bytes-like, str, or a sequence of hashable symbols."
        )

    blocks = _group_symbols(base_symbols, block_size)
    model_symbols = (
        _normalize_prob_model(prob_model, input_kind, block_size) if prob_model is not None else {}
    )

    symbol_to_id: dict[Any, int] = {}
    for block in blocks:
        _require_hashable(block)
        if block not in symbol_to_id:
            symbol_to_id[block] = len(symbol_to_id)

    if mode == "static" and model_symbols:
        unknown_symbols = [block for block in model_symbols if block not in symbol_to_id]
        if unknown_symbols:
            raise ValueError("prob_model cannot contain symbols or blocks that do not appear in data.")

    ids = [symbol_to_id[block] for block in blocks]
    symbol_table = [None] * len(symbol_to_id)
    for symbol, idx in symbol_to_id.items():
        symbol_table[idx] = symbol

    weights: list[int] = []
    if mode == "static" and model_symbols:
        weights = [0] * len(symbol_to_id)
        for symbol, weight in model_symbols.items():
            weights[symbol_to_id[symbol]] = weight
        missing = {block for block in blocks if weights[symbol_to_id[block]] <= 0}
        if missing:
            raise ValueError(
                "prob_model must provide a positive weight for every observed symbol/block."
            )

    return _Normalized(
        ids=ids,
        weights=weights,
        symbol_table=symbol_table,
        input_kind=input_kind,
        container_kind=container_kind,
        symbol_count=len(base_symbols),
        block_count=len(blocks),
        alphabet_size=len(symbol_to_id),
    )


def _group_symbols(symbols: list[Any], block_size: int) -> list[Any]:
    if block_size == 1:
        return list(symbols)
    return [tuple(symbols[idx : idx + block_size]) for idx in range(0, len(symbols), block_size)]


def _normalize_prob_model(
    prob_model: Mapping[Any, int],
    input_kind: str,
    block_size: int,
) -> dict[Any, int]:
    if not isinstance(prob_model, Mapping):
        raise TypeError("prob_model must be a mapping of symbol -> positive weight.")

    normalized: dict[Any, int] = {}
    for key, value in prob_model.items():
        weight = _coerce_weight(value)
        normalized_key = _normalize_symbol_key(key, input_kind, block_size)
        normalized[normalized_key] = weight
    return normalized


def _normalize_symbol_key(key: Any, input_kind: str, block_size: int) -> Any:
    if input_kind == "bytes":
        return _normalize_byte_symbol_key(key, block_size)
    if input_kind == "str":
        return _normalize_text_symbol_key(key, block_size)
    if block_size == 1:
        return key
    if isinstance(key, tuple):
        return key
    if isinstance(key, list):
        return tuple(key)
    raise TypeError("Sequence block model keys must be tuples or lists.")


def _normalize_byte_symbol_key(key: Any, block_size: int) -> Any:
    if block_size == 1:
        if isinstance(key, int):
            if 0 <= key <= 255:
                return key
            raise ValueError("Byte symbols must be in range 0..255.")
        if isinstance(key, (bytes, bytearray)) and len(key) == 1:
            return bytes(key)[0]
        raise TypeError("Byte prob_model keys must be ints or single-byte bytes.")

    if isinstance(key, (bytes, bytearray)):
        if not 1 <= len(key) <= block_size:
            raise ValueError("Byte block keys must have length between 1 and block_size.")
        return tuple(bytes(key))
    if isinstance(key, (tuple, list)):
        block = tuple(_normalize_byte_symbol_key(item, 1) for item in key)
        if not 1 <= len(block) <= block_size:
            raise ValueError("Byte block keys must have length between 1 and block_size.")
        return block
    raise TypeError("Byte block prob_model keys must be bytes, tuples, or lists.")


def _normalize_text_symbol_key(key: Any, block_size: int) -> Any:
    if block_size == 1:
        if isinstance(key, str) and len(key) == 1:
            return key
        raise TypeError("Text prob_model keys must be one-character strings.")

    if isinstance(key, str):
        if not 1 <= len(key) <= block_size:
            raise ValueError("Text block keys must have length between 1 and block_size.")
        return tuple(key)
    if isinstance(key, (tuple, list)):
        block = tuple(_normalize_text_symbol_key(item, 1) for item in key)
        if not 1 <= len(block) <= block_size:
            raise ValueError("Text block keys must have length between 1 and block_size.")
        return block
    raise TypeError("Text block prob_model keys must be strings, tuples, or lists.")


def _coerce_weight(value: Any) -> int:
    if not isinstance(value, int):
        raise TypeError("prob_model weights must be integers.")
    if value <= 0:
        raise ValueError("prob_model weights must be positive integers.")
    return value


def _normalize_raw_byte_prob_model(prob_model: Mapping[Any, int], observed: set[int]) -> list[int]:
    if not isinstance(prob_model, Mapping):
        raise TypeError("prob_model must be a mapping of symbol -> positive weight.")
    normalized = [0] * 256
    for key, value in prob_model.items():
        symbol = _normalize_byte_symbol_key(key, 1)
        if symbol not in observed:
            raise ValueError("prob_model cannot contain symbols or blocks that do not appear in data.")
        normalized[symbol] = _coerce_weight(value)
    return normalized


def _symbol_table_encoding(input_kind: str) -> str:
    return "pickle" if input_kind == "sequence" else "json"


def _symbol_table_header(input_kind: str, symbol_table: list[Any]) -> dict[str, Any]:
    if input_kind == "sequence":
        return {
            "symbol_table_pickle_b64": base64.b64encode(
                pickle.dumps(symbol_table, protocol=5)
            ).decode("ascii")
        }
    return {"symbol_table": symbol_table}


def _restore_output(ids: list[int], header: dict[str, Any]) -> Any:
    symbol_table = _load_symbol_table(header)
    blocks = [symbol_table[idx] for idx in ids]
    base_symbols = _flatten_blocks(blocks)[: header["symbol_count"]]

    if header["input_kind"] == "bytes":
        return bytes(base_symbols)
    if header["input_kind"] == "str":
        return "".join(base_symbols)
    if header["container_kind"] == "tuple":
        return tuple(base_symbols)
    return list(base_symbols)


def _load_symbol_table(header: dict[str, Any]) -> list[Any]:
    if header["input_kind"] == "sequence":
        payload = header.get("symbol_table_pickle_b64")
        if payload is None:
            raise ValueError("Missing sequence symbol table.")
        return pickle.loads(base64.b64decode(payload))

    symbol_table = header.get("symbol_table")
    if symbol_table is None:
        raise ValueError("Missing symbol table.")

    if header["input_kind"] == "bytes":
        return [_json_byte_entry_to_symbol(entry) for entry in symbol_table]
    return [_json_text_entry_to_symbol(entry) for entry in symbol_table]


def _json_byte_entry_to_symbol(entry: Any) -> Any:
    if isinstance(entry, list):
        return tuple(int(item) for item in entry)
    return int(entry)


def _json_text_entry_to_symbol(entry: Any) -> Any:
    if isinstance(entry, list):
        return tuple(str(item) for item in entry)
    return str(entry)


def _flatten_blocks(blocks: list[Any]) -> list[Any]:
    flat: list[Any] = []
    for block in blocks:
        if isinstance(block, tuple):
            flat.extend(block)
        else:
            flat.append(block)
    return flat


def _require_hashable(value: Any) -> None:
    try:
        hash(value)
    except TypeError as exc:
        raise TypeError("All symbols must be hashable after block grouping.") from exc
