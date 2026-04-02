# huffman

`huffman` is a Python package with a C++17 core for Huffman encoding and decoding.

## Features

- `from huffman import encode, decode`
- Static and adaptive Huffman coding
- Block-wise coding through `block_size`
- Self-describing `EncodedData` objects with `to_bytes()` / `from_bytes()`
- Support for `bytes`, `str`, and generic Python sequences

## Install

```bash
python3 -m pip install .
```

## Usage

```python
from huffman import decode, encode

encoded = encode(b"banana bandana")
decoded = decode(encoded)

assert decoded == b"banana bandana"
```

```python
from huffman import encode

encoded = encode(
    "mississippi",
    prob_model={"i": 10, "s": 8, "p": 4, "m": 2},
)
```

```python
from huffman import decode, encode

encoded = encode([1, 2, 1, 2, 3, 3, 3, 1], mode="adaptive", block_size=2)
decoded = decode(encoded)
```

```python
from huffman import EncodedData, decode, encode

encoded = encode(["red", "blue", "red", "green"], block_size=2)
blob = encoded.to_bytes()
restored = EncodedData.from_bytes(blob)

assert decode(restored) == ["red", "blue", "red", "green"]
```

## Notes

- `block_size > 1` groups adjacent symbols into blocks before Huffman coding.
- `prob_model` is only valid in `mode="static"`, expects positive integer weights, and may only contain symbols or blocks that actually appear in `data`.
- `decode()` accepts either an `EncodedData` instance or the raw bytes from `EncodedData.to_bytes()`.
- Generic sequence symbol tables are serialized with `pickle`, so only decode trusted payloads for that mode.
