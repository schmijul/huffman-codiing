import pytest


from huffman import EncodedData, decode, encode  # noqa: E402


def assert_roundtrip(data, **kwargs):
    encoded = encode(data, **kwargs)
    assert isinstance(encoded, EncodedData)
    decoded = decode(encoded)
    assert decoded == data


def test_encode_decode_bytes_roundtrip_static_default():
    assert_roundtrip(b"banana_bandana")


def test_encode_decode_string_roundtrip_static_default():
    assert_roundtrip("mississippi river")


def test_encode_decode_generic_sequence_roundtrip_static_default():
    data = ["A", "B", "A", "C", "A", "D", "A"]
    assert_roundtrip(data)


def test_encode_decode_tuple_roundtrip_static_default():
    data = ("A", "B", "A", "C", "A", "D", "A")
    assert_roundtrip(data)


def test_encode_decode_bytes_roundtrip_with_block_size_two():
    assert_roundtrip(b"to_be_or_not_to_be", block_size=2)


def test_encode_decode_generic_sequence_roundtrip_with_block_size_three():
    data = ["red", "green", "blue", "red", "green", "blue", "red"]
    assert_roundtrip(data, block_size=3)


def test_encode_decode_odd_length_sequence_with_block_size_two():
    data = ["x", "y", "x", "z", "x"]
    assert_roundtrip(data, block_size=2)


def test_encode_decode_with_explicit_probability_model():
    data = ["a", "b", "a", "c", "a", "b", "a"]
    prob_model = {"a": 10, "b": 3, "c": 1}
    assert_roundtrip(data, prob_model=prob_model)


def test_encode_decode_adaptive_mode_roundtrip_bytes():
    assert_roundtrip(b"abracadabra abracadabra", mode="adaptive")


def test_encode_accepts_empty_input():
    assert_roundtrip(b"")


def test_decode_accepts_self_describing_blob():
    encoded = encode(["a", "b", "a", "c"])
    assert decode(encoded.to_bytes()) == ["a", "b", "a", "c"]


def test_encoded_data_can_be_rehydrated_from_bytes():
    encoded = encode("bananarama", block_size=2)
    restored = EncodedData.from_bytes(encoded.to_bytes())
    assert restored.mode == "static"
    assert restored.block_size == 2
    assert restored.input_kind == "str"
    assert decode(restored) == "bananarama"


@pytest.mark.parametrize("block_size", [0, -1])
def test_encode_rejects_invalid_block_size(block_size):
    with pytest.raises((ValueError, TypeError)):
        encode(b"abc", block_size=block_size)


def test_encode_rejects_unknown_mode():
    with pytest.raises((ValueError, TypeError)):
        encode(b"abc", mode="unsupported")


def test_encode_rejects_probability_model_in_adaptive_mode():
    with pytest.raises((ValueError, TypeError)):
        encode(b"abc", mode="adaptive", prob_model={97: 1})


def test_encode_rejects_probability_model_with_unknown_symbols():
    with pytest.raises((ValueError, TypeError)):
        encode(["a", "b", "a"], prob_model={"a": 2, "c": 1})
