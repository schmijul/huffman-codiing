#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <queue>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

struct Node {
    std::uint64_t weight;
    std::uint32_t symbol;
    int left;
    int right;
    bool is_leaf;
};

class BitWriter {
  public:
    void write_bit(std::uint8_t bit) {
        current_ = static_cast<std::uint8_t>((current_ << 1U) | (bit & 1U));
        ++used_bits_;
        ++bit_length_;
        if (used_bits_ == 8U) {
            bytes_.push_back(current_);
            current_ = 0U;
            used_bits_ = 0U;
        }
    }

    void write_code(const std::vector<std::uint8_t> &code) {
        for (std::uint8_t bit : code) {
            write_bit(bit);
        }
    }

    py::bytes finish() {
        if (used_bits_ != 0U) {
            current_ <<= static_cast<std::uint8_t>(8U - used_bits_);
            bytes_.push_back(current_);
            current_ = 0U;
            used_bits_ = 0U;
        }
        return py::bytes(reinterpret_cast<const char *>(bytes_.data()), bytes_.size());
    }

    std::size_t bit_length() const { return bit_length_; }

  private:
    std::vector<std::uint8_t> bytes_;
    std::uint8_t current_ = 0U;
    std::uint8_t used_bits_ = 0U;
    std::size_t bit_length_ = 0U;
};

class BitReader {
  public:
    BitReader(const std::string &data, std::size_t bit_length)
        : data_(reinterpret_cast<const std::uint8_t *>(data.data())),
          byte_length_(data.size()),
          bit_length_(bit_length) {}

    std::uint8_t read_bit() {
        if (consumed_bits_ >= bit_length_) {
            throw std::runtime_error("Compressed payload ended before decoding finished.");
        }

        const std::size_t byte_index = consumed_bits_ / 8U;
        if (byte_index >= byte_length_) {
            throw std::runtime_error("Compressed payload is truncated.");
        }

        const std::size_t bit_index = 7U - (consumed_bits_ % 8U);
        ++consumed_bits_;
        return static_cast<std::uint8_t>((data_[byte_index] >> bit_index) & 1U);
    }

  private:
    const std::uint8_t *data_;
    std::size_t byte_length_;
    std::size_t bit_length_;
    std::size_t consumed_bits_ = 0U;
};

std::vector<std::uint32_t> bytes_to_symbols(const std::string &data) {
    std::vector<std::uint32_t> symbols;
    symbols.reserve(data.size());
    for (unsigned char byte : data) {
        symbols.push_back(static_cast<std::uint32_t>(byte));
    }
    return symbols;
}

int build_huffman_tree(const std::vector<std::uint64_t> &weights, std::vector<Node> &nodes) {
    struct QueueEntry {
        std::uint64_t weight;
        int index;
        bool operator>(const QueueEntry &other) const {
            if (weight != other.weight) {
                return weight > other.weight;
            }
            return index > other.index;
        }
    };

    std::priority_queue<QueueEntry, std::vector<QueueEntry>, std::greater<QueueEntry>> queue;
    nodes.clear();
    nodes.reserve(weights.size() * 2U + 1U);

    for (std::size_t symbol = 0; symbol < weights.size(); ++symbol) {
        if (weights[symbol] == 0U) {
            continue;
        }
        nodes.push_back(
            Node{weights[symbol], static_cast<std::uint32_t>(symbol), -1, -1, true});
        queue.push(QueueEntry{weights[symbol], static_cast<int>(nodes.size() - 1)});
    }

    if (queue.empty()) {
        throw std::runtime_error("Cannot build a Huffman tree for an empty alphabet.");
    }

    if (queue.size() == 1U) {
        return queue.top().index;
    }

    while (queue.size() > 1U) {
        const QueueEntry first = queue.top();
        queue.pop();
        const QueueEntry second = queue.top();
        queue.pop();

        nodes.push_back(Node{
            first.weight + second.weight,
            0U,
            first.index,
            second.index,
            false,
        });
        queue.push(QueueEntry{nodes.back().weight, static_cast<int>(nodes.size() - 1)});
    }

    return queue.top().index;
}

void build_code_table(
    const std::vector<Node> &nodes,
    int index,
    std::vector<std::uint8_t> &path,
    std::vector<std::vector<std::uint8_t>> &codes) {
    const Node &node = nodes[static_cast<std::size_t>(index)];
    if (node.is_leaf) {
        codes[node.symbol] = path;
        return;
    }

    path.push_back(0U);
    build_code_table(nodes, node.left, path, codes);
    path.back() = 1U;
    build_code_table(nodes, node.right, path, codes);
    path.pop_back();
}

void serialize_tree_recursive(
    const std::vector<Node> &nodes,
    int index,
    std::vector<std::uint8_t> &out) {
    const Node &node = nodes[static_cast<std::size_t>(index)];
    if (node.is_leaf) {
        out.push_back(1U);
        const std::uint32_t symbol = node.symbol;
        out.push_back(static_cast<std::uint8_t>(symbol & 0xFFU));
        out.push_back(static_cast<std::uint8_t>((symbol >> 8U) & 0xFFU));
        out.push_back(static_cast<std::uint8_t>((symbol >> 16U) & 0xFFU));
        out.push_back(static_cast<std::uint8_t>((symbol >> 24U) & 0xFFU));
        return;
    }

    out.push_back(0U);
    serialize_tree_recursive(nodes, node.left, out);
    serialize_tree_recursive(nodes, node.right, out);
}

py::bytes serialize_tree(const std::vector<Node> &nodes, int root_index) {
    std::vector<std::uint8_t> out;
    out.reserve(nodes.size() * 3U);
    serialize_tree_recursive(nodes, root_index, out);
    return py::bytes(reinterpret_cast<const char *>(out.data()), out.size());
}

int deserialize_tree_recursive(
    const std::string &blob,
    std::size_t &offset,
    std::vector<Node> &nodes) {
    if (offset >= blob.size()) {
        throw std::runtime_error("Serialized Huffman tree is truncated.");
    }

    const std::uint8_t tag = static_cast<std::uint8_t>(blob[offset++]);
    if (tag == 1U) {
        if (offset + 4U > blob.size()) {
            throw std::runtime_error("Serialized Huffman tree leaf is truncated.");
        }
        const std::uint32_t symbol =
            static_cast<std::uint32_t>(static_cast<unsigned char>(blob[offset])) |
            (static_cast<std::uint32_t>(static_cast<unsigned char>(blob[offset + 1U])) << 8U) |
            (static_cast<std::uint32_t>(static_cast<unsigned char>(blob[offset + 2U])) << 16U) |
            (static_cast<std::uint32_t>(static_cast<unsigned char>(blob[offset + 3U])) << 24U);
        offset += 4U;
        nodes.push_back(Node{0U, symbol, -1, -1, true});
        return static_cast<int>(nodes.size() - 1);
    }
    if (tag != 0U) {
        throw std::runtime_error("Serialized Huffman tree contains an invalid tag.");
    }

    const int left = deserialize_tree_recursive(blob, offset, nodes);
    const int right = deserialize_tree_recursive(blob, offset, nodes);
    nodes.push_back(Node{0U, 0U, left, right, false});
    return static_cast<int>(nodes.size() - 1);
}

int deserialize_tree(const std::string &blob, std::vector<Node> &nodes) {
    nodes.clear();
    nodes.reserve(blob.size() / 2U + 1U);
    std::size_t offset = 0U;
    const int root = deserialize_tree_recursive(blob, offset, nodes);
    if (offset != blob.size()) {
        throw std::runtime_error("Serialized Huffman tree has trailing data.");
    }
    return root;
}

std::vector<std::uint32_t> decode_with_tree(
    const std::string &payload,
    std::size_t bit_length,
    const std::vector<Node> &nodes,
    int root_index,
    std::size_t output_count) {
    std::vector<std::uint32_t> decoded;
    decoded.reserve(output_count);

    const Node &root = nodes[static_cast<std::size_t>(root_index)];
    if (root.is_leaf) {
        decoded.assign(output_count, root.symbol);
        return decoded;
    }

    BitReader reader(payload, bit_length);
    for (std::size_t i = 0; i < output_count; ++i) {
        int index = root_index;
        while (!nodes[static_cast<std::size_t>(index)].is_leaf) {
            const std::uint8_t bit = reader.read_bit();
            index = bit == 0U ? nodes[static_cast<std::size_t>(index)].left
                              : nodes[static_cast<std::size_t>(index)].right;
        }
        decoded.push_back(nodes[static_cast<std::size_t>(index)].symbol);
    }
    return decoded;
}

std::vector<std::uint64_t> count_frequencies(
    const std::vector<std::uint32_t> &symbols,
    std::size_t alphabet_size) {
    std::vector<std::uint64_t> counts(alphabet_size, 0U);
    for (std::uint32_t symbol : symbols) {
        if (symbol >= alphabet_size) {
            throw std::runtime_error("Symbol exceeds the declared alphabet size.");
        }
        ++counts[symbol];
    }
    return counts;
}

py::tuple static_encode_symbols(
    const std::vector<std::uint32_t> &symbols,
    std::size_t alphabet_size,
    const std::vector<std::uint64_t> &weights) {
    if (alphabet_size == 0U && !symbols.empty()) {
        throw std::runtime_error("alphabet_size must be positive when data is non-empty.");
    }
    if (!weights.empty() && weights.size() != alphabet_size) {
        throw std::runtime_error("weights must either be empty or match alphabet_size.");
    }

    const std::vector<std::uint64_t> effective_weights =
        weights.empty() ? count_frequencies(symbols, alphabet_size) : weights;

    std::vector<Node> nodes;
    const int root = build_huffman_tree(effective_weights, nodes);
    std::vector<std::vector<std::uint8_t>> codes(alphabet_size);
    std::vector<std::uint8_t> path;
    build_code_table(nodes, root, path, codes);

    BitWriter writer;
    if (!nodes[static_cast<std::size_t>(root)].is_leaf) {
        for (std::uint32_t symbol : symbols) {
            writer.write_code(codes[symbol]);
        }
    }

    return py::make_tuple(writer.finish(), writer.bit_length(), serialize_tree(nodes, root));
}

py::tuple adaptive_encode_symbols(
    const std::vector<std::uint32_t> &symbols,
    std::size_t alphabet_size,
    std::size_t rebuild_interval) {
    if (alphabet_size == 0U && !symbols.empty()) {
        throw std::runtime_error("alphabet_size must be positive when data is non-empty.");
    }
    if (rebuild_interval == 0U) {
        throw std::runtime_error("rebuild_interval must be positive.");
    }

    std::vector<std::uint64_t> counts(alphabet_size, 1U);
    std::vector<Node> nodes;
    int root = build_huffman_tree(counts, nodes);
    std::vector<std::vector<std::uint8_t>> codes(alphabet_size);
    std::vector<std::uint8_t> path;
    build_code_table(nodes, root, path, codes);

    BitWriter writer;
    for (std::size_t i = 0; i < symbols.size(); ++i) {
        const std::uint32_t symbol = symbols[i];
        if (symbol >= alphabet_size) {
            throw std::runtime_error("Symbol exceeds the declared alphabet size.");
        }
        if (!nodes[static_cast<std::size_t>(root)].is_leaf) {
            writer.write_code(codes[symbol]);
        }
        ++counts[symbol];
        if ((i + 1U) % rebuild_interval == 0U) {
            root = build_huffman_tree(counts, nodes);
            codes.assign(alphabet_size, {});
            path.clear();
            build_code_table(nodes, root, path, codes);
        }
    }

    return py::make_tuple(writer.finish(), writer.bit_length());
}

std::vector<std::uint32_t> adaptive_decode_symbols(
    const std::string &payload,
    std::size_t bit_length,
    std::size_t alphabet_size,
    std::size_t output_count,
    std::size_t rebuild_interval) {
    if (output_count == 0U) {
        return {};
    }
    if (alphabet_size == 0U) {
        throw std::runtime_error("alphabet_size must be positive for non-empty output.");
    }
    if (rebuild_interval == 0U) {
        throw std::runtime_error("rebuild_interval must be positive.");
    }

    std::vector<std::uint64_t> counts(alphabet_size, 1U);
    std::vector<Node> nodes;
    int root = build_huffman_tree(counts, nodes);
    BitReader reader(payload, bit_length);
    std::vector<std::uint32_t> decoded;
    decoded.reserve(output_count);

    for (std::size_t i = 0; i < output_count; ++i) {
        std::uint32_t symbol = 0U;
        const Node &root_node = nodes[static_cast<std::size_t>(root)];
        if (root_node.is_leaf) {
            symbol = root_node.symbol;
        } else {
            int index = root;
            while (!nodes[static_cast<std::size_t>(index)].is_leaf) {
                const std::uint8_t bit = reader.read_bit();
                index = bit == 0U ? nodes[static_cast<std::size_t>(index)].left
                                  : nodes[static_cast<std::size_t>(index)].right;
            }
            symbol = nodes[static_cast<std::size_t>(index)].symbol;
        }
        decoded.push_back(symbol);
        ++counts[symbol];
        if ((i + 1U) % rebuild_interval == 0U) {
            root = build_huffman_tree(counts, nodes);
        }
    }
    return decoded;
}

py::bytes symbols_to_bytes(const std::vector<std::uint32_t> &symbols) {
    std::string out;
    out.resize(symbols.size());
    for (std::size_t i = 0; i < symbols.size(); ++i) {
        if (symbols[i] > 255U) {
            throw std::runtime_error("Decoded byte symbol is out of range.");
        }
        out[i] = static_cast<char>(symbols[i]);
    }
    return py::bytes(out);
}

}  // namespace

PYBIND11_MODULE(_native, m) {
    m.doc() = "Native Huffman encoder/decoder core";

    m.def(
        "static_encode_ids",
        [](const std::vector<std::uint32_t> &symbols,
           std::size_t alphabet_size,
           const std::vector<std::uint64_t> &weights) {
            return static_encode_symbols(symbols, alphabet_size, weights);
        },
        py::arg("symbols"),
        py::arg("alphabet_size"),
        py::arg("weights") = std::vector<std::uint64_t>{});

    m.def(
        "static_decode_ids",
        [](const std::string &payload,
           std::size_t bit_length,
           const std::string &tree_blob,
           std::size_t output_count) {
            std::vector<Node> nodes;
            const int root = deserialize_tree(tree_blob, nodes);
            return decode_with_tree(payload, bit_length, nodes, root, output_count);
        },
        py::arg("payload"),
        py::arg("bit_length"),
        py::arg("tree_blob"),
        py::arg("output_count"));

    m.def(
        "static_encode_bytes",
        [](const std::string &payload, const std::vector<std::uint64_t> &weights) {
            return static_encode_symbols(bytes_to_symbols(payload), 256U, weights);
        },
        py::arg("payload"),
        py::arg("weights") = std::vector<std::uint64_t>{});

    m.def(
        "static_decode_bytes",
        [](const std::string &payload,
           std::size_t bit_length,
           const std::string &tree_blob,
           std::size_t output_count) {
            std::vector<Node> nodes;
            const int root = deserialize_tree(tree_blob, nodes);
            return symbols_to_bytes(decode_with_tree(payload, bit_length, nodes, root, output_count));
        },
        py::arg("payload"),
        py::arg("bit_length"),
        py::arg("tree_blob"),
        py::arg("output_count"));

    m.def(
        "adaptive_encode_ids",
        [](const std::vector<std::uint32_t> &symbols,
           std::size_t alphabet_size,
           std::size_t rebuild_interval) {
            return adaptive_encode_symbols(symbols, alphabet_size, rebuild_interval);
        },
        py::arg("symbols"),
        py::arg("alphabet_size"),
        py::arg("rebuild_interval"));

    m.def(
        "adaptive_decode_ids",
        [](const std::string &payload,
           std::size_t bit_length,
           std::size_t alphabet_size,
           std::size_t output_count,
           std::size_t rebuild_interval) {
            return adaptive_decode_symbols(
                payload, bit_length, alphabet_size, output_count, rebuild_interval);
        },
        py::arg("payload"),
        py::arg("bit_length"),
        py::arg("alphabet_size"),
        py::arg("output_count"),
        py::arg("rebuild_interval"));

    m.def(
        "adaptive_encode_bytes",
        [](const std::string &payload, std::size_t rebuild_interval) {
            return adaptive_encode_symbols(bytes_to_symbols(payload), 256U, rebuild_interval);
        },
        py::arg("payload"),
        py::arg("rebuild_interval"));

    m.def(
        "adaptive_decode_bytes",
        [](const std::string &payload,
           std::size_t bit_length,
           std::size_t output_count,
           std::size_t rebuild_interval) {
            return symbols_to_bytes(
                adaptive_decode_symbols(payload, bit_length, 256U, output_count, rebuild_interval));
        },
        py::arg("payload"),
        py::arg("bit_length"),
        py::arg("output_count"),
        py::arg("rebuild_interval"));
}
