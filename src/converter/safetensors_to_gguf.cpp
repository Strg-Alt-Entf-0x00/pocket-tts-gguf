#include "pocket_tts/converter.hpp"

#include <ggml.h>
#include <gguf.h>
#include <yyjson.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pocket_tts {
namespace {

constexpr std::uint64_t max_header_size = 64U * 1024U * 1024U;

struct tensor_data {
    std::string name;
    std::vector<std::int64_t> shape;
    std::vector<std::uint8_t> bytes;
    ggml_type type = GGML_TYPE_F32;
};

struct tensor_range {
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
};

struct inferred_architecture {
    std::uint32_t sample_rate = 24000;
    float frame_rate = 12.5F;
    std::uint32_t latent_dimension = 32;
    std::uint32_t flow_num_layers = 0;
    std::uint32_t flow_d_model = 0;
    std::uint32_t flow_attn_dim = 0;
    std::uint32_t flow_num_heads = 0;
    std::uint32_t flow_num_kv_heads = 0;
    std::uint32_t flow_ffn_dim = 0;
    std::uint32_t flow_vocab_size = 0;
    std::uint32_t flow_conditioner_rank = 0;
    std::uint32_t flow_z_dim = 0;
    std::uint32_t flow_depth = 0;
    std::uint32_t flow_dim = 0;
    std::string flow_type = "lsd";
    bool insert_bos_before_voice = false;
    bool has_voice_cloning = false;
    std::uint32_t mimi_decoder_num_layers = 0;
    std::uint32_t mimi_decoder_d_model = 0;
    std::uint32_t mimi_decoder_num_heads = 0;
    std::uint32_t mimi_decoder_ffn_dim = 0;
    std::uint32_t mimi_decoder_context = 250;
    std::uint32_t mimi_encoder_num_layers = 0;
    std::uint32_t mimi_encoder_d_model = 0;
    std::uint32_t mimi_encoder_num_heads = 0;
    std::uint32_t mimi_encoder_ffn_dim = 0;
    std::uint32_t mimi_downsample_out_dim = 0;
};

struct language_defaults {
    std::string canonical_name;
    float default_temperature = 0.3F;
    float default_eos_threshold = -4.0F;
    bool remove_semicolons = false;
};

struct gguf_deleter {
    void operator()(gguf_context* context) const noexcept {
        gguf_free(context);
    }
};

struct ggml_deleter {
    void operator()(ggml_context* context) const noexcept {
        ggml_free(context);
    }
};

using gguf_ptr = std::unique_ptr<gguf_context, gguf_deleter>;
using ggml_ptr = std::unique_ptr<ggml_context, ggml_deleter>;

std::string to_lower_ascii(std::string_view input) {
    std::string out(input);
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::uint64_t read_u64_le(std::istream& input) {
    std::array<unsigned char, 8> bytes{};
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!input) {
        throw std::runtime_error("Could not read the Safetensors header length.");
    }

    std::uint64_t value = 0;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        value |= static_cast<std::uint64_t>(bytes[i]) << (i * 8U);
    }
    return value;
}

ggml_type parse_tensor_type(const char* dtype) {
    if (dtype == nullptr) {
        throw std::runtime_error("A tensor is missing its dtype.");
    }

    const std::string_view type_name(dtype);
    if (type_name == "BF16") {
        return GGML_TYPE_BF16;
    }
    if (type_name == "F16") {
        return GGML_TYPE_F16;
    }
    if (type_name == "F32") {
        return GGML_TYPE_F32;
    }
    if (type_name == "I8") {
        return GGML_TYPE_I8;
    }
    if (type_name == "I16") {
        return GGML_TYPE_I16;
    }
    if (type_name == "I32") {
        return GGML_TYPE_I32;
    }

    throw std::runtime_error("Unsupported Safetensors dtype: " + std::string(type_name));
}

ggml_type target_ggml_type(QuantizationType quantization) {
    switch (quantization) {
    case QuantizationType::None:
        return GGML_TYPE_COUNT;
    case QuantizationType::F16:
        return GGML_TYPE_F16;
    case QuantizationType::Q8_0:
        return GGML_TYPE_Q8_0;
    case QuantizationType::Q6_K:
        return GGML_TYPE_Q6_K;
    case QuantizationType::Q4_K:
        return GGML_TYPE_Q4_K;
    }
    throw std::invalid_argument("Unsupported quantization type.");
}

std::uint64_t checked_element_count(const std::vector<std::int64_t>& shape) {
    std::uint64_t count = 1;
    for (const auto dimension : shape) {
        if (dimension <= 0 ||
            count > std::numeric_limits<std::uint64_t>::max() /
                        static_cast<std::uint64_t>(dimension)) {
            throw std::runtime_error("Invalid or overflowing tensor dimensions.");
        }
        count *= static_cast<std::uint64_t>(dimension);
    }
    return count;
}

bool parse_indexed_layer(
    std::string_view name,
    std::string_view prefix,
    std::uint32_t& layer_index) {
    if (!name.starts_with(prefix)) {
        return false;
    }
    const std::string_view rest = name.substr(prefix.size());
    const std::size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0) {
        return false;
    }
    std::uint64_t parsed = 0;
    for (std::size_t i = 0; i < dot; ++i) {
        const unsigned char c = static_cast<unsigned char>(rest[i]);
        if (c < '0' || c > '9') {
            return false;
        }
        parsed = parsed * 10U + static_cast<std::uint64_t>(c - '0');
        if (parsed > 10000U) {
            return false;
        }
    }
    layer_index = static_cast<std::uint32_t>(parsed);
    return true;
}

// Following Kyutai's Pocket TTS quantization guidance: quantize only the 2D
// Flow LM transformer attention (in_proj, out_proj) and FFN (linear1, linear2)
// matrices, keeping flow_net, embeddings, norms, biases, and all Mimi tensors
// in their original high precision.
bool is_quantizable_pocket_tts_tensor(const tensor_data& tensor) {
    if (tensor.shape.size() != 2) {
        return false;
    }
    if (tensor.type != GGML_TYPE_F32 &&
        tensor.type != GGML_TYPE_BF16 &&
        tensor.type != GGML_TYPE_F16) {
        return false;
    }
    std::uint32_t layer_index = 0;
    constexpr std::string_view kPrefix = "flow_lm.transformer.layers.";
    if (!parse_indexed_layer(tensor.name, kPrefix, layer_index)) {
        return false;
    }
    const std::size_t dot = tensor.name.find('.', kPrefix.size());
    if (dot == std::string::npos) {
        return false;
    }
    const std::string_view suffix = std::string_view(tensor.name).substr(dot + 1);
    return suffix == "self_attn.in_proj.weight" ||
           suffix == "self_attn.out_proj.weight" ||
           suffix == "linear1.weight" ||
           suffix == "linear2.weight";
}

void decode_tensor_to_f32(const tensor_data& tensor, std::vector<float>& output) {
    const std::size_t count = static_cast<std::size_t>(checked_element_count(tensor.shape));
    output.resize(count);
    if (tensor.type == GGML_TYPE_F32) {
        std::memcpy(output.data(), tensor.bytes.data(), count * sizeof(float));
        return;
    }
    if (tensor.type == GGML_TYPE_BF16) {
        const auto* src = reinterpret_cast<const std::uint16_t*>(tensor.bytes.data());
        for (std::size_t i = 0; i < count; ++i) {
            const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16U;
            float value = 0.0F;
            std::memcpy(&value, &bits, sizeof(float));
            output[i] = value;
        }
        return;
    }
    if (tensor.type == GGML_TYPE_F16) {
        const auto* src = reinterpret_cast<const ggml_fp16_t*>(tensor.bytes.data());
        ggml_fp16_to_fp32_row(src, output.data(), static_cast<int64_t>(count));
        return;
    }
    throw std::runtime_error("Cannot dequantize unsupported source tensor type: " + tensor.name);
}

bool quantize_tensor_in_place(tensor_data& tensor, ggml_type dst_type) {
    if (dst_type == GGML_TYPE_COUNT || tensor.type == dst_type) {
        return false;
    }
    if (tensor.shape.size() != 2) {
        return false;
    }
    const std::int64_t nrows = tensor.shape[0];
    const std::int64_t n_per_row = tensor.shape[1];
    const std::int64_t block_size = ggml_blck_size(dst_type);
    if (block_size <= 0 || n_per_row <= 0 || nrows <= 0 || (n_per_row % block_size) != 0) {
        return false;
    }

    std::vector<float> f32_values;
    decode_tensor_to_f32(tensor, f32_values);

    const std::size_t row_bytes = ggml_row_size(dst_type, n_per_row);
    if (row_bytes == 0 ||
        static_cast<std::uint64_t>(nrows) >
            std::numeric_limits<std::size_t>::max() / row_bytes) {
        throw std::runtime_error("Quantized tensor byte size overflow: " + tensor.name);
    }
    std::vector<std::uint8_t> quantized(static_cast<std::size_t>(nrows) * row_bytes);

    if (dst_type == GGML_TYPE_F16) {
        auto* dst = reinterpret_cast<ggml_fp16_t*>(quantized.data());
        ggml_fp32_to_fp16_row(f32_values.data(), dst, static_cast<int64_t>(f32_values.size()));
    } else {
        const std::size_t written = ggml_quantize_chunk(
            dst_type,
            f32_values.data(),
            quantized.data(),
            0,
            nrows,
            n_per_row,
            nullptr);
        if (written != quantized.size()) {
            throw std::runtime_error(
                "GGML quantization produced an unexpected byte count for tensor: " + tensor.name);
        }
    }

    tensor.bytes = std::move(quantized);
    tensor.type = dst_type;
    return true;
}

language_defaults resolve_language_defaults(const std::string& language_hint) {
    const std::string lower = to_lower_ascii(language_hint);
    if (lower.empty()) {
        return {};
    }
    if (lower == "en" || lower == "english" || lower == "english_2026-10" ||
        lower == "english_2026-09_24l") {
        return {"english", 0.3F, -4.0F, false};
    }
    if (lower == "english_2m_2026-10" || lower == "en_2m" || lower == "2m") {
        return {"english_2m_2026-10", 0.3F, -1.0F, false};
    }
    if (lower == "english_7m_2026-10" || lower == "en_7m" || lower == "7m") {
        return {"english_7m_2026-10", 0.3F, -1.0F, false};
    }
    if (lower == "english_18m_2026-10" || lower == "en_18m" || lower == "18m") {
        return {"english_18m_2026-10", 0.3F, -1.0F, false};
    }
    if (lower == "de" || lower == "german" || lower == "german_24l") {
        return {"german", 0.3F, -4.0F, true};
    }
    if (lower == "fr" || lower == "french") {
        return {"french", 0.3F, -4.0F, true};
    }
    if (lower == "es" || lower == "spanish") {
        return {"spanish", 0.3F, -4.0F, false};
    }
    if (lower == "it" || lower == "italian") {
        return {"italian", 0.3F, -4.0F, false};
    }
    if (lower == "pt" || lower == "portuguese") {
        return {"portuguese", 0.3F, -4.0F, false};
    }
    if (lower == "nl" || lower == "dutch") {
        return {"dutch", 0.3F, -4.0F, false};
    }
    throw std::invalid_argument(
        "Unsupported Pocket TTS language hint: " + language_hint +
        " (expected english, german, french, spanish, italian, portuguese, dutch, "
        "english_2m_2026-10, english_7m_2026-10, or english_18m_2026-10).");
}

inferred_architecture infer_architecture(const std::vector<tensor_data>& tensors) {
    std::unordered_map<std::string_view, const tensor_data*> by_name;
    by_name.reserve(tensors.size());
    for (const auto& t : tensors) {
        by_name.emplace(t.name, &t);
    }

    auto find_tensor = [&](std::string_view name) -> const tensor_data* {
        const auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : it->second;
    };

    const tensor_data* bos_emb = find_tensor("flow_lm.bos_emb");
    if (bos_emb == nullptr) {
        throw std::runtime_error("Checkpoint is missing flow_lm.bos_emb.");
    }
    const auto latent_dimension = checked_element_count(bos_emb->shape);
    if (latent_dimension > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("Flow LM latent dimension exceeds GGUF metadata limits.");
    }

    inferred_architecture arch;
    arch.latent_dimension = static_cast<std::uint32_t>(latent_dimension);

    if (const tensor_data* input_linear = find_tensor("flow_lm.input_linear.weight")) {
        if (input_linear->shape.size() == 2) {
            arch.flow_d_model = static_cast<std::uint32_t>(input_linear->shape[0]);
        }
    }
    if (const tensor_data* embed = find_tensor("flow_lm.conditioner.embed.weight")) {
        if (embed->shape.size() == 2) {
            arch.flow_vocab_size = static_cast<std::uint32_t>(embed->shape[0]);
            if (find_tensor("flow_lm.conditioner.proj.weight") != nullptr) {
                arch.flow_conditioner_rank = static_cast<std::uint32_t>(embed->shape[1]);
            } else if (arch.flow_d_model == 0) {
                arch.flow_d_model = static_cast<std::uint32_t>(embed->shape[1]);
            }
        }
    }
    if (const tensor_data* cond_proj = find_tensor("flow_lm.conditioner.proj.weight")) {
        if (cond_proj->shape.size() == 2) {
            if (arch.flow_d_model == 0) {
                arch.flow_d_model = static_cast<std::uint32_t>(cond_proj->shape[0]);
            }
            arch.flow_conditioner_rank = static_cast<std::uint32_t>(cond_proj->shape[1]);
        }
    }
    if (const tensor_data* z_proj = find_tensor("flow_lm.z_proj.weight")) {
        if (z_proj->shape.size() == 2) {
            arch.flow_z_dim = static_cast<std::uint32_t>(z_proj->shape[0]);
        }
    }
    if (const tensor_data* cond_embed = find_tensor("flow_lm.flow_net.cond_embed.weight")) {
        if (cond_embed->shape.size() == 2) {
            arch.flow_dim = static_cast<std::uint32_t>(cond_embed->shape[0]);
        }
    }

    arch.insert_bos_before_voice = find_tensor("flow_lm.bos_before_voice") != nullptr;
    arch.has_voice_cloning =
        find_tensor("flow_lm.speaker_proj_weight") != nullptr &&
        find_tensor("mimi.encoder.model.0.conv.weight") != nullptr;

    bool has_time_0 = false;
    bool has_time_1 = false;
    std::uint32_t layer0_in_proj_out = 0;
    std::uint32_t layer0_out_proj_in = 0;
    for (const auto& t : tensors) {
        std::uint32_t idx = 0;
        if (parse_indexed_layer(t.name, "flow_lm.transformer.layers.", idx)) {
            arch.flow_num_layers = std::max(arch.flow_num_layers, idx + 1U);
            if (idx == 0 && t.shape.size() == 2) {
                if (t.name.ends_with(".self_attn.in_proj.weight")) {
                    layer0_in_proj_out = static_cast<std::uint32_t>(t.shape[0]);
                    if (arch.flow_d_model == 0) {
                        arch.flow_d_model = static_cast<std::uint32_t>(t.shape[1]);
                    }
                } else if (t.name.ends_with(".self_attn.out_proj.weight")) {
                    layer0_out_proj_in = static_cast<std::uint32_t>(t.shape[1]);
                }
            }
            if (arch.flow_ffn_dim == 0 &&
                t.name.ends_with(".linear1.weight") &&
                t.shape.size() == 2) {
                arch.flow_ffn_dim = static_cast<std::uint32_t>(t.shape[0]);
            }
            if (arch.flow_d_model == 0 &&
                t.name.ends_with(".linear1.weight") &&
                t.shape.size() == 2) {
                arch.flow_d_model = static_cast<std::uint32_t>(t.shape[1]);
            }
        } else if (parse_indexed_layer(t.name, "flow_lm.flow_net.res_blocks.", idx)) {
            arch.flow_depth = std::max(arch.flow_depth, idx + 1U);
        } else if (parse_indexed_layer(t.name, "mimi.decoder_transformer.transformer.layers.", idx)) {
            arch.mimi_decoder_num_layers = std::max(arch.mimi_decoder_num_layers, idx + 1U);
            if (arch.mimi_decoder_ffn_dim == 0 &&
                t.name.ends_with(".linear1.weight") &&
                t.shape.size() == 2) {
                arch.mimi_decoder_ffn_dim = static_cast<std::uint32_t>(t.shape[0]);
                arch.mimi_decoder_d_model = static_cast<std::uint32_t>(t.shape[1]);
            }
        } else if (parse_indexed_layer(t.name, "mimi.encoder_transformer.transformer.layers.", idx)) {
            arch.mimi_encoder_num_layers = std::max(arch.mimi_encoder_num_layers, idx + 1U);
            if (arch.mimi_encoder_ffn_dim == 0 &&
                t.name.ends_with(".linear1.weight") &&
                t.shape.size() == 2) {
                arch.mimi_encoder_ffn_dim = static_cast<std::uint32_t>(t.shape[0]);
                arch.mimi_encoder_d_model = static_cast<std::uint32_t>(t.shape[1]);
            }
        }
        if (t.name.rfind("flow_lm.flow_net.time_embed.0.", 0) == 0) {
            has_time_0 = true;
        } else if (t.name.rfind("flow_lm.flow_net.time_embed.1.", 0) == 0) {
            has_time_1 = true;
        }
    }

    if (has_time_0 && has_time_1) {
        arch.flow_type = "lsd";
    } else if (has_time_0) {
        arch.flow_type = "flow_matching";
    } else {
        arch.flow_type = "drifting";
    }

    arch.flow_attn_dim = layer0_out_proj_in > 0 ? layer0_out_proj_in : arch.flow_d_model;
    if (arch.flow_attn_dim > 0) {
        std::uint32_t kv_dim = arch.flow_attn_dim;
        if (layer0_in_proj_out > arch.flow_attn_dim &&
            ((layer0_in_proj_out - arch.flow_attn_dim) % 2U) == 0U) {
            kv_dim = (layer0_in_proj_out - arch.flow_attn_dim) / 2U;
        }
        std::uint32_t head_dim = 64U;
        if ((arch.flow_attn_dim % 64U) != 0U || (kv_dim % 64U) != 0U) {
            head_dim = ((arch.flow_attn_dim % 32U) == 0U && (kv_dim % 32U) == 0U)
                           ? 32U
                           : std::max<std::uint32_t>(1U, std::min(arch.flow_attn_dim, kv_dim));
        }
        arch.flow_num_heads = std::max<std::uint32_t>(1U, arch.flow_attn_dim / head_dim);
        arch.flow_num_kv_heads = std::max<std::uint32_t>(1U, kv_dim / head_dim);
    }
    if (arch.mimi_decoder_d_model > 0) {
        if (arch.mimi_decoder_d_model == 128U) {
            arch.mimi_decoder_num_heads = 4U;
            arch.mimi_decoder_context = 50U;
        } else {
            arch.mimi_decoder_num_heads = (arch.mimi_decoder_d_model % 64U == 0U)
                                              ? (arch.mimi_decoder_d_model / 64U)
                                              : std::max<std::uint32_t>(1U, arch.mimi_decoder_d_model / 32U);
            arch.mimi_decoder_context = 250U;
        }
    }
    if (arch.mimi_encoder_d_model > 0) {
        arch.mimi_encoder_num_heads = (arch.mimi_encoder_d_model % 64U == 0U)
                                          ? (arch.mimi_encoder_d_model / 64U)
                                          : std::max<std::uint32_t>(1U, arch.mimi_encoder_d_model / 32U);
    }
    if (const tensor_data* ds = find_tensor("mimi.downsample.conv.conv.weight")) {
        if (ds->shape.size() == 3) {
            arch.mimi_downsample_out_dim = static_cast<std::uint32_t>(ds->shape[0]);
        }
    }

    return arch;
}

std::vector<tensor_data> read_safetensors(
    const std::filesystem::path& input_path,
    std::uint64_t& data_start,
    std::uint64_t& data_size) {
    std::error_code file_error;
    const auto file_size = std::filesystem::file_size(input_path, file_error);
    if (file_error) {
        throw std::runtime_error("Could not inspect input file: " + file_error.message());
    }
    if (file_size < sizeof(std::uint64_t)) {
        throw std::runtime_error("Input is too small to be a Safetensors file.");
    }

    std::ifstream input(input_path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Could not open input file: " + input_path.string());
    }
    struct input_close_guard {
        std::ifstream& input;
        ~input_close_guard() {
            input.close();
        }
    } close_guard{input};

    const auto header_size = read_u64_le(input);
    if (header_size == 0 || header_size > max_header_size ||
        header_size > file_size - sizeof(std::uint64_t)) {
        throw std::runtime_error("Safetensors header length is invalid or exceeds 64 MiB.");
    }

    std::string header(static_cast<std::size_t>(header_size), '\0');
    input.read(header.data(), static_cast<std::streamsize>(header.size()));
    if (!input) {
        throw std::runtime_error("Could not read the complete Safetensors header.");
    }

    std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> document(
        yyjson_read(header.data(), header.size(), YYJSON_READ_NOFLAG), &yyjson_doc_free);
    if (!document) {
        throw std::runtime_error("Safetensors header contains invalid JSON.");
    }

    const auto* root = yyjson_doc_get_root(document.get());
    if (!yyjson_is_obj(root)) {
        throw std::runtime_error("Safetensors header root must be a JSON object.");
    }

    data_start = sizeof(std::uint64_t) + header_size;
    data_size = file_size - data_start;

    std::vector<tensor_data> tensors;
    std::vector<tensor_range> ranges;
    std::set<std::string> names;
    bool has_flow_lm = false;
    bool has_mimi = false;

    yyjson_obj_iter iterator;
    yyjson_obj_iter_init(root, &iterator);
    yyjson_val* key = nullptr;
    while ((key = yyjson_obj_iter_next(&iterator)) != nullptr) {
        const char* name_value = yyjson_get_str(key);
        const auto* value = yyjson_obj_iter_get_val(key);
        if (name_value == nullptr) {
            throw std::runtime_error("Safetensors tensor name is not a string.");
        }
        const std::string name(name_value);
        if (name == "__metadata__") {
            continue;
        }
        if (!names.insert(name).second) {
            throw std::runtime_error("Duplicate tensor name in Safetensors header: " + name);
        }
        if (name.size() >= GGML_MAX_NAME) {
            throw std::runtime_error("Tensor name exceeds GGML_MAX_NAME: " + name);
        }
        if (!yyjson_is_obj(value)) {
            throw std::runtime_error("Tensor metadata must be an object: " + name);
        }

        const auto* dtype_value = yyjson_obj_get(value, "dtype");
        const auto* shape_value = yyjson_obj_get(value, "shape");
        const auto* offsets_value = yyjson_obj_get(value, "data_offsets");
        if (!yyjson_is_str(dtype_value) || !yyjson_is_arr(shape_value) ||
            !yyjson_is_arr(offsets_value) || yyjson_arr_size(offsets_value) != 2) {
            throw std::runtime_error("Tensor metadata is incomplete: " + name);
        }

        tensor_data tensor;
        tensor.name = name;
        tensor.type = parse_tensor_type(yyjson_get_str(dtype_value));
        if (yyjson_arr_size(shape_value) == 0 ||
            yyjson_arr_size(shape_value) > GGML_MAX_DIMS) {
            throw std::runtime_error("Tensor rank must be between 1 and GGML_MAX_DIMS: " + name);
        }

        yyjson_val* dimension = nullptr;
        yyjson_arr_iter shape_iterator;
        yyjson_arr_iter_init(shape_value, &shape_iterator);
        while ((dimension = yyjson_arr_iter_next(&shape_iterator)) != nullptr) {
            if (!yyjson_is_uint(dimension) ||
                yyjson_get_uint(dimension) >
                    static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                throw std::runtime_error("Tensor shape contains an invalid dimension: " + name);
            }
            tensor.shape.push_back(static_cast<std::int64_t>(yyjson_get_uint(dimension)));
        }

        auto* offsets = yyjson_arr_get(offsets_value, 0);
        auto* end_offset = yyjson_arr_get(offsets_value, 1);
        if (!yyjson_is_uint(offsets) || !yyjson_is_uint(end_offset)) {
            throw std::runtime_error("Tensor data offsets are invalid: " + name);
        }
        const auto begin = yyjson_get_uint(offsets);
        const auto end = yyjson_get_uint(end_offset);
        const auto max_stream_offset =
            static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max());
        if (begin > end || end > data_size || begin > max_stream_offset ||
            data_start > max_stream_offset - begin) {
            throw std::runtime_error("Tensor data offsets exceed the file: " + name);
        }

        const auto element_count = checked_element_count(tensor.shape);
        const auto element_size = ggml_type_size(tensor.type);
        if (ggml_blck_size(tensor.type) != 1 ||
            element_count > std::numeric_limits<std::uint64_t>::max() / element_size ||
            end - begin != element_count * element_size) {
            throw std::runtime_error("Tensor byte size does not match its shape and dtype: " + name);
        }

        if (end - begin > std::numeric_limits<std::size_t>::max() ||
            end - begin > static_cast<std::uint64_t>(
                              std::numeric_limits<std::streamsize>::max())) {
            throw std::runtime_error("Tensor data is too large for this platform: " + name);
        }
        tensor.bytes.resize(static_cast<std::size_t>(end - begin));
        input.clear();
        input.seekg(static_cast<std::streamoff>(data_start + begin), std::ios::beg);
        input.read(
            reinterpret_cast<char*>(tensor.bytes.data()),
            static_cast<std::streamsize>(tensor.bytes.size()));
        if (!input) {
            throw std::runtime_error("Could not read tensor data: " + name);
        }

        has_flow_lm = has_flow_lm || name.rfind("flow_lm.", 0) == 0;
        has_mimi = has_mimi || name.rfind("mimi.", 0) == 0;
        ranges.push_back({begin, end});
        tensors.push_back(std::move(tensor));
    }

    if (tensors.empty() || !has_flow_lm || !has_mimi) {
        throw std::runtime_error(
            "Input must contain Pocket TTS flow_lm.* and mimi.* tensors.");
    }

    std::sort(ranges.begin(), ranges.end(), [](const auto& left, const auto& right) {
        return left.begin < right.begin;
    });
    for (std::size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].begin < ranges[i - 1].end) {
            throw std::runtime_error("Safetensors tensor data ranges overlap.");
        }
    }
    return tensors;
}

} // namespace

std::string_view to_string(QuantizationType type) noexcept {
    switch (type) {
    case QuantizationType::None:
        return "none";
    case QuantizationType::F16:
        return "f16";
    case QuantizationType::Q8_0:
        return "q8_0";
    case QuantizationType::Q6_K:
        return "q6_k";
    case QuantizationType::Q4_K:
        return "q4_k";
    }
    return "none";
}

QuantizationType parse_quantization_type(std::string_view text) {
    const std::string lower = to_lower_ascii(text);
    if (lower.empty() || lower == "none" || lower == "preserve" || lower == "bf16" ||
        lower == "f32") {
        return QuantizationType::None;
    }
    if (lower == "f16" || lower == "fp16") {
        return QuantizationType::F16;
    }
    if (lower == "q8_0" || lower == "q8" || lower == "int8") {
        return QuantizationType::Q8_0;
    }
    if (lower == "q6_k" || lower == "q6k") {
        return QuantizationType::Q6_K;
    }
    if (lower == "q4_k" || lower == "q4k" || lower == "q4_k_m") {
        return QuantizationType::Q4_K;
    }
    throw std::invalid_argument(
        "Unsupported quantization type: " + std::string(text) +
        " (expected none, f16, q8_0, q6_k, or q4_k).");
}

conversion_stats convert_safetensors_to_gguf(
    const std::filesystem::path& input_path,
    const std::filesystem::path& output_path) {
    return convert_safetensors_to_gguf(input_path, output_path, ConversionOptions{});
}

conversion_stats convert_safetensors_to_gguf(
    const std::filesystem::path& input_path,
    const std::filesystem::path& output_path,
    const ConversionOptions& options) {
    const auto total_start = std::chrono::steady_clock::now();
    if (input_path.empty() || output_path.empty()) {
        throw std::runtime_error("Input and output paths must not be empty.");
    }

    const language_defaults lang_defaults = resolve_language_defaults(options.language);

    std::error_code path_error;
    const auto normalized_input = std::filesystem::weakly_canonical(input_path, path_error);
    if (path_error) {
        throw std::runtime_error("Could not resolve input path: " + path_error.message());
    }
    const auto normalized_output = std::filesystem::absolute(output_path, path_error).lexically_normal();
    if (path_error) {
        throw std::runtime_error("Could not resolve output path: " + path_error.message());
    }
    if (normalized_input == normalized_output) {
        throw std::runtime_error("Input and output paths must be different.");
    }
    const bool output_exists = std::filesystem::exists(output_path, path_error);
    if (path_error) {
        throw std::runtime_error("Could not inspect output path: " + path_error.message());
    }
    if (output_exists && !options.overwrite) {
        throw std::runtime_error("Output already exists; refusing to overwrite it.");
    }

    std::uint64_t data_start = 0;
    std::uint64_t data_size = 0;
    const auto read_start = std::chrono::steady_clock::now();
    auto tensors = read_safetensors(input_path, data_start, data_size);
    const auto read_end = std::chrono::steady_clock::now();
    const auto source_bytes = std::filesystem::file_size(input_path, path_error);
    if (path_error) {
        throw std::runtime_error("Could not inspect converted input size: " + path_error.message());
    }

    inferred_architecture arch = infer_architecture(tensors);
    if (arch.flow_type == "drifting" && lang_defaults.canonical_name == "english_2m_2026-10") {
        arch.flow_type = "pointwise";
    }

    const auto prepare_start = std::chrono::steady_clock::now();
    const ggml_type dst_quant_type = target_ggml_type(options.quantization);
    std::uint64_t quantized_count = 0;
    if (dst_quant_type != GGML_TYPE_COUNT) {
        for (auto& tensor : tensors) {
            if (is_quantizable_pocket_tts_tensor(tensor) &&
                quantize_tensor_in_place(tensor, dst_quant_type)) {
                ++quantized_count;
            }
        }
    }

    const auto metadata_size = std::max<std::size_t>(
        1024U * 1024U,
        tensors.size() * (sizeof(ggml_tensor) + 160U));
    ggml_init_params init_params{};
    init_params.mem_size = metadata_size;
    init_params.mem_buffer = nullptr;
    init_params.no_alloc = true;
    ggml_ptr tensor_context(ggml_init(init_params));
    if (!tensor_context) {
        throw std::runtime_error("Could not allocate GGML tensor metadata.");
    }

    gguf_ptr output(gguf_init_empty());
    if (!output) {
        throw std::runtime_error("Could not allocate GGUF metadata.");
    }

    const std::string model_name =
        options.model_name.empty() ? "Pocket TTS" : options.model_name;
    gguf_set_val_str(output.get(), "general.architecture", "pocket_tts");
    gguf_set_val_str(output.get(), "general.name", model_name.c_str());
    gguf_set_val_u32(output.get(), "general.quantization_version", GGML_QNT_VERSION);
    gguf_set_val_str(
        output.get(),
        "pocket_tts.quantization",
        std::string(to_string(options.quantization)).c_str());
    gguf_set_val_u32(output.get(), "pocket_tts.sample_rate", arch.sample_rate);
    gguf_set_val_f32(output.get(), "pocket_tts.frame_rate", arch.frame_rate);
    gguf_set_val_u32(output.get(), "pocket_tts.latent_dimension", arch.latent_dimension);

    if (arch.flow_num_layers > 0) {
        gguf_set_val_u32(output.get(), "pocket_tts.flow_lm.num_layers", arch.flow_num_layers);
    }
    if (arch.flow_d_model > 0) {
        gguf_set_val_u32(output.get(), "pocket_tts.flow_lm.d_model", arch.flow_d_model);
    }
    if (arch.flow_attn_dim > 0) {
        gguf_set_val_u32(output.get(), "pocket_tts.flow_lm.attn_dim", arch.flow_attn_dim);
    }
    if (arch.flow_num_heads > 0) {
        gguf_set_val_u32(output.get(), "pocket_tts.flow_lm.num_heads", arch.flow_num_heads);
    }
    if (arch.flow_num_kv_heads > 0) {
        gguf_set_val_u32(output.get(), "pocket_tts.flow_lm.num_kv_heads", arch.flow_num_kv_heads);
    }
    if (arch.flow_ffn_dim > 0) {
        gguf_set_val_u32(output.get(), "pocket_tts.flow_lm.ffn_dim", arch.flow_ffn_dim);
    }
    if (arch.flow_vocab_size > 0) {
        gguf_set_val_u32(output.get(), "pocket_tts.flow_lm.vocab_size", arch.flow_vocab_size);
    }
    if (arch.flow_conditioner_rank > 0) {
        gguf_set_val_u32(
            output.get(), "pocket_tts.flow_lm.conditioner_rank", arch.flow_conditioner_rank);
    }
    if (arch.flow_z_dim > 0) {
        gguf_set_val_u32(output.get(), "pocket_tts.flow_lm.z_dim", arch.flow_z_dim);
    }
    if (arch.flow_depth > 0) {
        gguf_set_val_u32(output.get(), "pocket_tts.flow_lm.flow_depth", arch.flow_depth);
    }
    if (arch.flow_dim > 0) {
        gguf_set_val_u32(output.get(), "pocket_tts.flow_lm.flow_dim", arch.flow_dim);
    }
    gguf_set_val_str(output.get(), "pocket_tts.flow_lm.flow_type", arch.flow_type.c_str());
    gguf_set_val_bool(
        output.get(),
        "pocket_tts.flow_lm.insert_bos_before_voice",
        arch.insert_bos_before_voice);
    gguf_set_val_bool(output.get(), "pocket_tts.has_voice_cloning", arch.has_voice_cloning);

    if (arch.mimi_decoder_num_layers > 0) {
        gguf_set_val_u32(
            output.get(),
            "pocket_tts.mimi.decoder_num_layers",
            arch.mimi_decoder_num_layers);
    }
    if (arch.mimi_decoder_d_model > 0) {
        gguf_set_val_u32(
            output.get(),
            "pocket_tts.mimi.decoder_d_model",
            arch.mimi_decoder_d_model);
    }
    if (arch.mimi_decoder_num_heads > 0) {
        gguf_set_val_u32(
            output.get(),
            "pocket_tts.mimi.decoder_num_heads",
            arch.mimi_decoder_num_heads);
    }
    if (arch.mimi_decoder_ffn_dim > 0) {
        gguf_set_val_u32(
            output.get(),
            "pocket_tts.mimi.decoder_ffn_dim",
            arch.mimi_decoder_ffn_dim);
    }
    gguf_set_val_u32(
        output.get(),
        "pocket_tts.mimi.decoder_context",
        arch.mimi_decoder_context);
    if (arch.mimi_encoder_num_layers > 0) {
        gguf_set_val_u32(
            output.get(),
            "pocket_tts.mimi.encoder_num_layers",
            arch.mimi_encoder_num_layers);
    }
    if (arch.mimi_encoder_d_model > 0) {
        gguf_set_val_u32(
            output.get(),
            "pocket_tts.mimi.encoder_d_model",
            arch.mimi_encoder_d_model);
    }
    if (arch.mimi_encoder_num_heads > 0) {
        gguf_set_val_u32(
            output.get(),
            "pocket_tts.mimi.encoder_num_heads",
            arch.mimi_encoder_num_heads);
    }
    if (arch.mimi_downsample_out_dim > 0) {
        gguf_set_val_u32(
            output.get(),
            "pocket_tts.mimi.downsample_out_dim",
            arch.mimi_downsample_out_dim);
    }

    if (!lang_defaults.canonical_name.empty()) {
        gguf_set_val_str(
            output.get(),
            "pocket_tts.language",
            lang_defaults.canonical_name.c_str());
        gguf_set_val_f32(
            output.get(),
            "pocket_tts.default_temperature",
            lang_defaults.default_temperature);
        gguf_set_val_f32(
            output.get(),
            "pocket_tts.default_eos_threshold",
            lang_defaults.default_eos_threshold);
        gguf_set_val_bool(
            output.get(),
            "pocket_tts.remove_semicolons",
            lang_defaults.remove_semicolons);
    }

    for (const auto& tensor : tensors) {
        std::array<std::int64_t, GGML_MAX_DIMS> dimensions{1, 1, 1, 1};
        for (std::size_t i = 0; i < tensor.shape.size(); ++i) {
            dimensions[i] = tensor.shape[tensor.shape.size() - i - 1];
        }
        auto* ggml_tensor_value = ggml_new_tensor(
            tensor_context.get(),
            tensor.type,
            static_cast<int>(tensor.shape.size()),
            dimensions.data());
        if (ggml_tensor_value == nullptr ||
            ggml_nbytes(ggml_tensor_value) != tensor.bytes.size()) {
            throw std::runtime_error("GGML tensor layout is incompatible: " + tensor.name);
        }
        ggml_set_name(ggml_tensor_value, tensor.name.c_str());
        gguf_add_tensor(output.get(), ggml_tensor_value);
        gguf_set_tensor_data(output.get(), tensor.name.c_str(), tensor.bytes.data());
    }
    const auto prepare_end = std::chrono::steady_clock::now();

    auto temporary_path = output_path;
    temporary_path += ".tmp";
    auto output_directory = output_path.parent_path();
    if (output_directory.empty()) {
        output_directory = std::filesystem::current_path();
    }
    std::filesystem::create_directories(output_directory, path_error);
    if (path_error) {
        throw std::runtime_error("Could not create output directory: " + path_error.message());
    }
    if (std::filesystem::exists(temporary_path, path_error)) {
        if (!options.overwrite) {
            throw std::runtime_error("Temporary output already exists: " + temporary_path.string());
        }
        std::filesystem::remove(temporary_path, path_error);
        if (path_error) {
            throw std::runtime_error(
                "Could not remove stale temporary output: " + path_error.message());
        }
    }
    if (path_error) {
        throw std::runtime_error("Could not inspect temporary output path: " + path_error.message());
    }

    const auto write_start = std::chrono::steady_clock::now();
    if (!gguf_write_to_file(output.get(), temporary_path.string().c_str(), false)) {
        std::error_code remove_error;
        std::filesystem::remove(temporary_path, remove_error);
        throw std::runtime_error("GGUF data could not be written to the temporary output file.");
    }

    if (options.overwrite && std::filesystem::exists(output_path, path_error)) {
        std::filesystem::remove(output_path, path_error);
        if (path_error) {
            std::error_code remove_error;
            std::filesystem::remove(temporary_path, remove_error);
            throw std::runtime_error("Could not replace existing output file: " + path_error.message());
        }
    }
    std::filesystem::rename(temporary_path, output_path, path_error);
    if (path_error) {
        std::error_code remove_error;
        std::filesystem::remove(temporary_path, remove_error);
        throw std::runtime_error("Could not finalize GGUF output: " + path_error.message());
    }
    const auto write_end = std::chrono::steady_clock::now();
    const auto output_bytes = std::filesystem::file_size(output_path, path_error);
    if (path_error) {
        throw std::runtime_error("Could not inspect converted output size: " + path_error.message());
    }

    conversion_stats stats;
    stats.source_bytes = source_bytes;
    stats.output_bytes = output_bytes;
    stats.tensor_count = tensors.size();
    stats.quantized_tensor_count = quantized_count;
    stats.flow_num_layers = arch.flow_num_layers;
    stats.flow_d_model = arch.flow_d_model;
    stats.flow_num_heads = arch.flow_num_heads;
    stats.mimi_decoder_num_layers = arch.mimi_decoder_num_layers;
    stats.insert_bos_before_voice = arch.insert_bos_before_voice;
    stats.has_voice_cloning = arch.has_voice_cloning;
    stats.flow_type = arch.flow_type;
    stats.quantization = options.quantization;
    stats.read_and_validate_time = read_end - read_start;
    stats.prepare_gguf_time = prepare_end - prepare_start;
    stats.write_time = write_end - write_start;
    stats.total_time = write_end - total_start;
    return stats;
}

} // namespace pocket_tts
