#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace pocket_tts {

enum class QuantizationType {
    None,
    F16,
    Q8_0,
    Q6_K,
    Q4_K,
};

std::string_view to_string(QuantizationType type) noexcept;
QuantizationType parse_quantization_type(std::string_view text);

struct ConversionOptions {
    // Selective Pocket-TTS-aware quantization applied to Flow LM transformer
    // attention (in_proj, out_proj) and FFN (linear1, linear2) weights while
    // keeping flow_net, embeddings, norms, and Mimi tensors high-precision.
    QuantizationType quantization = QuantizationType::None;
    bool overwrite = false;
    // Optional upstream language/profile hint (e.g. "english", "german",
    // "french", "spanish", "italian", "portuguese", "dutch") stored in GGUF
    // metadata to supply canonical text-normalization and sampling defaults.
    std::string language;
    // Optional human-readable model name stored in general.name.
    std::string model_name;
};

struct conversion_stats {
    std::uint64_t source_bytes = 0;
    std::uint64_t output_bytes = 0;
    std::uint64_t tensor_count = 0;
    std::uint64_t quantized_tensor_count = 0;
    std::uint32_t flow_num_layers = 0;
    std::uint32_t flow_d_model = 0;
    std::uint32_t flow_num_heads = 0;
    std::uint32_t mimi_decoder_num_layers = 0;
    bool insert_bos_before_voice = false;
    bool has_voice_cloning = false;
    std::string flow_type;
    QuantizationType quantization = QuantizationType::None;
    std::chrono::nanoseconds read_and_validate_time{};
    std::chrono::nanoseconds prepare_gguf_time{};
    std::chrono::nanoseconds write_time{};
    std::chrono::nanoseconds total_time{};
};

// Converts an original Pocket TTS Safetensors checkpoint into a GGUF container
// without changing tensor precision.
conversion_stats convert_safetensors_to_gguf(
    const std::filesystem::path& input_path,
    const std::filesystem::path& output_path);

// Converts an original Pocket TTS Safetensors checkpoint into a GGUF container
// with optional selective quantization and language metadata.
conversion_stats convert_safetensors_to_gguf(
    const std::filesystem::path& input_path,
    const std::filesystem::path& output_path,
    const ConversionOptions& options);

} // namespace pocket_tts
