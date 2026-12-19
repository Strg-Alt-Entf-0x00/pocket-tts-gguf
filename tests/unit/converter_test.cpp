#include "pocket_tts/converter.hpp"

#include <ggml.h>
#include <gguf.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void write_u64_le(std::ostream& output, std::uint64_t value) {
    for (unsigned int i = 0; i < 8; ++i) {
        output.put(static_cast<char>((value >> (i * 8U)) & 0xFFU));
    }
}

std::uint16_t float_to_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<std::uint16_t>(bits >> 16U);
}

std::filesystem::path make_test_directory() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    auto directory = std::filesystem::temp_directory_path() /
                     ("pocket-tts-converter-test-" + std::to_string(stamp));
    std::error_code error;
    if (!std::filesystem::create_directory(directory, error) || error) {
        throw std::runtime_error("Could not create an isolated converter test directory.");
    }
    return directory;
}

struct TensorSpec {
    std::string name;
    std::string dtype; // "F32" or "BF16"
    std::vector<std::uint64_t> shape;
    std::vector<float> values;
};

void write_safetensors(
    const std::filesystem::path& path,
    const std::vector<TensorSpec>& tensors) {
    std::vector<unsigned char> payload;
    std::ostringstream header;
    header << "{";
    for (std::size_t idx = 0; idx < tensors.size(); ++idx) {
        const auto& t = tensors[idx];
        const std::size_t start = payload.size();
        if (t.dtype == "F32") {
            const std::size_t bytes = t.values.size() * sizeof(float);
            payload.resize(start + bytes);
            std::memcpy(payload.data() + start, t.values.data(), bytes);
        } else if (t.dtype == "BF16") {
            const std::size_t bytes = t.values.size() * sizeof(std::uint16_t);
            payload.resize(start + bytes);
            for (std::size_t i = 0; i < t.values.size(); ++i) {
                const std::uint16_t bf = float_to_bf16(t.values[i]);
                payload[start + i * 2] = static_cast<unsigned char>(bf & 0xFFU);
                payload[start + i * 2 + 1] = static_cast<unsigned char>((bf >> 8U) & 0xFFU);
            }
        } else {
            throw std::runtime_error("Unsupported fixture dtype.");
        }
        const std::size_t end = payload.size();
        if (idx > 0) {
            header << ",";
        }
        header << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (std::size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) {
                header << ",";
            }
            header << t.shape[d];
        }
        header << "],\"data_offsets\":[" << start << "," << end << "]}";
    }
    header << "}";
    const std::string header_str = header.str();

    std::ofstream output(path, std::ios::binary);
    require(static_cast<bool>(output), "Could not create Safetensors test fixture.");
    write_u64_le(output, header_str.size());
    output.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));
    output.write(
        reinterpret_cast<const char*>(payload.data()),
        static_cast<std::streamsize>(payload.size()));
    output.close();
    require(!output.fail(), "Could not finalize Safetensors test fixture.");
}

void write_raw_fixture(
    const std::filesystem::path& path,
    const std::string& header,
    const std::vector<unsigned char>& weights) {
    std::ofstream output(path, std::ios::binary);
    require(static_cast<bool>(output), "Could not create raw Safetensors test fixture.");
    write_u64_le(output, header.size());
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    output.write(
        reinterpret_cast<const char*>(weights.data()),
        static_cast<std::streamsize>(weights.size()));
    output.close();
    require(!output.fail(), "Could not finalize raw Safetensors test fixture.");
}

std::vector<float> patterned_values(std::size_t count, float scale = 0.05F) {
    std::vector<float> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = scale * std::sin(static_cast<float>(i) * 0.13F + 0.5F);
    }
    return out;
}

void check_basic_conversion(
    const std::filesystem::path& input,
    const std::filesystem::path& output) {
    const auto stats = pocket_tts::convert_safetensors_to_gguf(input, output);
    require(stats.tensor_count == 2, "Expected 2 converted tensors.");
    require(stats.quantized_tensor_count == 0, "Default conversion must not quantize.");

    gguf_init_params params{};
    params.no_alloc = true;
    auto* context = gguf_init_from_file(output.string().c_str(), params);
    require(context != nullptr, "Converted output is not a readable GGUF file.");
    require(gguf_get_n_tensors(context) == 2, "Converted tensor count is incorrect.");
    const auto architecture_id = gguf_find_key(context, "general.architecture");
    const auto latent_dimension_id = gguf_find_key(context, "pocket_tts.latent_dimension");
    require(architecture_id >= 0, "GGUF architecture metadata is missing.");
    require(latent_dimension_id >= 0, "GGUF latent-dimension metadata is missing.");
    require(
        std::string(gguf_get_val_str(context, architecture_id)) == "pocket_tts",
        "GGUF architecture metadata is incorrect.");
    require(
        gguf_get_val_u32(context, latent_dimension_id) == 2,
        "Latent-dimension metadata was not derived from the checkpoint.");

    const auto flow_tensor_id = gguf_find_tensor(context, "flow_lm.bos_emb");
    const auto mimi_tensor_id = gguf_find_tensor(context, "mimi.test");
    require(flow_tensor_id >= 0 && mimi_tensor_id >= 0, "Converted tensor names changed.");
    require(
        gguf_get_tensor_type(context, flow_tensor_id) == GGML_TYPE_BF16,
        "BF16 tensor precision changed during conversion.");
    const auto* mimi_shape = gguf_get_tensor_ne(context, mimi_tensor_id);
    require(mimi_shape[0] == 1 && mimi_shape[1] == 2, "Tensor dimensions were not reversed.");
    require(
        gguf_get_tensor_size(context, flow_tensor_id) == 4,
        "Converted tensor byte size is incorrect.");
    gguf_free(context);
}

void check_selective_quantization(const std::filesystem::path& directory) {
    // Build a realistic subset of Pocket TTS tensors where Flow LM transformer
    // linear layers have 256-aligned columns (for Q4_K / Q6_K super-blocks).
    const std::filesystem::path input = directory / "quant_fixture.safetensors";
    const std::vector<TensorSpec> tensors = {
        {"flow_lm.bos_emb", "BF16", {32}, patterned_values(32)},
        {"flow_lm.bos_before_voice", "F32", {256}, patterned_values(256)},
        {"flow_lm.conditioner.embed.weight", "BF16", {64, 256}, patterned_values(64 * 256)},
        {"flow_lm.speaker_proj_weight", "BF16", {256, 32}, patterned_values(256 * 32)},
        {"flow_lm.transformer.layers.0.norm1.weight", "F32", {256}, patterned_values(256, 1.0F)},
        {"flow_lm.transformer.layers.0.self_attn.in_proj.weight", "BF16", {768, 256}, patterned_values(768 * 256)},
        {"flow_lm.transformer.layers.0.self_attn.out_proj.weight", "BF16", {256, 256}, patterned_values(256 * 256)},
        {"flow_lm.transformer.layers.0.linear1.weight", "BF16", {512, 256}, patterned_values(512 * 256)},
        {"flow_lm.transformer.layers.0.linear2.weight", "BF16", {256, 512}, patterned_values(256 * 512)},
        {"flow_lm.flow_net.cond_embed.weight", "F32", {256, 256}, patterned_values(256 * 256)},
        {"flow_lm.flow_net.time_embed.0.freqs", "F32", {128}, patterned_values(128)},
        {"flow_lm.flow_net.time_embed.1.freqs", "F32", {128}, patterned_values(128)},
        {"flow_lm.flow_net.res_blocks.0.mlp.0.weight", "F32", {256, 256}, patterned_values(256 * 256)},
        {"mimi.decoder_transformer.transformer.layers.0.self_attn.in_proj.weight", "F32", {768, 256}, patterned_values(768 * 256)},
        {"mimi.decoder_transformer.transformer.layers.0.linear1.weight", "F32", {512, 256}, patterned_values(512 * 256)},
        {"mimi.encoder.model.0.conv.weight", "F32", {16, 1, 7}, patterned_values(16 * 7)},
        {"mimi.downsample.conv.conv.weight", "F32", {32, 64, 32}, patterned_values(32 * 64 * 32)},
    };
    write_safetensors(input, tensors);

    const std::array<std::pair<pocket_tts::QuantizationType, ggml_type>, 4> profiles = {{
        {pocket_tts::QuantizationType::F16, GGML_TYPE_F16},
        {pocket_tts::QuantizationType::Q8_0, GGML_TYPE_Q8_0},
        {pocket_tts::QuantizationType::Q6_K, GGML_TYPE_Q6_K},
        {pocket_tts::QuantizationType::Q4_K, GGML_TYPE_Q4_K},
    }};

    for (const auto& [qtype, expected_ggml_type] : profiles) {
        const std::string qname(pocket_tts::to_string(qtype));
        require(
            pocket_tts::parse_quantization_type(qname) == qtype,
            "QuantizationType round-trip string parsing failed.");

        const std::filesystem::path output = directory / ("quant_" + qname + ".gguf");
        pocket_tts::ConversionOptions options;
        options.quantization = qtype;
        options.language = "german";
        options.model_name = "Pocket TTS German Test";
        const auto stats = pocket_tts::convert_safetensors_to_gguf(input, output, options);

        // Exactly the 4 Flow LM transformer projection weights should be quantized.
        require(stats.tensor_count == tensors.size(), "Quantized tensor total mismatch.");
        require(stats.quantized_tensor_count == 4, "Expected exactly 4 quantized Flow LM weights.");
        require(stats.quantization == qtype, "Stats quantization enum mismatch.");

        gguf_init_params params{};
        params.no_alloc = true;
        auto* ctx = gguf_init_from_file(output.string().c_str(), params);
        require(ctx != nullptr, "Could not open quantized GGUF.");

        // Check inferred architectural + language metadata.
        const auto get_str = [&](const char* key) -> std::string {
            const int id = gguf_find_key(ctx, key);
            require(id >= 0, key);
            return gguf_get_val_str(ctx, id);
        };
        const auto get_u32 = [&](const char* key) -> std::uint32_t {
            const int id = gguf_find_key(ctx, key);
            require(id >= 0, key);
            return gguf_get_val_u32(ctx, id);
        };
        const auto get_bool = [&](const char* key) -> bool {
            const int id = gguf_find_key(ctx, key);
            require(id >= 0, key);
            return gguf_get_val_bool(ctx, id);
        };

        require(get_str("general.name") == "Pocket TTS German Test", "general.name mismatch.");
        require(get_str("pocket_tts.quantization") == qname, "quantization metadata mismatch.");
        require(get_str("pocket_tts.language") == "german", "language metadata mismatch.");
        require(get_bool("pocket_tts.remove_semicolons"), "German remove_semicolons default missing.");
        require(get_bool("pocket_tts.flow_lm.insert_bos_before_voice"), "insert_bos_before_voice not inferred.");
        require(get_bool("pocket_tts.has_voice_cloning"), "has_voice_cloning not inferred.");
        require(get_str("pocket_tts.flow_lm.flow_type") == "lsd", "flow_type not inferred as lsd.");
        require(get_u32("pocket_tts.flow_lm.num_layers") == 1, "flow_num_layers mismatch.");
        require(get_u32("pocket_tts.flow_lm.d_model") == 256, "flow_d_model mismatch.");
        require(get_u32("pocket_tts.mimi.downsample_out_dim") == 32, "downsample_out_dim mismatch.");

        // Verify selective quantization targets vs preserved high-precision tensors.
        const std::array<const char*, 4> expected_quantized = {
            "flow_lm.transformer.layers.0.self_attn.in_proj.weight",
            "flow_lm.transformer.layers.0.self_attn.out_proj.weight",
            "flow_lm.transformer.layers.0.linear1.weight",
            "flow_lm.transformer.layers.0.linear2.weight",
        };
        for (const char* name : expected_quantized) {
            const int tid = gguf_find_tensor(ctx, name);
            require(tid >= 0, "Expected quantized tensor missing.");
            require(
                gguf_get_tensor_type(ctx, tid) == expected_ggml_type,
                "Flow LM transformer weight was not quantized to target type.");
        }

        const std::array<std::pair<const char*, ggml_type>, 6> expected_preserved = {{
            {"flow_lm.bos_emb", GGML_TYPE_BF16},
            {"flow_lm.conditioner.embed.weight", GGML_TYPE_BF16},
            {"flow_lm.transformer.layers.0.norm1.weight", GGML_TYPE_F32},
            {"flow_lm.flow_net.cond_embed.weight", GGML_TYPE_F32},
            {"flow_lm.flow_net.res_blocks.0.mlp.0.weight", GGML_TYPE_F32},
            {"mimi.decoder_transformer.transformer.layers.0.self_attn.in_proj.weight", GGML_TYPE_F32},
        }};
        for (const auto& [name, original_type] : expected_preserved) {
            const int tid = gguf_find_tensor(ctx, name);
            require(tid >= 0, "Expected preserved tensor missing.");
            require(
                gguf_get_tensor_type(ctx, tid) == original_type,
                "Protected non-transformer tensor was erroneously quantized.");
        }

        gguf_free(ctx);

        // Verify overwrite = true succeeds on existing file.
        options.overwrite = true;
        const auto overwrite_stats =
            pocket_tts::convert_safetensors_to_gguf(input, output, options);
        require(overwrite_stats.quantized_tensor_count == 4, "Overwrite conversion failed.");
    }

    // Verify invalid quantization name is rejected.
    bool rejected_qtype = false;
    try {
        (void)pocket_tts::parse_quantization_type("q2_ultra_invalid");
    } catch (const std::invalid_argument&) {
        rejected_qtype = true;
    }
    require(rejected_qtype, "parse_quantization_type accepted an invalid type.");
}

void check_rejected_input(
    const std::filesystem::path& input,
    const std::filesystem::path& output) {
    bool rejected = false;
    try {
        pocket_tts::convert_safetensors_to_gguf(input, output);
    } catch (const std::exception&) {
        rejected = true;
    }
    require(rejected, "Converter must reject malformed or unsupported tensor data.");
    require(!std::filesystem::exists(output), "Rejected input must not create output.");
}

} // namespace

int main() {
    std::filesystem::path directory;
    try {
        directory = make_test_directory();

        const auto input = directory / "fixture.safetensors";
        const auto output = directory / "fixture.gguf";
        write_raw_fixture(
            input,
            R"({"flow_lm.bos_emb":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},)"
            R"("mimi.test":{"dtype":"BF16","shape":[2,1],"data_offsets":[4,8]}})",
            {0x80, 0x3F, 0x00, 0x40, 0x00, 0x3F, 0x80, 0x3F});
        check_basic_conversion(input, output);

        check_selective_quantization(directory);

        const auto unsupported_input = directory / "unsupported.safetensors";
        const auto unsupported_output = directory / "unsupported.gguf";
        write_raw_fixture(
            unsupported_input,
            R"({"flow_lm.test":{"dtype":"F64","shape":[1],"data_offsets":[0,8]},)"
            R"("mimi.test":{"dtype":"BF16","shape":[1],"data_offsets":[8,10]}})",
            {0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
        check_rejected_input(unsupported_input, unsupported_output);

        const auto overlapping_input = directory / "overlapping.safetensors";
        const auto overlapping_output = directory / "overlapping.gguf";
        write_raw_fixture(
            overlapping_input,
            R"({"flow_lm.test":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},)"
            R"("mimi.test":{"dtype":"BF16","shape":[2],"data_offsets":[2,6]}})",
            {0, 0, 0, 0, 0, 0});
        check_rejected_input(overlapping_input, overlapping_output);

        bool rejected_overwrite = false;
        try {
            pocket_tts::convert_safetensors_to_gguf(input, output);
        } catch (const std::exception&) {
            rejected_overwrite = true;
        }
        require(rejected_overwrite, "Converter must refuse to overwrite existing output.");

        std::error_code error;
        std::filesystem::remove_all(directory, error);
        require(!error, "Could not clean up isolated converter test directory.");
    } catch (const std::exception& error) {
        if (!directory.empty()) {
            std::error_code cleanup_error;
            std::filesystem::remove_all(directory, cleanup_error);
        }
        std::cerr << "Converter test failed: " << error.what() << '\n';
        return 1;
    }

    std::cout << "Converter tests passed.\n";
    return 0;
}
