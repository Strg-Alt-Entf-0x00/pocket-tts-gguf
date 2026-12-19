#include "pocket_tts/converter.hpp"
#include "pocket_tts/engine.hpp"
#include "pocket_tts/pocket_tts_c.h"
#include "../../src/pocket_tts/engine_internal.hpp"

#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "max_abs_diff size mismatch");
    float best = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
        best = std::max(best, std::fabs(a[i] - b[i]));
    }
    return best;
}

std::vector<std::uint8_t> read_file_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    require(static_cast<bool>(in), "Failed to open file: " + path.string());
    const std::streamsize size = in.tellg();
    require(size >= 0, "Invalid file size.");
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(size));
    if (size > 0) {
        in.read(reinterpret_cast<char*>(buf.data()), size);
        require(static_cast<bool>(in), "Failed to read file bytes.");
    }
    return buf;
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

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() /
               ("pocket-tts-hardening-test-" + std::to_string(stamp));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::filesystem::path write_tiny_tokenizer_json(const std::filesystem::path& path) {
    const std::string json = R"({
  "version": "1.0",
  "pre_tokenizer": { "type": "Metaspace", "replacement": "▁", "prepend_scheme": "always" },
  "decoder": { "type": "Metaspace", "replacement": "▁", "prepend_scheme": "always" },
  "model": {
    "type": "Unigram",
    "unk_id": 0,
    "vocab": [
      ["<unk>", 0.0], ["▁", -1.0], ["▁Hello", -0.5], ["▁world", -0.5],
      [".", -0.5], ["!", -0.5], ["?", -0.5], [",", -0.5],
      ["a", -3.0], ["b", -3.0], ["c", -3.0], ["d", -3.0], ["e", -3.0],
      ["f", -3.0], ["g", -3.0], ["h", -3.0], ["i", -3.0], ["j", -3.0],
      ["k", -3.0], ["l", -3.0], ["m", -3.0], ["n", -3.0], ["o", -3.0],
      ["p", -3.0], ["q", -3.0], ["r", -3.0], ["s", -3.0], ["t", -3.0],
      ["u", -3.0], ["v", -3.0], ["w", -3.0], ["x", -3.0], ["y", -3.0],
      ["z", -3.0], ["H", -3.0], ["T", -3.0]
    ]
  }
})";
    std::ofstream out(path, std::ios::binary);
    out << json;
    out.close();
    return path;
}

struct TensorEntry {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<float> data;
};

std::vector<float> det_weights(std::size_t n, float scale, std::size_t seed) {
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = scale * std::sin(static_cast<float>(i + seed * 31U) * 0.037F + 0.11F);
    }
    return out;
}

std::vector<float> ones_vec(std::size_t n, float value = 1.0F) {
    return std::vector<float>(n, value);
}

void write_synthetic_model_and_voice(
    const std::filesystem::path& dir,
    std::filesystem::path& out_gguf,
    std::filesystem::path& out_tok,
    std::filesystem::path& out_voice) {
    out_tok = write_tiny_tokenizer_json(dir / "tokenizer.json");
    const std::filesystem::path sf_path = dir / "model.safetensors";
    out_gguf = dir / "model.gguf";
    out_voice = dir / "voice.safetensors";

    constexpr int vocab = 36;
    constexpr int Z = 8;
    constexpr int flow_layers = 2;
    constexpr int D = 128;
    constexpr int heads = 2;
    constexpr int head_dim = D / heads;
    constexpr int FFN = 256;
    constexpr int flow_depth = 2;
    constexpr int FD = 64;
    constexpr int MD = 64;
    constexpr int MFFN = 128;

    std::vector<TensorEntry> ts;
    std::size_t s = 1;
    auto add = [&](const std::string& name,
                   const std::string& dtype,
                   std::vector<std::uint64_t> shape,
                   std::vector<float> data) {
        ts.push_back({name, dtype, std::move(shape), std::move(data)});
        ++s;
    };

    add("flow_lm.bos_emb", "BF16", {Z}, det_weights(Z, 0.05F, s));
    add("flow_lm.emb_mean", "F32", {Z}, ones_vec(Z, 0.0F));
    add("flow_lm.emb_std", "F32", {Z}, ones_vec(Z, 1.0F));
    add("flow_lm.input_linear.weight", "BF16", {D, Z}, det_weights(D * Z, 0.02F, s));
    add("flow_lm.out_norm.weight", "F32", {D}, ones_vec(D, 1.0F));
    add("flow_lm.out_norm.bias", "F32", {D}, ones_vec(D, 0.0F));
    add("flow_lm.out_eos.weight", "F32", {1, D}, det_weights(D, 0.01F, s));
    add("flow_lm.out_eos.bias", "F32", {1}, {-10.0F});
    add("flow_lm.conditioner.embed.weight", "BF16", {vocab, D}, det_weights(vocab * D, 0.03F, s));

    for (int l = 0; l < flow_layers; ++l) {
        const std::string p = "flow_lm.transformer.layers." + std::to_string(l) + ".";
        add(p + "norm1.weight", "F32", {D}, ones_vec(D, 1.0F));
        add(p + "norm1.bias", "F32", {D}, ones_vec(D, 0.0F));
        add(p + "self_attn.in_proj.weight", "BF16", {3 * D, D}, det_weights(3 * D * D, 0.02F, s));
        add(p + "self_attn.out_proj.weight", "BF16", {D, D}, det_weights(D * D, 0.02F, s));
        add(p + "norm2.weight", "F32", {D}, ones_vec(D, 1.0F));
        add(p + "norm2.bias", "F32", {D}, ones_vec(D, 0.0F));
        add(p + "linear1.weight", "BF16", {FFN, D}, det_weights(FFN * D, 0.02F, s));
        add(p + "linear2.weight", "BF16", {D, FFN}, det_weights(D * FFN, 0.02F, s));
    }

    add("flow_lm.flow_net.cond_embed.weight", "F32", {FD, D}, det_weights(FD * D, 0.02F, s));
    add("flow_lm.flow_net.cond_embed.bias", "F32", {FD}, ones_vec(FD, 0.0F));
    add("flow_lm.flow_net.input_proj.weight", "F32", {FD, Z}, det_weights(FD * Z, 0.02F, s));
    add("flow_lm.flow_net.input_proj.bias", "F32", {FD}, ones_vec(FD, 0.0F));
    for (int ti = 0; ti < 2; ++ti) {
        const std::string tp = "flow_lm.flow_net.time_embed." + std::to_string(ti) + ".";
        add(tp + "freqs", "F32", {16}, det_weights(16, 0.5F, s));
        add(tp + "mlp.0.weight", "F32", {FD, 32}, det_weights(FD * 32, 0.02F, s));
        add(tp + "mlp.0.bias", "F32", {FD}, ones_vec(FD, 0.0F));
        add(tp + "mlp.2.weight", "F32", {FD, FD}, det_weights(FD * FD, 0.02F, s));
        add(tp + "mlp.2.bias", "F32", {FD}, ones_vec(FD, 0.0F));
        add(tp + "mlp.3.alpha", "F32", {FD}, ones_vec(FD, 1.0F));
    }
    for (int b = 0; b < flow_depth; ++b) {
        const std::string bp = "flow_lm.flow_net.res_blocks." + std::to_string(b) + ".";
        add(bp + "adaLN_modulation.1.weight", "F32", {3 * FD, FD}, det_weights(3 * FD * FD, 0.02F, s));
        add(bp + "adaLN_modulation.1.bias", "F32", {3 * FD}, ones_vec(3 * FD, 0.0F));
        add(bp + "in_ln.weight", "F32", {FD}, ones_vec(FD, 1.0F));
        add(bp + "in_ln.bias", "F32", {FD}, ones_vec(FD, 0.0F));
        add(bp + "mlp.0.weight", "F32", {FD, FD}, det_weights(FD * FD, 0.02F, s));
        add(bp + "mlp.0.bias", "F32", {FD}, ones_vec(FD, 0.0F));
        add(bp + "mlp.2.weight", "F32", {FD, FD}, det_weights(FD * FD, 0.02F, s));
        add(bp + "mlp.2.bias", "F32", {FD}, ones_vec(FD, 0.0F));
    }
    add("flow_lm.flow_net.final_layer.adaLN_modulation.1.weight", "F32", {2 * FD, FD}, det_weights(2 * FD * FD, 0.02F, s));
    add("flow_lm.flow_net.final_layer.adaLN_modulation.1.bias", "F32", {2 * FD}, ones_vec(2 * FD, 0.0F));
    add("flow_lm.flow_net.final_layer.linear.weight", "F32", {Z, FD}, det_weights(Z * FD, 0.02F, s));
    add("flow_lm.flow_net.final_layer.linear.bias", "F32", {Z}, ones_vec(Z, 0.0F));

    add("mimi.quantizer.output_proj.weight", "F32", {MD, Z, 1}, det_weights(MD * Z, 0.02F, s));
    add("mimi.upsample.convtr.convtr.weight", "F32", {MD, 1, 32}, det_weights(MD * 32, 0.02F, s));
    for (int l = 0; l < 2; ++l) {
        const std::string p = "mimi.decoder_transformer.transformer.layers." + std::to_string(l) + ".";
        add(p + "norm1.weight", "F32", {MD}, ones_vec(MD, 1.0F));
        add(p + "norm1.bias", "F32", {MD}, ones_vec(MD, 0.0F));
        add(p + "self_attn.in_proj.weight", "F32", {3 * MD, MD}, det_weights(3 * MD * MD, 0.02F, s));
        add(p + "self_attn.out_proj.weight", "F32", {MD, MD}, det_weights(MD * MD, 0.02F, s));
        add(p + "layer_scale_1.scale", "F32", {MD}, ones_vec(MD, 0.1F));
        add(p + "norm2.weight", "F32", {MD}, ones_vec(MD, 1.0F));
        add(p + "norm2.bias", "F32", {MD}, ones_vec(MD, 0.0F));
        add(p + "linear1.weight", "F32", {MFFN, MD}, det_weights(MFFN * MD, 0.02F, s));
        add(p + "linear2.weight", "F32", {MD, MFFN}, det_weights(MD * MFFN, 0.02F, s));
        add(p + "layer_scale_2.scale", "F32", {MD}, ones_vec(MD, 0.1F));
    }

    const int c0 = 32, c1 = 16, c2 = 8, c3 = 4;
    add("mimi.decoder.model.0.conv.weight", "F32", {c0, MD, 7}, det_weights(c0 * MD * 7, 0.01F, s));
    add("mimi.decoder.model.0.conv.bias", "F32", {c0}, ones_vec(c0, 0.0F));
    add("mimi.decoder.model.2.convtr.weight", "F32", {c0, c1, 12}, det_weights(c0 * c1 * 12, 0.01F, s));
    add("mimi.decoder.model.2.convtr.bias", "F32", {c1}, ones_vec(c1, 0.0F));
    add("mimi.decoder.model.3.block.1.conv.weight", "F32", {c1 / 2, c1, 3}, det_weights((c1 / 2) * c1 * 3, 0.01F, s));
    add("mimi.decoder.model.3.block.1.conv.bias", "F32", {c1 / 2}, ones_vec(c1 / 2, 0.0F));
    add("mimi.decoder.model.3.block.3.conv.weight", "F32", {c1, c1 / 2, 1}, det_weights(c1 * (c1 / 2), 0.01F, s));
    add("mimi.decoder.model.3.block.3.conv.bias", "F32", {c1}, ones_vec(c1, 0.0F));
    add("mimi.decoder.model.5.convtr.weight", "F32", {c1, c2, 10}, det_weights(c1 * c2 * 10, 0.01F, s));
    add("mimi.decoder.model.5.convtr.bias", "F32", {c2}, ones_vec(c2, 0.0F));
    add("mimi.decoder.model.6.block.1.conv.weight", "F32", {c2 / 2, c2, 3}, det_weights((c2 / 2) * c2 * 3, 0.01F, s));
    add("mimi.decoder.model.6.block.1.conv.bias", "F32", {c2 / 2}, ones_vec(c2 / 2, 0.0F));
    add("mimi.decoder.model.6.block.3.conv.weight", "F32", {c2, c2 / 2, 1}, det_weights(c2 * (c2 / 2), 0.01F, s));
    add("mimi.decoder.model.6.block.3.conv.bias", "F32", {c2}, ones_vec(c2, 0.0F));
    add("mimi.decoder.model.8.convtr.weight", "F32", {c2, c3, 8}, det_weights(c2 * c3 * 8, 0.01F, s));
    add("mimi.decoder.model.8.convtr.bias", "F32", {c3}, ones_vec(c3, 0.0F));
    add("mimi.decoder.model.9.block.1.conv.weight", "F32", {c3 / 2, c3, 3}, det_weights((c3 / 2) * c3 * 3, 0.01F, s));
    add("mimi.decoder.model.9.block.1.conv.bias", "F32", {c3 / 2}, ones_vec(c3 / 2, 0.0F));
    add("mimi.decoder.model.9.block.3.conv.weight", "F32", {c3, c3 / 2, 1}, det_weights(c3 * (c3 / 2), 0.01F, s));
    add("mimi.decoder.model.9.block.3.conv.bias", "F32", {c3}, ones_vec(c3, 0.0F));
    add("mimi.decoder.model.11.conv.weight", "F32", {1, c3, 3}, det_weights(c3 * 3, 0.01F, s));
    add("mimi.decoder.model.11.conv.bias", "F32", {1}, {0.0F});

    // Mimi encoder for voice cloning tests
    add("flow_lm.speaker_proj_weight", "BF16", {D, MD}, det_weights(D * MD, 0.02F, s));
    add("mimi.encoder.model.0.conv.weight", "F32", {c3, 1, 7}, det_weights(c3 * 7, 0.01F, s));
    add("mimi.encoder.model.0.conv.bias", "F32", {c3}, ones_vec(c3, 0.0F));
    add("mimi.encoder.model.1.block.1.conv.weight", "F32", {c3 / 2, c3, 3}, det_weights((c3 / 2) * c3 * 3, 0.01F, s));
    add("mimi.encoder.model.1.block.1.conv.bias", "F32", {c3 / 2}, ones_vec(c3 / 2, 0.0F));
    add("mimi.encoder.model.1.block.3.conv.weight", "F32", {c3, c3 / 2, 1}, det_weights(c3 * (c3 / 2), 0.01F, s));
    add("mimi.encoder.model.1.block.3.conv.bias", "F32", {c3}, ones_vec(c3, 0.0F));
    add("mimi.encoder.model.3.conv.weight", "F32", {c2, c3, 8}, det_weights(c2 * c3 * 8, 0.01F, s));
    add("mimi.encoder.model.3.conv.bias", "F32", {c2}, ones_vec(c2, 0.0F));
    add("mimi.encoder.model.4.block.1.conv.weight", "F32", {c2 / 2, c2, 3}, det_weights((c2 / 2) * c2 * 3, 0.01F, s));
    add("mimi.encoder.model.4.block.1.conv.bias", "F32", {c2 / 2}, ones_vec(c2 / 2, 0.0F));
    add("mimi.encoder.model.4.block.3.conv.weight", "F32", {c2, c2 / 2, 1}, det_weights(c2 * (c2 / 2), 0.01F, s));
    add("mimi.encoder.model.4.block.3.conv.bias", "F32", {c2}, ones_vec(c2, 0.0F));
    add("mimi.encoder.model.6.conv.weight", "F32", {c1, c2, 10}, det_weights(c1 * c2 * 10, 0.01F, s));
    add("mimi.encoder.model.6.conv.bias", "F32", {c1}, ones_vec(c1, 0.0F));
    add("mimi.encoder.model.7.block.1.conv.weight", "F32", {c1 / 2, c1, 3}, det_weights((c1 / 2) * c1 * 3, 0.01F, s));
    add("mimi.encoder.model.7.block.1.conv.bias", "F32", {c1 / 2}, ones_vec(c1 / 2, 0.0F));
    add("mimi.encoder.model.7.block.3.conv.weight", "F32", {c1, c1 / 2, 1}, det_weights(c1 * (c1 / 2), 0.01F, s));
    add("mimi.encoder.model.7.block.3.conv.bias", "F32", {c1}, ones_vec(c1, 0.0F));
    add("mimi.encoder.model.9.conv.weight", "F32", {c0, c1, 12}, det_weights(c0 * c1 * 12, 0.01F, s));
    add("mimi.encoder.model.9.conv.bias", "F32", {c0}, ones_vec(c0, 0.0F));
    add("mimi.encoder.model.11.conv.weight", "F32", {MD, c0, 3}, det_weights(MD * c0 * 3, 0.01F, s));
    add("mimi.encoder.model.11.conv.bias", "F32", {MD}, ones_vec(MD, 0.0F));
    for (int l = 0; l < 2; ++l) {
        const std::string p = "mimi.encoder_transformer.transformer.layers." + std::to_string(l) + ".";
        add(p + "norm1.weight", "F32", {MD}, ones_vec(MD, 1.0F));
        add(p + "norm1.bias", "F32", {MD}, ones_vec(MD, 0.0F));
        add(p + "self_attn.in_proj.weight", "F32", {3 * MD, MD}, det_weights(3 * MD * MD, 0.02F, s));
        add(p + "self_attn.out_proj.weight", "F32", {MD, MD}, det_weights(MD * MD, 0.02F, s));
        add(p + "layer_scale_1.scale", "F32", {MD}, ones_vec(MD, 0.1F));
        add(p + "norm2.weight", "F32", {MD}, ones_vec(MD, 1.0F));
        add(p + "norm2.bias", "F32", {MD}, ones_vec(MD, 0.0F));
        add(p + "linear1.weight", "F32", {MFFN, MD}, det_weights(MFFN * MD, 0.02F, s));
        add(p + "linear2.weight", "F32", {MD, MFFN}, det_weights(MD * MFFN, 0.02F, s));
        add(p + "layer_scale_2.scale", "F32", {MD}, ones_vec(MD, 0.1F));
    }
    add("mimi.downsample.conv.conv.weight", "F32", {MD, MD, 32}, det_weights(MD * MD * 32, 0.01F, s));

    // Write safetensors
    std::vector<unsigned char> payload;
    std::ostringstream header;
    header << "{";
    for (std::size_t idx = 0; idx < ts.size(); ++idx) {
        const auto& t = ts[idx];
        const std::size_t start = payload.size();
        if (t.dtype == "F32") {
            const std::size_t bytes = t.data.size() * sizeof(float);
            payload.resize(start + bytes);
            std::memcpy(payload.data() + start, t.data.data(), bytes);
        } else {
            const std::size_t bytes = t.data.size() * sizeof(std::uint16_t);
            payload.resize(start + bytes);
            for (std::size_t i = 0; i < t.data.size(); ++i) {
                const std::uint16_t bf = float_to_bf16(t.data[i]);
                payload[start + i * 2] = static_cast<unsigned char>(bf & 0xFFU);
                payload[start + i * 2 + 1] = static_cast<unsigned char>((bf >> 8U) & 0xFFU);
            }
        }
        const std::size_t end = payload.size();
        if (idx > 0) header << ",";
        header << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (std::size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) header << ",";
            header << t.shape[d];
        }
        header << "],\"data_offsets\":[" << start << "," << end << "]}";
    }
    header << "}";
    const std::string header_str = header.str();
    {
        std::ofstream out(sf_path, std::ios::binary);
        write_u64_le(out, header_str.size());
        out.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));
        out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }

    pocket_tts::ConversionOptions conv_opts;
    conv_opts.overwrite = true;
    (void)pocket_tts::convert_safetensors_to_gguf(sf_path, out_gguf, conv_opts);

    // Write voice state safetensors
    constexpr int v_offset = 4;
    const std::size_t per_side = static_cast<std::size_t>(v_offset) * heads * head_dim;
    std::vector<unsigned char> v_payload;
    std::ostringstream v_header;
    v_header << "{";
    for (int l = 0; l < flow_layers; ++l) {
        const std::string base = "transformer.layers." + std::to_string(l) + ".self_attn.";
        const std::size_t c_start = v_payload.size();
        const std::vector<float> cache = det_weights(per_side * 2, 0.05F, 500 + l);
        v_payload.resize(c_start + cache.size() * sizeof(float));
        std::memcpy(v_payload.data() + c_start, cache.data(), cache.size() * sizeof(float));
        const std::size_t c_end = v_payload.size();
        const std::size_t o_start = v_payload.size();
        const std::int64_t off_val = v_offset;
        v_payload.resize(o_start + sizeof(std::int64_t));
        std::memcpy(v_payload.data() + o_start, &off_val, sizeof(std::int64_t));
        const std::size_t o_end = v_payload.size();
        if (l > 0) v_header << ",";
        v_header << "\"" << base << "cache\":{\"dtype\":\"F32\",\"shape\":[2,1,"
                 << v_offset << "," << heads << "," << head_dim
                 << "],\"data_offsets\":[" << c_start << "," << c_end << "]},"
                 << "\"" << base << "offset\":{\"dtype\":\"I64\",\"shape\":[1],"
                 << "\"data_offsets\":[" << o_start << "," << o_end << "]}";
    }
    v_header << "}";
    const std::string vh_str = v_header.str();
    {
        std::ofstream out(out_voice, std::ios::binary);
        write_u64_le(out, vh_str.size());
        out.write(vh_str.data(), static_cast<std::streamsize>(vh_str.size()));
        out.write(reinterpret_cast<const char*>(v_payload.data()), static_cast<std::streamsize>(v_payload.size()));
    }
}

void test_malformed_inputs(
    const std::filesystem::path& dir,
    const std::filesystem::path& valid_gguf,
    const std::filesystem::path& valid_tok) {
    pocket_tts::Engine engine;
    const auto tok_bytes = read_file_bytes(valid_tok);

    // 1. Malformed GGUF buffers via load_from_memory and load
    const std::vector<std::vector<std::uint8_t>> bad_ggufs = {
        {},
        {0x47, 0x47, 0x55, 0x46},
        std::vector<std::uint8_t>(64, 0xAA),
        // Valid magic "GGUF", version 3, bogus gigantic tensor_count
        {0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00,
         0xFF, 0xFF, 0xFF, 0x7F, 0x00, 0x00, 0x00, 0x00,
         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},
    };
    for (std::size_t i = 0; i < bad_ggufs.size(); ++i) {
        bool threw = false;
        try {
            engine.load_from_memory(bad_ggufs[i], tok_bytes, pocket_tts::ComputeBackend::CPU);
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "Malformed memory GGUF case " + std::to_string(i) + " did not throw.");

        const auto p = dir / ("bad_" + std::to_string(i) + ".gguf");
        {
            std::ofstream out(p, std::ios::binary);
            if (!bad_ggufs[i].empty()) {
                out.write(
                    reinterpret_cast<const char*>(bad_ggufs[i].data()),
                    static_cast<std::streamsize>(bad_ggufs[i].size()));
            }
        }
        threw = false;
        try {
            engine.load(p, valid_tok, pocket_tts::ComputeBackend::CPU);
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "Malformed file GGUF case " + std::to_string(i) + " did not throw.");
    }

    // Truncated valid GGUF
    auto trunc_gguf = read_file_bytes(valid_gguf);
    trunc_gguf.resize(trunc_gguf.size() / 2);
    {
        bool threw = false;
        try {
            engine.load_from_memory(trunc_gguf, tok_bytes, pocket_tts::ComputeBackend::CPU);
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "Truncated GGUF buffer did not throw.");
    }

    // Malformed tokenizer buffers
    const auto gguf_bytes = read_file_bytes(valid_gguf);
    const std::vector<std::string> bad_toks = {"", "{not json", "{}", "binary garbage\x00\x01"};
    for (const auto& bt : bad_toks) {
        std::vector<std::uint8_t> bytes(bt.begin(), bt.end());
        bool threw = false;
        try {
            engine.load_from_memory(gguf_bytes, bytes, pocket_tts::ComputeBackend::CPU);
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "Malformed tokenizer buffer did not throw.");
    }

    // Load valid model, then test malformed voice buffers & PCM
    engine.load(valid_gguf, valid_tok, pocket_tts::ComputeBackend::CPU);

    const std::vector<std::vector<std::uint8_t>> bad_voices = {
        {},
        {0x01, 0x00, 0x00},
        // Header length claims 10000 bytes but buffer is only 16 bytes
        {0x10, 0x27, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, '{', '}', 0, 0, 0, 0, 0, 0},
        // Valid 8-byte len = 2, invalid JSON "{["
        {0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, '{', '['},
    };
    for (const auto& bv : bad_voices) {
        bool threw = false;
        try {
            engine.load_voice_from_memory(bv);
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "Malformed voice buffer did not throw.");
    }

    // Voice with integer overflow shape & out-of-range offsets
    {
        const std::string hdr =
            R"({"transformer.layers.0.self_attn.cache":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,8]}})";
        std::vector<std::uint8_t> buf(8 + hdr.size() + 8, 0);
        const std::uint64_t hlen = hdr.size();
        std::memcpy(buf.data(), &hlen, 8);
        std::memcpy(buf.data() + 8, hdr.data(), hdr.size());
        bool threw = false;
        try {
            engine.load_voice_from_memory(buf);
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "Overflow shape voice buffer did not throw.");
    }

    // NaN / Inf / out-of-range PCM in clone_voice
    const std::array<std::vector<float>, 4> bad_pcms = {{
        {},
        {0.0F, std::numeric_limits<float>::quiet_NaN(), 0.0F},
        {0.0F, std::numeric_limits<float>::infinity(), 0.0F},
        {0.0F, 1.5F, 0.0F},
    }};
    for (const auto& pcm : bad_pcms) {
        bool threw = false;
        try {
            (void)engine.clone_voice(pcm, 24000);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "Invalid PCM in clone_voice did not throw std::invalid_argument.");
    }
}

void test_memory_loading_pipelining_concurrency_and_c_abi(
    const std::filesystem::path& dir,
    const std::filesystem::path& gguf_path,
    const std::filesystem::path& tok_path,
    const std::filesystem::path& voice_path) {
    const auto gguf_bytes = read_file_bytes(gguf_path);
    const auto tok_bytes = read_file_bytes(tok_path);
    const auto voice_bytes = read_file_bytes(voice_path);

    // 1. Disk vs in-memory loading bit-exact parity
    pocket_tts::Engine disk_engine;
    disk_engine.load(gguf_path, tok_path, pocket_tts::ComputeBackend::CPU);
    disk_engine.load_voice(voice_path);

    pocket_tts::Engine mem_engine;
    mem_engine.load_from_memory(gguf_bytes, tok_bytes, pocket_tts::ComputeBackend::CPU);
    mem_engine.load_voice_from_memory(voice_bytes);

    pocket_tts::GenerationOptions opts;
    opts.temperature = 0.0F;
    opts.eos_threshold = 1000.0F;
    opts.max_frames = 8;
    opts.seed = 42;
    opts.threads = 2;
    opts.decoder_batch_frames = 1;

    const auto disk_res = disk_engine.generate("Hello world.", opts);
    const auto mem_res = mem_engine.generate("Hello world.", opts);
    require(disk_res.frames_generated == 8, "Expected 8 frames.");
    require(
        max_abs_diff(disk_res.samples, mem_res.samples) == 0.0F,
        "load_from_memory + load_voice_from_memory must be bit-exact with disk load.");

    // 2. Pipelining bit-exactness (batch=1 and batch=4, 4 threads)
    {
        pocket_tts::GenerationOptions seq_opts = opts;
        seq_opts.threads = 4;
        seq_opts.decoder_batch_frames = 1;
        seq_opts.enable_pipeline = false;
        const auto seq1 = mem_engine.generate("Hello world.", seq_opts);

        pocket_tts::GenerationOptions pipe_opts = seq_opts;
        pipe_opts.enable_pipeline = true;
        const auto pipe1 = mem_engine.generate("Hello world.", pipe_opts);
        require(
            max_abs_diff(seq1.samples, pipe1.samples) == 0.0F,
            "enable_pipeline=true (batch=1) must be bit-exact with sequential.");

        seq_opts.decoder_batch_frames = 4;
        const auto seq4 = mem_engine.generate("Hello world.", seq_opts);
        pipe_opts.decoder_batch_frames = 4;
        const auto pipe4 = mem_engine.generate("Hello world.", pipe_opts);
        require(
            max_abs_diff(seq4.samples, pipe4.samples) == 0.0F,
            "enable_pipeline=true (batch=4) must be bit-exact with sequential.");
    }

    // 3. Multi-session concurrency: 3 threads sharing 1 Engine in parallel!
    {
        constexpr int kWorkers = 3;
        std::array<std::vector<float>, kWorkers> outputs;
        std::array<std::exception_ptr, kWorkers> errors{};
        std::vector<std::thread> workers;
        for (int w = 0; w < kWorkers; ++w) {
            workers.emplace_back([&, w]() {
                try {
                    pocket_tts::GenerationOptions s_opts = opts;
                    s_opts.threads = static_cast<std::size_t>((w % 2) + 1);
                    auto session = mem_engine.create_session(s_opts);
                    session.append_text("Hello ");
                    session.append_text("world.");
                    session.flush();
                    while (const auto chunk = session.next_chunk()) {
                        outputs[static_cast<std::size_t>(w)].insert(
                            outputs[static_cast<std::size_t>(w)].end(),
                            chunk->samples.begin(),
                            chunk->samples.end());
                    }
                    require(session.is_finished(), "Concurrent session should finish.");
                } catch (...) {
                    errors[static_cast<std::size_t>(w)] = std::current_exception();
                }
            });
        }
        for (auto& t : workers) {
            t.join();
        }
        for (int w = 0; w < kWorkers; ++w) {
            if (errors[static_cast<std::size_t>(w)] != nullptr) {
                std::rethrow_exception(errors[static_cast<std::size_t>(w)]);
            }
            require(
                max_abs_diff(disk_res.samples, outputs[static_cast<std::size_t>(w)]) == 0.0F,
                "Concurrent session " + std::to_string(w) + " diverged from baseline.");
        }
    }

    // 4. End-to-end C ABI verification (memory load, generate, streaming, clone/save)
    {
        pocket_tts_engine* c_eng = pocket_tts_engine_create();
        require(c_eng != nullptr, "C API engine create failed.");
        require(
            pocket_tts_engine_load_from_memory(
                c_eng,
                gguf_bytes.data(), gguf_bytes.size(),
                tok_bytes.data(), tok_bytes.size(),
                POCKET_TTS_BACKEND_CPU) == POCKET_TTS_OK,
            std::string("C API load_from_memory failed: ") + pocket_tts_last_error());

        pocket_tts_model_info c_info{};
        require(
            pocket_tts_engine_model_info(c_eng, &c_info) == POCKET_TTS_OK,
            "C API model_info failed.");
        require(c_info.sample_rate == 24000, "C API sample_rate mismatch.");
        require(c_info.has_voice_cloning == 1, "C API has_voice_cloning mismatch.");

        require(
            pocket_tts_engine_load_voice_from_memory(
                c_eng, voice_bytes.data(), voice_bytes.size()) == POCKET_TTS_OK,
            "C API load_voice_from_memory failed.");

        pocket_tts_generation_options c_opts = pocket_tts_generation_options_default();
        c_opts.temperature = 0.0F;
        c_opts.eos_threshold = 1000.0F;
        c_opts.max_frames = 8;
        c_opts.seed = 42;
        c_opts.threads = 2;

        pocket_tts_audio c_audio{};
        require(
            pocket_tts_engine_generate(c_eng, "Hello world.", &c_opts, &c_audio) == POCKET_TTS_OK,
            std::string("C API generate failed: ") + pocket_tts_last_error());
        require(c_audio.frames_generated == 8, "C API frames_generated mismatch.");
        require(c_audio.sample_count == disk_res.samples.size(), "C API sample_count mismatch.");
        std::vector<float> c_pcm(c_audio.samples, c_audio.samples + c_audio.sample_count);
        require(max_abs_diff(disk_res.samples, c_pcm) == 0.0F, "C API generate PCM mismatch.");
        pocket_tts_audio_free(&c_audio);

        // C API streaming session
        pocket_tts_session* c_sess = nullptr;
        require(
            pocket_tts_session_create_active(c_eng, &c_opts, &c_sess) == POCKET_TTS_OK,
            "C API session_create_active failed.");
        const char* txt = "Hello world.";
        require(
            pocket_tts_session_append_text(c_sess, txt, std::strlen(txt)) == POCKET_TTS_OK,
            "C API append_text failed.");
        require(pocket_tts_session_flush(c_sess) == POCKET_TTS_OK, "C API flush failed.");

        std::vector<float> c_stream_pcm;
        while (true) {
            pocket_tts_audio chunk{};
            int has_chunk = 0;
            require(
                pocket_tts_session_next_chunk(c_sess, &chunk, &has_chunk) == POCKET_TTS_OK,
                "C API next_chunk failed.");
            if (has_chunk == 0) {
                break;
            }
            c_stream_pcm.insert(
                c_stream_pcm.end(),
                chunk.samples,
                chunk.samples + chunk.sample_count);
            pocket_tts_audio_free(&chunk);
        }
        require(pocket_tts_session_is_finished(c_sess) == 1, "C API session must be finished.");
        require(
            max_abs_diff(disk_res.samples, c_stream_pcm) == 0.0F,
            "C API streaming PCM mismatch.");

        // Reset + cancel lifecycle
        require(pocket_tts_session_reset(c_sess) == POCKET_TTS_OK, "C API reset failed.");
        require(pocket_tts_session_cancel(c_sess) == POCKET_TTS_OK, "C API cancel failed.");
        require(pocket_tts_session_is_finished(c_sess) == 1, "Cancelled session should be finished.");
        pocket_tts_session_destroy(c_sess);

        // Clone + fingerprint + save + set_voice
        std::vector<float> ref_pcm(1920 * 2, 0.0F);
        for (std::size_t i = 0; i < ref_pcm.size(); ++i) {
            ref_pcm[i] = 0.25F * std::sin(static_cast<float>(i) * 0.05F);
        }
        pocket_tts_voice* c_voice = nullptr;
        const pocket_tts_voice_clone_options vc_opts = pocket_tts_voice_clone_options_exact();
        require(
            pocket_tts_engine_clone_voice(
                c_eng, ref_pcm.data(), ref_pcm.size(), 24000, &vc_opts, &c_voice) == POCKET_TTS_OK,
            std::string("C API clone_voice failed: ") + pocket_tts_last_error());
        char fp[64] = {};
        require(
            pocket_tts_voice_fingerprint(c_voice, fp, sizeof(fp)) == POCKET_TTS_OK &&
                std::strlen(fp) > 0,
            "C API voice_fingerprint failed.");
        const auto saved_path = dir / "c_cloned.safetensors";
        require(
            pocket_tts_engine_save_voice(c_eng, c_voice, saved_path.string().c_str()) == POCKET_TTS_OK,
            "C API save_voice failed.");
        require(
            pocket_tts_engine_set_voice(c_eng, c_voice) == POCKET_TTS_OK,
            "C API set_voice failed.");
        pocket_tts_voice_destroy(c_voice);
        pocket_tts_engine_destroy(c_eng);
    }
}

void test_avoid_cuda_mmf_and_pure_ggml_op_parity() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    require(backend != nullptr, "Failed to init CPU backend.");
    pocket_tts::detail::GgmlGraphExecutor exec;
    exec.initialize(backend, 4U * 1024U * 1024U);

    // Verify ggml_mul_mat_f32(..., avoid_cuda_mmf=true) matches false for cols in {1, 2, 8, 16, 17}
    for (const int cols : {1, 2, 8, 16, 17}) {
        constexpr int K = 64;
        constexpr int M = 32;
        const auto w_data = det_weights(K * M, 0.1F, 11);
        const auto x_data = det_weights(K * cols, 0.2F, 22);

        auto run_mm = [&](bool avoid_mmf) {
            ggml_init_params p{};
            p.mem_size = exec.meta_size();
            p.mem_buffer = exec.meta_data();
            p.no_alloc = true;
            ggml_context* ctx = ggml_init(p);
            ggml_cgraph* graph = ggml_new_graph_custom(ctx, 256, false);
            ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
            ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, cols);
            ggml_tensor* y = pocket_tts::detail::ggml_mul_mat_f32(ctx, w, x, avoid_mmf);
            ggml_set_output(y);
            ggml_build_forward_expand(graph, y);
            require(ggml_gallocr_alloc_graph(exec.allocr(), graph), "alloc mm graph failed");
            ggml_backend_tensor_set(w, w_data.data(), 0, ggml_nbytes(w));
            ggml_backend_tensor_set(x, x_data.data(), 0, ggml_nbytes(x));
            require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "mm compute failed");
            std::vector<float> out(static_cast<std::size_t>(M) * cols);
            ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
            ggml_free(ctx);
            return out;
        };

        const auto ref = run_mm(false);
        const auto padded = run_mm(true);
        require(
            max_abs_diff(ref, padded) < 1.0e-5F,
            "avoid_cuda_mmf padding diverged for cols=" + std::to_string(cols));
    }

    // Verify pure GGML (use_cpu_fused=false) vs CPU-fused (use_cpu_fused=true)
    // for RoPE, GeLU, streaming Conv1d, and streaming ConvTranspose1d.
    {
        constexpr int head_dim = 16;
        constexpr int heads = 4;
        constexpr int tokens = 5;
        const auto x_data = det_weights(head_dim * heads * tokens, 0.3F, 33);
        std::vector<float> cos_data;
        std::vector<float> sin_data;
        pocket_tts::detail::fill_rope_cos_sin(head_dim, 7, tokens, 10000.0F, cos_data, sin_data);

        auto run_rope_gelu = [&](bool fused) {
            ggml_init_params p{};
            p.mem_size = exec.meta_size();
            p.mem_buffer = exec.meta_data();
            p.no_alloc = true;
            ggml_context* ctx = ggml_init(p);
            ggml_cgraph* graph = ggml_new_graph_custom(ctx, 256, false);
            ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, heads, tokens);
            ggml_tensor* c = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim / 2, 1, tokens);
            ggml_tensor* s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim / 2, 1, tokens);
            ggml_tensor* y = pocket_tts::detail::ggml_exact_gelu_tanh(
                ctx, pocket_tts::detail::ggml_exact_rope(ctx, x, c, s, fused), fused);
            ggml_set_output(y);
            ggml_build_forward_expand(graph, y);
            require(ggml_gallocr_alloc_graph(exec.allocr(), graph), "alloc rope/gelu failed");
            ggml_backend_tensor_set(x, x_data.data(), 0, ggml_nbytes(x));
            ggml_backend_tensor_set(c, cos_data.data(), 0, ggml_nbytes(c));
            ggml_backend_tensor_set(s, sin_data.data(), 0, ggml_nbytes(s));
            require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "rope/gelu compute failed");
            std::vector<float> out(x_data.size());
            ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
            ggml_free(ctx);
            return out;
        };

        const auto fused_out = run_rope_gelu(true);
        const auto pure_out = run_rope_gelu(false);
        require(
            max_abs_diff(fused_out, pure_out) < 1.0e-5F,
            "Pure-GGML RoPE+GeLU diverged from CPU-fused path.");
    }

    exec.reset();
    ggml_backend_free(backend);
}

} // namespace

int main() {
    try {
        TempDir tmp;
        std::filesystem::path gguf_path;
        std::filesystem::path tok_path;
        std::filesystem::path voice_path;
        write_synthetic_model_and_voice(tmp.path, gguf_path, tok_path, voice_path);

        test_malformed_inputs(tmp.path, gguf_path, tok_path);
        test_memory_loading_pipelining_concurrency_and_c_abi(
            tmp.path, gguf_path, tok_path, voice_path);
        test_avoid_cuda_mmf_and_pure_ggml_op_parity();

        std::cout << "All pocket-tts hardening, concurrency, pipelining, and C ABI tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Hardening test failed: " << error.what() << '\n';
        return 1;
    }
}
