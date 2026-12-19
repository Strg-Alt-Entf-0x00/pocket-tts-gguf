#include "pocket_tts/converter.hpp"
#include "pocket_tts/engine.hpp"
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
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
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

std::uint16_t float_to_f16(float value) {
    return ggml_fp32_to_fp16(value);
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() /
               ("pocket-tts-parity-test-" + std::to_string(stamp));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// ---------------------------------------------------------------------------
// 1. GGML MatMul Runner vs double-precision scalar reference across dtypes
// ---------------------------------------------------------------------------
void test_ggml_matmul_parity() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    require(backend != nullptr, "Failed to initialize GGML CPU backend.");
    pocket_tts::detail::GgmlMatMulRunner runner;
    runner.initialize(backend);

    constexpr int rows = 64;
    constexpr int cols = 256; // 256-aligned so Q4_K / Q6_K super-blocks work
    constexpr int batch = 5;

    std::vector<float> weight_f32(static_cast<std::size_t>(rows) * cols);
    for (std::size_t i = 0; i < weight_f32.size(); ++i) {
        weight_f32[i] = 0.08F * std::sin(static_cast<float>(i) * 0.071F + 0.3F);
    }
    std::vector<float> input(static_cast<std::size_t>(batch) * cols);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = 0.5F * std::cos(static_cast<float>(i) * 0.113F - 0.2F);
    }
    std::vector<float> bias(rows);
    for (int r = 0; r < rows; ++r) {
        bias[static_cast<std::size_t>(r)] = 0.02F * static_cast<float>(r - rows / 2);
    }

    // Reference double-precision output: [batch, rows]
    std::vector<double> ref(static_cast<std::size_t>(batch) * rows, 0.0);
    for (int b = 0; b < batch; ++b) {
        for (int r = 0; r < rows; ++r) {
            double sum = bias[static_cast<std::size_t>(r)];
            for (int c = 0; c < cols; ++c) {
                sum += static_cast<double>(weight_f32[static_cast<std::size_t>(r) * cols + c]) *
                       static_cast<double>(input[static_cast<std::size_t>(b) * cols + c]);
            }
            ref[static_cast<std::size_t>(b) * rows + r] = sum;
        }
    }

    const std::array<std::pair<ggml_type, double>, 6> cases = {{
        {GGML_TYPE_F32, 1.0e-5},
        {GGML_TYPE_F16, 2.0e-3},
        {GGML_TYPE_BF16, 1.0e-2},
        {GGML_TYPE_Q8_0, 0.999}, // cosine similarity threshold for quantized types
        {GGML_TYPE_Q6_K, 0.998},
        {GGML_TYPE_Q4_K, 0.990},
    }};

    for (const auto& [type, threshold] : cases) {
        ggml_init_params params{};
        params.mem_size = ggml_tensor_overhead() * 4U;
        params.mem_buffer = nullptr;
        params.no_alloc = true;
        ggml_context* ctx = ggml_init(params);
        require(ctx != nullptr, "Could not create GGML test context.");
        ggml_tensor* w = ggml_new_tensor_2d(ctx, type, cols, rows);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        require(buf != nullptr, "Could not allocate GGML backend tensor.");

        const std::size_t nbytes = ggml_nbytes(w);
        std::vector<std::uint8_t> raw(nbytes);
        if (type == GGML_TYPE_F32) {
            std::memcpy(raw.data(), weight_f32.data(), nbytes);
        } else if (type == GGML_TYPE_F16) {
            auto* dst = reinterpret_cast<std::uint16_t*>(raw.data());
            for (std::size_t i = 0; i < weight_f32.size(); ++i) {
                dst[i] = float_to_f16(weight_f32[i]);
            }
        } else if (type == GGML_TYPE_BF16) {
            auto* dst = reinterpret_cast<std::uint16_t*>(raw.data());
            for (std::size_t i = 0; i < weight_f32.size(); ++i) {
                dst[i] = float_to_bf16(weight_f32[i]);
            }
        } else {
            const std::size_t written =
                ggml_quantize_chunk(type, weight_f32.data(), raw.data(), 0, rows, cols, nullptr);
            require(written == nbytes, "ggml_quantize_chunk byte count mismatch.");
        }
        ggml_backend_tensor_set(w, raw.data(), 0, nbytes);

        std::vector<float> out(static_cast<std::size_t>(batch) * rows, 0.0F);
        runner.mul_mat(w, input.data(), cols, rows, batch, out.data(), bias.data());

        if (!ggml_is_quantized(type)) {
            double max_err = 0.0;
            for (std::size_t i = 0; i < out.size(); ++i) {
                require(std::isfinite(out[i]), "Non-finite matmul output.");
                max_err = std::max(max_err, std::abs(static_cast<double>(out[i]) - ref[i]));
            }
            require(
                max_err <= threshold,
                std::string("MatMul parity failed for ") + ggml_type_name(type) +
                    " (max_err=" + std::to_string(max_err) + ").");
        } else {
            double dot = 0.0;
            double norm_a = 0.0;
            double norm_b = 0.0;
            for (std::size_t i = 0; i < out.size(); ++i) {
                require(std::isfinite(out[i]), "Non-finite quantized matmul output.");
                dot += static_cast<double>(out[i]) * ref[i];
                norm_a += static_cast<double>(out[i]) * out[i];
                norm_b += ref[i] * ref[i];
            }
            const double cosine = dot / (std::sqrt(norm_a * norm_b) + 1.0e-12);
            require(
                cosine >= threshold,
                std::string("Quantized MatMul cosine similarity too low for ") +
                    ggml_type_name(type) + " (cos=" + std::to_string(cosine) + ").");
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    runner.reset();
    ggml_backend_free(backend);
}

// ---------------------------------------------------------------------------
// 2. Optimized apply_rope vs naive reference
// ---------------------------------------------------------------------------
void test_rope_parity() {
    constexpr int tokens = 5;
    constexpr int heads = 8;
    constexpr int kv_heads = 4;
    constexpr int head_dim = 64;
    constexpr int offset = 13;
    constexpr float max_period = 10000.0F;

    std::vector<float> q_opt(static_cast<std::size_t>(tokens) * heads * head_dim);
    std::vector<float> k_opt(static_cast<std::size_t>(tokens) * kv_heads * head_dim);
    for (std::size_t i = 0; i < q_opt.size(); ++i) {
        q_opt[i] = std::sin(static_cast<float>(i) * 0.17F);
    }
    for (std::size_t i = 0; i < k_opt.size(); ++i) {
        k_opt[i] = std::cos(static_cast<float>(i) * 0.23F);
    }
    std::vector<float> q_ref = q_opt;
    std::vector<float> k_ref = k_opt;

    pocket_tts::detail::apply_rope(
        q_opt.data(), k_opt.data(), tokens, heads, kv_heads, head_dim, offset, max_period);

    const int half = head_dim / 2;
    for (int t = 0; t < tokens; ++t) {
        const double pos = static_cast<double>(offset + t);
        for (int h = 0; h < heads; ++h) {
            float* ptr = q_ref.data() + (static_cast<std::size_t>(t) * heads + h) * head_dim;
            for (int d = 0; d < half; ++d) {
                const double theta = pos * std::exp(-std::log(static_cast<double>(max_period)) * (2.0 * d / head_dim));
                const float c = static_cast<float>(std::cos(theta));
                const float s = static_cast<float>(std::sin(theta));
                const float r = ptr[2 * d];
                const float im = ptr[2 * d + 1];
                ptr[2 * d] = r * c - im * s;
                ptr[2 * d + 1] = r * s + im * c;
            }
        }
        for (int h = 0; h < kv_heads; ++h) {
            float* ptr = k_ref.data() + (static_cast<std::size_t>(t) * kv_heads + h) * head_dim;
            for (int d = 0; d < half; ++d) {
                const double theta = pos * std::exp(-std::log(static_cast<double>(max_period)) * (2.0 * d / head_dim));
                const float c = static_cast<float>(std::cos(theta));
                const float s = static_cast<float>(std::sin(theta));
                const float r = ptr[2 * d];
                const float im = ptr[2 * d + 1];
                ptr[2 * d] = r * c - im * s;
                ptr[2 * d + 1] = r * s + im * c;
            }
        }
    }

    for (std::size_t i = 0; i < q_opt.size(); ++i) {
        require(std::abs(q_opt[i] - q_ref[i]) < 1.0e-5F, "RoPE Q mismatch.");
    }
    for (std::size_t i = 0; i < k_opt.size(); ++i) {
        require(std::abs(k_opt[i] - k_ref[i]) < 1.0e-5F, "RoPE K mismatch.");
    }
}

// ---------------------------------------------------------------------------
// 3. Streaming vs batch equivalence for Conv1d, ConvTranspose1d, DepthwiseConvTr
// ---------------------------------------------------------------------------
void test_audio_conv_streaming_parity() {
    // Conv1d (stride 2, kernel 5, replicate_first = true)
    {
        constexpr int in_ch = 4;
        constexpr int out_ch = 6;
        constexpr int kernel = 5;
        constexpr int stride = 2;
        constexpr int frames = 12;
        std::vector<float> w(static_cast<std::size_t>(out_ch) * kernel * in_ch);
        std::vector<float> b(out_ch);
        std::vector<float> x(static_cast<std::size_t>(frames) * in_ch);
        for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.1F * std::sin(static_cast<float>(i));
        for (std::size_t i = 0; i < b.size(); ++i) b[i] = 0.05F * static_cast<float>(i);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::cos(static_cast<float>(i) * 0.3F);

        pocket_tts::detail::conv1d_state batch_state(in_ch, out_ch, kernel, stride, true);
        std::vector<float> batch_out;
        std::vector<float> scratch;
        pocket_tts::detail::conv1d_forward(
            batch_state, w.data(), b.data(), x.data(), frames, batch_out, scratch);

        pocket_tts::detail::conv1d_state stream_state(in_ch, out_ch, kernel, stride, true);
        std::vector<float> stream_out;
        std::vector<float> chunk_out;
        for (int f = 0; f < frames; f += stride) {
            pocket_tts::detail::conv1d_forward(
                stream_state,
                w.data(),
                b.data(),
                x.data() + static_cast<std::size_t>(f) * in_ch,
                stride,
                chunk_out,
                scratch);
            stream_out.insert(stream_out.end(), chunk_out.begin(), chunk_out.end());
        }
        require(batch_out.size() == stream_out.size(), "Conv1d streaming size mismatch.");
        for (std::size_t i = 0; i < batch_out.size(); ++i) {
            require(std::abs(batch_out[i] - stream_out[i]) < 1.0e-5F, "Conv1d streaming mismatch.");
        }
    }

    // ConvTranspose1d (stride 4, kernel 8)
    {
        constexpr int in_ch = 5;
        constexpr int out_ch = 3;
        constexpr int kernel = 8;
        constexpr int stride = 4;
        constexpr int frames = 6;
        std::vector<float> w(static_cast<std::size_t>(out_ch) * kernel * in_ch);
        std::vector<float> b(out_ch);
        std::vector<float> x(static_cast<std::size_t>(frames) * in_ch);
        for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.09F * std::cos(static_cast<float>(i));
        for (std::size_t i = 0; i < b.size(); ++i) b[i] = -0.02F * static_cast<float>(i);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.25F);

        pocket_tts::detail::convtranspose_state batch_state(in_ch, out_ch, kernel, stride);
        std::vector<float> batch_out;
        pocket_tts::detail::convtranspose_forward(
            batch_state, w.data(), b.data(), x.data(), frames, batch_out);

        pocket_tts::detail::convtranspose_state stream_state(in_ch, out_ch, kernel, stride);
        std::vector<float> stream_out;
        std::vector<float> chunk_out;
        for (int f = 0; f < frames; ++f) {
            pocket_tts::detail::convtranspose_forward(
                stream_state,
                w.data(),
                b.data(),
                x.data() + static_cast<std::size_t>(f) * in_ch,
                1,
                chunk_out);
            stream_out.insert(stream_out.end(), chunk_out.begin(), chunk_out.end());
        }
        require(batch_out.size() == stream_out.size(), "ConvTranspose1d streaming size mismatch.");
        for (std::size_t i = 0; i < batch_out.size(); ++i) {
            require(
                std::abs(batch_out[i] - stream_out[i]) < 1.0e-5F,
                "ConvTranspose1d streaming mismatch.");
        }
    }

    // Depthwise ConvTranspose1d (stride 16, kernel 32)
    {
        constexpr int ch = 8;
        constexpr int kernel = 32;
        constexpr int stride = 16;
        constexpr int frames = 4;
        std::vector<float> w(static_cast<std::size_t>(ch) * kernel);
        std::vector<float> x(static_cast<std::size_t>(frames) * ch);
        for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.1F * std::sin(static_cast<float>(i) * 0.37F);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::cos(static_cast<float>(i) * 0.19F);

        pocket_tts::detail::convtranspose_state batch_state(ch, ch, kernel, stride);
        std::vector<float> batch_out;
        pocket_tts::detail::depthwise_convtranspose_forward(
            batch_state, w.data(), x.data(), frames, batch_out);

        pocket_tts::detail::convtranspose_state stream_state(ch, ch, kernel, stride);
        std::vector<float> stream_out;
        std::vector<float> chunk_out;
        for (int f = 0; f < frames; ++f) {
            pocket_tts::detail::depthwise_convtranspose_forward(
                stream_state,
                w.data(),
                x.data() + static_cast<std::size_t>(f) * ch,
                1,
                chunk_out);
            stream_out.insert(stream_out.end(), chunk_out.begin(), chunk_out.end());
        }
        require(batch_out.size() == stream_out.size(), "Depthwise ConvTranspose1d size mismatch.");
        for (std::size_t i = 0; i < batch_out.size(); ++i) {
            require(
                std::abs(batch_out[i] - stream_out[i]) < 1.0e-5F,
                "Depthwise ConvTranspose1d streaming mismatch.");
        }
    }
}

// ---------------------------------------------------------------------------
// 4. end_voice_prompt_on_pause edge cases (matching upstream audio_utils.py)
// ---------------------------------------------------------------------------
void test_end_voice_prompt_on_pause() {
    // Case A: Speech followed by long trailing silence should trim trailing silence
    // and end with an 80 ms (1920 sample) zero pause.
    std::vector<float> speech(24000, 0.0F);
    for (int i = 0; i < 9600; ++i) {
        speech[static_cast<std::size_t>(i)] =
            0.3F * std::sin(2.0F * 3.14159265F * 300.0F * static_cast<float>(i) / 24000.0F);
    }
    const auto trimmed = pocket_tts::detail::end_voice_prompt_on_pause(speech, 24000);
    require(trimmed.size() < speech.size(), "Expected trailing silence to be trimmed.");
    require(trimmed.size() >= 1920, "Trimmed audio should keep trailing pause.");
    for (std::size_t i = trimmed.size() - 1920; i < trimmed.size(); ++i) {
        require(trimmed[i] == 0.0F, "Expected trailing 80ms silence pause.");
    }

    // Case B: Upstream audio_utils.py computes RMS strictly on full 20 ms (480-sample)
    // frames and discards any partial < 20 ms tail frame.
    std::vector<float> partial_tail(480 + 100, 0.25F);
    const auto trimmed_partial = pocket_tts::detail::end_voice_prompt_on_pause(partial_tail, 24000);
    require(
        trimmed_partial.size() == 480U + 1920U,
        "Expected partial <20ms tail to be dropped and followed by 80ms silence.");
    for (std::size_t i = 480U; i < trimmed_partial.size(); ++i) {
        require(trimmed_partial[i] == 0.0F, "Expected trailing 80ms silence after full frame.");
    }

    // Loud full frame 0, silent full frame 1, loud partial tail -> cuts at frame 0 (480).
    std::vector<float> loud_tail_after_silence(960 + 100, 0.0F);
    for (std::size_t i = 0; i < 480; ++i) {
        loud_tail_after_silence[i] = 0.25F;
    }
    for (std::size_t i = 960; i < loud_tail_after_silence.size(); ++i) {
        loud_tail_after_silence[i] = 0.25F;
    }
    const auto trimmed_loud_tail =
        pocket_tts::detail::end_voice_prompt_on_pause(loud_tail_after_silence, 24000);
    require(
        trimmed_loud_tail.size() == 480U + 1920U,
        "Expected silent full frame and loud partial tail to be trimmed.");

    // Case C: All-silence input must not crash or return empty.
    std::vector<float> silence(4800, 0.0F);
    const auto silence_out = pocket_tts::detail::end_voice_prompt_on_pause(silence, 24000);
    require(!silence_out.empty(), "All-silence input produced empty result.");

    // Case D: Very short clip (< 480 samples).
    std::vector<float> tiny(120, 0.2F);
    const auto tiny_out = pocket_tts::detail::end_voice_prompt_on_pause(tiny, 24000);
    require(!tiny_out.empty(), "Very short clip failed.");
}

// ---------------------------------------------------------------------------
// 5. Voice I/O safety (no SIGFPE on unsupported dtype, F16 accepted)
// ---------------------------------------------------------------------------
void test_voice_io_safety(const std::filesystem::path& dir) {
    // Unsupported dtype F64 must throw std::runtime_error (not divide-by-zero).
    const auto bad_path = dir / "bad_voice.safetensors";
    {
        const std::string header =
            R"({"transformer.layers.0.self_attn.cache":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}})";
        std::ofstream out(bad_path, std::ios::binary);
        write_u64_le(out, header.size());
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        const std::array<char, 8> zeros{};
        out.write(zeros.data(), 8);
    }
    {
        std::ifstream in(bad_path, std::ios::binary);
        const auto sf = pocket_tts::detail::read_safetensor_header(bad_path, in);
        std::vector<std::uint64_t> shape;
        std::string dtype;
        bool threw = false;
        try {
            (void)pocket_tts::detail::read_safetensor_tensor(
                bad_path, sf, "transformer.layers.0.self_attn.cache", shape, dtype);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "Unsupported F64 voice tensor must throw runtime_error.");
    }

    // F16 voice tensor must decode accurately.
    const auto f16_path = dir / "f16_voice.safetensors";
    {
        const std::string header =
            R"({"v":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})";
        std::ofstream out(f16_path, std::ios::binary);
        write_u64_le(out, header.size());
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        const std::array<std::uint16_t, 2> vals = {float_to_f16(1.5F), float_to_f16(-0.25F)};
        out.write(reinterpret_cast<const char*>(vals.data()), 4);
    }
    {
        std::ifstream in(f16_path, std::ios::binary);
        const auto sf = pocket_tts::detail::read_safetensor_header(f16_path, in);
        std::vector<std::uint64_t> shape;
        std::string dtype;
        const auto values = pocket_tts::detail::read_safetensor_tensor(
            f16_path, sf, "v", shape, dtype);
        require(dtype == "F16" && values.size() == 2, "F16 voice tensor shape mismatch.");
        require(std::abs(values[0] - 1.5F) < 1e-3F, "F16 value[0] mismatch.");
        require(std::abs(values[1] - (-0.25F)) < 1e-3F, "F16 value[1] mismatch.");
    }

    const auto upstream_path = dir / "upstream_voice.safetensors";
    {
        const std::string header =
            R"({"transformer.layers.0.self_attn/cache":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
        std::ofstream out(upstream_path, std::ios::binary);
        write_u64_le(out, header.size());
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        const std::array<float, 2> values = {1.25F, -0.5F};
        out.write(reinterpret_cast<const char*>(values.data()), sizeof(values));
    }
    {
        std::ifstream in(upstream_path, std::ios::binary);
        const auto sf = pocket_tts::detail::read_safetensor_header(upstream_path, in);
        std::vector<std::uint64_t> shape;
        std::string dtype;
        const auto values = pocket_tts::detail::read_safetensor_tensor(
            upstream_path, sf, "transformer.layers.0.self_attn.cache", shape, dtype);
        require(dtype == "F32" && shape == std::vector<std::uint64_t>{2} &&
                    values == std::vector<float>{1.25F, -0.5F},
                "Upstream slash-separated voice tensor key was not loaded.");
    }
}

// ---------------------------------------------------------------------------
// 6. Tokenizer (tokenizer.json Unigram + BPE) & multilingual text normalization
// ---------------------------------------------------------------------------
std::filesystem::path write_unigram_tokenizer_json(const std::filesystem::path& path) {
    // Minimal HuggingFace Unigram tokenizer.json covering ASCII, punctuation,
    // spaces (Metaspace ▁ = \u2581), and UTF-8 German/Spanish characters.
    const std::string json = R"({
  "version": "1.0",
  "pre_tokenizer": {
    "type": "Metaspace",
    "replacement": "▁",
    "prepend_scheme": "always"
  },
  "decoder": {
    "type": "Metaspace",
    "replacement": "▁",
    "prepend_scheme": "always"
  },
  "model": {
    "type": "Unigram",
    "unk_id": 0,
    "vocab": [
      ["<unk>", 0.0],
      ["▁", -1.0],
      ["▁Hello", -0.5],
      ["▁world", -0.5],
      ["▁How", -0.5],
      ["▁are", -0.5],
      ["▁you", -0.5],
      ["▁Hallo", -0.5],
      ["▁Welt", -0.5],
      ["▁über", -0.5],
      ["▁Größe", -0.5],
      ["▁Dr", -0.6],
      ["▁Miller", -0.6],
      ["▁It", -0.6],
      ["▁costs", -0.6],
      ["▁$822", -0.6],
      ["95", -0.6],
      ["▁right", -0.6],
      [".", -1.0],
      [",", -1.0],
      ["!", -1.0],
      ["?", -1.0],
      ["a", -3.0], ["b", -3.0], ["c", -3.0], ["d", -3.0], ["e", -3.0],
      ["f", -3.0], ["g", -3.0], ["h", -3.0], ["i", -3.0], ["j", -3.0],
      ["k", -3.0], ["l", -3.0], ["m", -3.0], ["n", -3.0], ["o", -3.0],
      ["p", -3.0], ["q", -3.0], ["r", -3.0], ["s", -3.0], ["t", -3.0],
      ["u", -3.0], ["v", -3.0], ["w", -3.0], ["x", -3.0], ["y", -3.0],
      ["z", -3.0], ["A", -3.0], ["H", -3.0], ["S", -3.0], ["W", -3.0],
      ["0", -3.0], ["1", -3.0], ["2", -3.0], ["3", -3.0], ["4", -3.0],
      ["5", -3.0], ["6", -3.0], ["7", -3.0], ["8", -3.0], ["9", -3.0],
      ["$", -3.0], ["ä", -3.0], ["ö", -3.0], ["ü", -3.0], ["ß", -3.0]
    ]
  }
})";
    std::ofstream out(path, std::ios::binary);
    out << json;
    out.close();
    return path;
}

std::filesystem::path write_bpe_tokenizer_json(const std::filesystem::path& path) {
    const std::string json = R"({
  "version": "1.0",
  "pre_tokenizer": {
    "type": "Metaspace",
    "replacement": "▁",
    "prepend_scheme": "always"
  },
  "decoder": {
    "type": "Metaspace",
    "replacement": "▁",
    "prepend_scheme": "always"
  },
  "model": {
    "type": "BPE",
    "vocab": {
      "<unk>": 0,
      "▁": 1,
      "h": 2,
      "i": 3,
      "▁h": 4,
      "▁hi": 5,
      "!": 6
    },
    "merges": [
      "▁ h",
      "▁h i"
    ]
  }
})";
    std::ofstream out(path, std::ios::binary);
    out << json;
    out.close();
    return path;
}

void test_tokenizer_and_multilingual_text(const std::filesystem::path& dir) {
    // Unigram tokenizer.json
    const auto uni_path = write_unigram_tokenizer_json(dir / "unigram_tokenizer.json");
    pocket_tts::detail::Tokenizer uni;
    uni.load(uni_path);
    require(uni.is_loaded(), "Unigram tokenizer.json failed to load.");
    require(uni.vocab_size() > 60, "Unigram vocab size unexpectedly small.");

    const auto ids = uni.encode("Hello world.");
    require(ids.size() == 3, "Expected [▁Hello, ▁world, .] tokens.");
    require(uni.decode(ids) == "Hello world.", "Unigram decode round-trip mismatch.");

    const auto de_ids = uni.encode("Hallo Welt über Größe.");
    require(!de_ids.empty(), "German UTF-8 encode failed.");
    require(uni.decode(de_ids) == "Hallo Welt über Größe.", "German UTF-8 decode round-trip mismatch.");

    // BPE tokenizer.json
    const auto bpe_path = write_bpe_tokenizer_json(dir / "bpe_tokenizer.json");
    pocket_tts::detail::Tokenizer bpe;
    bpe.load(bpe_path);
    require(bpe.is_loaded(), "BPE tokenizer.json failed to load.");
    const auto bpe_ids = bpe.encode("hi!");
    require(bpe_ids.size() == 2 && bpe_ids[0] == 5 && bpe_ids[1] == 6, "BPE merges did not apply.");
    require(bpe.decode(bpe_ids) == "hi!", "BPE decode round-trip mismatch.");

    // Multilingual normalization (German quotes, semicolons, em-dash, stray punctuation)
    const auto de_map = pocket_tts::detail::default_replace_characters_for_language("german");
    require(
        pocket_tts::detail::default_remove_semicolons_for_language("german"),
        "German default_remove_semicolons should be true.");
    const std::string de_norm = pocket_tts::detail::normalize_text(
        "„Hallo“; Welt — über Größe", true, true, true, false, de_map);
    require(de_norm.find("„") == std::string::npos, "German opening quote not stripped.");
    require(de_norm.find("“") == std::string::npos, "German closing quote not stripped.");
    require(de_norm.find(';') == std::string::npos, "German semicolon not removed.");
    require(de_norm.find("—") == std::string::npos, "German em-dash not replaced.");
    require(de_norm.back() == '.', "Terminal punctuation not appended.");

    // Spanish inverted punctuation removal + 24L language variant parity
    const auto es_map = pocket_tts::detail::default_replace_characters_for_language("spanish");
    const auto es24_map = pocket_tts::detail::default_replace_characters_for_language("spanish_24l");
    require(es_map == es24_map, "spanish_24l should share Spanish replace_characters.");
    const std::string es_norm = pocket_tts::detail::normalize_text(
        "¡Hola! ¿Qué tal?", false, true, true, false, es_map);
    require(es_norm.find("¡") == std::string::npos && es_norm.find("¿") == std::string::npos,
            "Spanish inverted punctuation was not stripped.");
    require(
        pocket_tts::detail::default_remove_semicolons_for_language("french_24l"),
        "french_24l default_remove_semicolons should be true.");

    // UTF-8 Latin-1 Supplement first-letter capitalization (ä/ö/ü/é -> Ä/Ö/Ü/É)
    const std::string umlaut_norm = pocket_tts::detail::normalize_text(
        "über den Fluss", true, true, true, false, de_map);
    require(umlaut_norm == "Über den Fluss.",
            "German leading UTF-8 umlaut was not capitalized.");
    const std::string french_accent_norm = pocket_tts::detail::normalize_text(
        "école primaire", true, true, true, false,
        pocket_tts::detail::default_replace_characters_for_language("french_24l"));
    require(french_accent_norm == "École primaire.",
            "French leading UTF-8 accented letter was not capitalized.");

    // Decimal number gluing during chunk splitting: "$822.95," must NOT split at "."
    const auto decimal_chunks = pocket_tts::detail::split_text(
        uni, "It costs $822.95, right?", 50);
    require(decimal_chunks.size() == 1, "Decimal amount caused spurious sentence split.");
    require(
        decimal_chunks[0].find("$822.95,") != std::string::npos,
        "Decimal amount formatting was corrupted.");

    // Incremental extract_streaming_segments keeps trailing incomplete clause buffered
    std::string pending = "Hello world. How are";
    const auto ready = pocket_tts::detail::extract_streaming_segments(pending, uni, 50, false);
    require(ready.size() == 1 && ready[0] == "Hello world.",
            "extract_streaming_segments should emit completed sentence only.");
    require(pending == "How are", "Incomplete tail should remain buffered.");

    pending += " you?";
    const auto flushed = pocket_tts::detail::extract_streaming_segments(pending, uni, 50, true);
    require(flushed.size() == 1 && flushed[0] == "How are you?",
            "Flushed streaming segments did not drain remaining sentence.");
    require(pending.empty(), "Pending buffer should be empty after flush.");
}

// ---------------------------------------------------------------------------
// 7. Synthetic full Pocket TTS checkpoint builder + end-to-end Engine tests
// ---------------------------------------------------------------------------
struct SyntheticModelConfig {
    int vocab_size = 66;
    int latent_dim = 8;
    int flow_layers = 2;
    int flow_d_model = 256; // 256-aligned so Q4_K/Q6_K quantize cleanly!
    int flow_attn_dim = 0;  // 0 -> equals flow_d_model
    int flow_heads = 4;
    int flow_kv_heads = 0;  // 0 -> equals flow_heads
    int flow_conditioner_rank = 0; // >0 adds low-rank flow_lm.conditioner.proj.weight
    int flow_ffn = 256;
    int flow_depth = 2;
    int flow_dim = 64;
    int flow_z_dim = 0; // >0 adds flow_lm.z_proj.weight
    bool drifting = false; // 0 time embeds
    bool insert_bos_before_voice = false;
    bool has_voice_cloning = true;
    int mimi_dec_layers = 2;
    int mimi_dec_d_model = 64;
    int mimi_enc_layers = 2;
    int mimi_enc_d_model = 64;
    bool downsample_to_latent = false; // true -> v2 inner_dim=latent_dim; false -> b6369a24 outer_dim=mimi_enc_d_model
    float eos_bias = -10.0F;
};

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

void write_synthetic_checkpoint(
    const std::filesystem::path& path,
    const SyntheticModelConfig& cfg) {
    std::vector<TensorEntry> ts;
    std::size_t s = 1;
    auto add = [&](const std::string& name,
                   const std::string& dtype,
                   std::vector<std::uint64_t> shape,
                   std::vector<float> data) {
        std::size_t expected = 1;
        for (const auto d : shape) expected *= static_cast<std::size_t>(d);
        require(data.size() == expected, "Synthetic tensor size mismatch for " + name);
        ts.push_back({name, dtype, std::move(shape), std::move(data)});
        ++s;
    };

    const int D = cfg.flow_d_model;
    const int attn_dim = cfg.flow_attn_dim > 0 ? cfg.flow_attn_dim : D;
    const int kv_heads = cfg.flow_kv_heads > 0 ? cfg.flow_kv_heads : cfg.flow_heads;
    const int head_dim = attn_dim / cfg.flow_heads;
    const int kv_dim = kv_heads * head_dim;
    const int in_proj_out = attn_dim + 2 * kv_dim;
    const int Z = cfg.latent_dim;
    const int FFN = cfg.flow_ffn;
    const int cond_dim = cfg.flow_z_dim > 0 ? cfg.flow_z_dim : D;

    // Flow LM core tensors
    add("flow_lm.bos_emb", "BF16", {static_cast<std::uint64_t>(Z)}, det_weights(Z, 0.05F, s));
    if (cfg.insert_bos_before_voice) {
        add("flow_lm.bos_before_voice", "F32", {static_cast<std::uint64_t>(D)}, det_weights(D, 0.05F, s));
    }
    add("flow_lm.emb_mean", "F32", {static_cast<std::uint64_t>(Z)}, ones_vec(Z, 0.0F));
    add("flow_lm.emb_std", "F32", {static_cast<std::uint64_t>(Z)}, ones_vec(Z, 1.0F));
    add("flow_lm.input_linear.weight", "BF16", {static_cast<std::uint64_t>(D), static_cast<std::uint64_t>(Z)}, det_weights(D * Z, 0.02F, s));
    add("flow_lm.out_norm.weight", "F32", {static_cast<std::uint64_t>(D)}, ones_vec(D, 1.0F));
    add("flow_lm.out_norm.bias", "F32", {static_cast<std::uint64_t>(D)}, ones_vec(D, 0.0F));
    if (cfg.flow_z_dim > 0) {
        add("flow_lm.z_proj.weight", "F32", {static_cast<std::uint64_t>(cfg.flow_z_dim), static_cast<std::uint64_t>(D)}, det_weights(cfg.flow_z_dim * D, 0.02F, s));
    }
    add("flow_lm.out_eos.weight", "F32", {1, static_cast<std::uint64_t>(cond_dim)}, det_weights(cond_dim, 0.01F, s));
    add("flow_lm.out_eos.bias", "F32", {1}, {cfg.eos_bias});
    if (cfg.flow_conditioner_rank > 0) {
        const int R = cfg.flow_conditioner_rank;
        add("flow_lm.conditioner.embed.weight", "BF16", {static_cast<std::uint64_t>(cfg.vocab_size), static_cast<std::uint64_t>(R)}, det_weights(cfg.vocab_size * R, 0.03F, s));
        add("flow_lm.conditioner.proj.weight", "F32", {static_cast<std::uint64_t>(D), static_cast<std::uint64_t>(R)}, det_weights(D * R, 0.03F, s));
    } else {
        add("flow_lm.conditioner.embed.weight", "BF16", {static_cast<std::uint64_t>(cfg.vocab_size), static_cast<std::uint64_t>(D)}, det_weights(cfg.vocab_size * D, 0.03F, s));
    }

    // Flow LM transformer layers
    for (int l = 0; l < cfg.flow_layers; ++l) {
        const std::string p = "flow_lm.transformer.layers." + std::to_string(l) + ".";
        add(p + "norm1.weight", "F32", {static_cast<std::uint64_t>(D)}, ones_vec(D, 1.0F));
        add(p + "norm1.bias", "F32", {static_cast<std::uint64_t>(D)}, ones_vec(D, 0.0F));
        add(p + "self_attn.in_proj.weight", "BF16", {static_cast<std::uint64_t>(in_proj_out), static_cast<std::uint64_t>(D)}, det_weights(in_proj_out * D, 0.015F, s));
        add(p + "self_attn.out_proj.weight", "BF16", {static_cast<std::uint64_t>(D), static_cast<std::uint64_t>(attn_dim)}, det_weights(D * attn_dim, 0.015F, s));
        add(p + "norm2.weight", "F32", {static_cast<std::uint64_t>(D)}, ones_vec(D, 1.0F));
        add(p + "norm2.bias", "F32", {static_cast<std::uint64_t>(D)}, ones_vec(D, 0.0F));
        add(p + "linear1.weight", "BF16", {static_cast<std::uint64_t>(FFN), static_cast<std::uint64_t>(D)}, det_weights(FFN * D, 0.015F, s));
        add(p + "linear2.weight", "BF16", {static_cast<std::uint64_t>(D), static_cast<std::uint64_t>(FFN)}, det_weights(D * FFN, 0.015F, s));
    }

    // Flow net (SimpleMLPAdaLN)
    const int FD = cfg.flow_dim;
    add("flow_lm.flow_net.cond_embed.weight", "F32", {static_cast<std::uint64_t>(FD), static_cast<std::uint64_t>(cond_dim)}, det_weights(FD * cond_dim, 0.02F, s));
    add("flow_lm.flow_net.cond_embed.bias", "F32", {static_cast<std::uint64_t>(FD)}, ones_vec(FD, 0.0F));
    add("flow_lm.flow_net.input_proj.weight", "F32", {static_cast<std::uint64_t>(FD), static_cast<std::uint64_t>(Z)}, det_weights(FD * Z, 0.02F, s));
    add("flow_lm.flow_net.input_proj.bias", "F32", {static_cast<std::uint64_t>(FD)}, ones_vec(FD, 0.0F));
    if (!cfg.drifting) {
        const int freq_dim = 32;
        for (int ti = 0; ti < 2; ++ti) {
            const std::string tp = "flow_lm.flow_net.time_embed." + std::to_string(ti) + ".";
            add(tp + "freqs", "F32", {static_cast<std::uint64_t>(freq_dim / 2)}, det_weights(freq_dim / 2, 0.5F, s));
            add(tp + "mlp.0.weight", "F32", {static_cast<std::uint64_t>(FD), static_cast<std::uint64_t>(freq_dim)}, det_weights(FD * freq_dim, 0.02F, s));
            add(tp + "mlp.0.bias", "F32", {static_cast<std::uint64_t>(FD)}, ones_vec(FD, 0.0F));
            add(tp + "mlp.2.weight", "F32", {static_cast<std::uint64_t>(FD), static_cast<std::uint64_t>(FD)}, det_weights(FD * FD, 0.02F, s));
            add(tp + "mlp.2.bias", "F32", {static_cast<std::uint64_t>(FD)}, ones_vec(FD, 0.0F));
            add(tp + "mlp.3.alpha", "F32", {static_cast<std::uint64_t>(FD)}, ones_vec(FD, 1.0F));
        }
    }
    for (int b = 0; b < cfg.flow_depth; ++b) {
        const std::string bp = "flow_lm.flow_net.res_blocks." + std::to_string(b) + ".";
        add(bp + "adaLN_modulation.1.weight", "F32", {static_cast<std::uint64_t>(3 * FD), static_cast<std::uint64_t>(FD)}, det_weights(3 * FD * FD, 0.02F, s));
        add(bp + "adaLN_modulation.1.bias", "F32", {static_cast<std::uint64_t>(3 * FD)}, ones_vec(3 * FD, 0.0F));
        add(bp + "in_ln.weight", "F32", {static_cast<std::uint64_t>(FD)}, ones_vec(FD, 1.0F));
        add(bp + "in_ln.bias", "F32", {static_cast<std::uint64_t>(FD)}, ones_vec(FD, 0.0F));
        add(bp + "mlp.0.weight", "F32", {static_cast<std::uint64_t>(FD), static_cast<std::uint64_t>(FD)}, det_weights(FD * FD, 0.02F, s));
        add(bp + "mlp.0.bias", "F32", {static_cast<std::uint64_t>(FD)}, ones_vec(FD, 0.0F));
        add(bp + "mlp.2.weight", "F32", {static_cast<std::uint64_t>(FD), static_cast<std::uint64_t>(FD)}, det_weights(FD * FD, 0.02F, s));
        add(bp + "mlp.2.bias", "F32", {static_cast<std::uint64_t>(FD)}, ones_vec(FD, 0.0F));
    }
    add("flow_lm.flow_net.final_layer.adaLN_modulation.1.weight", "F32", {static_cast<std::uint64_t>(2 * FD), static_cast<std::uint64_t>(FD)}, det_weights(2 * FD * FD, 0.02F, s));
    add("flow_lm.flow_net.final_layer.adaLN_modulation.1.bias", "F32", {static_cast<std::uint64_t>(2 * FD)}, ones_vec(2 * FD, 0.0F));
    add("flow_lm.flow_net.final_layer.linear.weight", "F32", {static_cast<std::uint64_t>(Z), static_cast<std::uint64_t>(FD)}, det_weights(Z * FD, 0.02F, s));
    add("flow_lm.flow_net.final_layer.linear.bias", "F32", {static_cast<std::uint64_t>(Z)}, ones_vec(Z, 0.0F));

    // Mimi decoder
    const int MD = cfg.mimi_dec_d_model;
    const int MFFN = MD * 2;
    add("mimi.quantizer.output_proj.weight", "F32", {static_cast<std::uint64_t>(MD), static_cast<std::uint64_t>(Z), 1}, det_weights(MD * Z, 0.02F, s));
    add("mimi.upsample.convtr.convtr.weight", "F32", {static_cast<std::uint64_t>(MD), 1, 32}, det_weights(MD * 32, 0.02F, s));
    for (int l = 0; l < cfg.mimi_dec_layers; ++l) {
        const std::string p = "mimi.decoder_transformer.transformer.layers." + std::to_string(l) + ".";
        add(p + "norm1.weight", "F32", {static_cast<std::uint64_t>(MD)}, ones_vec(MD, 1.0F));
        add(p + "norm1.bias", "F32", {static_cast<std::uint64_t>(MD)}, ones_vec(MD, 0.0F));
        add(p + "self_attn.in_proj.weight", "F32", {static_cast<std::uint64_t>(3 * MD), static_cast<std::uint64_t>(MD)}, det_weights(3 * MD * MD, 0.02F, s));
        add(p + "self_attn.out_proj.weight", "F32", {static_cast<std::uint64_t>(MD), static_cast<std::uint64_t>(MD)}, det_weights(MD * MD, 0.02F, s));
        add(p + "layer_scale_1.scale", "F32", {static_cast<std::uint64_t>(MD)}, ones_vec(MD, 0.1F));
        add(p + "norm2.weight", "F32", {static_cast<std::uint64_t>(MD)}, ones_vec(MD, 1.0F));
        add(p + "norm2.bias", "F32", {static_cast<std::uint64_t>(MD)}, ones_vec(MD, 0.0F));
        add(p + "linear1.weight", "F32", {static_cast<std::uint64_t>(MFFN), static_cast<std::uint64_t>(MD)}, det_weights(MFFN * MD, 0.02F, s));
        add(p + "linear2.weight", "F32", {static_cast<std::uint64_t>(MD), static_cast<std::uint64_t>(MFFN)}, det_weights(MD * MFFN, 0.02F, s));
        add(p + "layer_scale_2.scale", "F32", {static_cast<std::uint64_t>(MD)}, ones_vec(MD, 0.1F));
    }

    // SEANet decoder convs (ratios 6, 5, 4 -> 16 * 6 * 5 * 4 = 1920 samples/frame!)
    const int c0 = 32;
    const int c1 = 16;
    const int c2 = 8;
    const int c3 = 4;
    add("mimi.decoder.model.0.conv.weight", "F32", {static_cast<std::uint64_t>(c0), static_cast<std::uint64_t>(MD), 7}, det_weights(c0 * MD * 7, 0.01F, s));
    add("mimi.decoder.model.0.conv.bias", "F32", {static_cast<std::uint64_t>(c0)}, ones_vec(c0, 0.0F));
    add("mimi.decoder.model.2.convtr.weight", "F32", {static_cast<std::uint64_t>(c0), static_cast<std::uint64_t>(c1), 12}, det_weights(c0 * c1 * 12, 0.01F, s));
    add("mimi.decoder.model.2.convtr.bias", "F32", {static_cast<std::uint64_t>(c1)}, ones_vec(c1, 0.0F));
    add("mimi.decoder.model.3.block.1.conv.weight", "F32", {static_cast<std::uint64_t>(c1 / 2), static_cast<std::uint64_t>(c1), 3}, det_weights((c1 / 2) * c1 * 3, 0.01F, s));
    add("mimi.decoder.model.3.block.1.conv.bias", "F32", {static_cast<std::uint64_t>(c1 / 2)}, ones_vec(c1 / 2, 0.0F));
    add("mimi.decoder.model.3.block.3.conv.weight", "F32", {static_cast<std::uint64_t>(c1), static_cast<std::uint64_t>(c1 / 2), 1}, det_weights(c1 * (c1 / 2), 0.01F, s));
    add("mimi.decoder.model.3.block.3.conv.bias", "F32", {static_cast<std::uint64_t>(c1)}, ones_vec(c1, 0.0F));
    add("mimi.decoder.model.5.convtr.weight", "F32", {static_cast<std::uint64_t>(c1), static_cast<std::uint64_t>(c2), 10}, det_weights(c1 * c2 * 10, 0.01F, s));
    add("mimi.decoder.model.5.convtr.bias", "F32", {static_cast<std::uint64_t>(c2)}, ones_vec(c2, 0.0F));
    add("mimi.decoder.model.6.block.1.conv.weight", "F32", {static_cast<std::uint64_t>(c2 / 2), static_cast<std::uint64_t>(c2), 3}, det_weights((c2 / 2) * c2 * 3, 0.01F, s));
    add("mimi.decoder.model.6.block.1.conv.bias", "F32", {static_cast<std::uint64_t>(c2 / 2)}, ones_vec(c2 / 2, 0.0F));
    add("mimi.decoder.model.6.block.3.conv.weight", "F32", {static_cast<std::uint64_t>(c2), static_cast<std::uint64_t>(c2 / 2), 1}, det_weights(c2 * (c2 / 2), 0.01F, s));
    add("mimi.decoder.model.6.block.3.conv.bias", "F32", {static_cast<std::uint64_t>(c2)}, ones_vec(c2, 0.0F));
    add("mimi.decoder.model.8.convtr.weight", "F32", {static_cast<std::uint64_t>(c2), static_cast<std::uint64_t>(c3), 8}, det_weights(c2 * c3 * 8, 0.01F, s));
    add("mimi.decoder.model.8.convtr.bias", "F32", {static_cast<std::uint64_t>(c3)}, ones_vec(c3, 0.0F));
    add("mimi.decoder.model.9.block.1.conv.weight", "F32", {static_cast<std::uint64_t>(c3 / 2), static_cast<std::uint64_t>(c3), 3}, det_weights((c3 / 2) * c3 * 3, 0.01F, s));
    add("mimi.decoder.model.9.block.1.conv.bias", "F32", {static_cast<std::uint64_t>(c3 / 2)}, ones_vec(c3 / 2, 0.0F));
    add("mimi.decoder.model.9.block.3.conv.weight", "F32", {static_cast<std::uint64_t>(c3), static_cast<std::uint64_t>(c3 / 2), 1}, det_weights(c3 * (c3 / 2), 0.01F, s));
    add("mimi.decoder.model.9.block.3.conv.bias", "F32", {static_cast<std::uint64_t>(c3)}, ones_vec(c3, 0.0F));
    add("mimi.decoder.model.11.conv.weight", "F32", {1, static_cast<std::uint64_t>(c3), 3}, det_weights(c3 * 3, 0.01F, s));
    add("mimi.decoder.model.11.conv.bias", "F32", {1}, {0.0F});

    // Mimi encoder & speaker_proj (if voice cloning enabled)
    if (cfg.has_voice_cloning) {
        const int ME = cfg.mimi_enc_d_model;
        const int MEFFN = ME * 2;
        const int ds_out = cfg.downsample_to_latent ? Z : ME;
        add("flow_lm.speaker_proj_weight", "BF16", {static_cast<std::uint64_t>(D), static_cast<std::uint64_t>(ds_out)}, det_weights(D * ds_out, 0.02F, s));

        add("mimi.encoder.model.0.conv.weight", "F32", {static_cast<std::uint64_t>(c3), 1, 7}, det_weights(c3 * 7, 0.01F, s));
        add("mimi.encoder.model.0.conv.bias", "F32", {static_cast<std::uint64_t>(c3)}, ones_vec(c3, 0.0F));
        add("mimi.encoder.model.1.block.1.conv.weight", "F32", {static_cast<std::uint64_t>(c3 / 2), static_cast<std::uint64_t>(c3), 3}, det_weights((c3 / 2) * c3 * 3, 0.01F, s));
        add("mimi.encoder.model.1.block.1.conv.bias", "F32", {static_cast<std::uint64_t>(c3 / 2)}, ones_vec(c3 / 2, 0.0F));
        add("mimi.encoder.model.1.block.3.conv.weight", "F32", {static_cast<std::uint64_t>(c3), static_cast<std::uint64_t>(c3 / 2), 1}, det_weights(c3 * (c3 / 2), 0.01F, s));
        add("mimi.encoder.model.1.block.3.conv.bias", "F32", {static_cast<std::uint64_t>(c3)}, ones_vec(c3, 0.0F));
        add("mimi.encoder.model.3.conv.weight", "F32", {static_cast<std::uint64_t>(c2), static_cast<std::uint64_t>(c3), 8}, det_weights(c2 * c3 * 8, 0.01F, s));
        add("mimi.encoder.model.3.conv.bias", "F32", {static_cast<std::uint64_t>(c2)}, ones_vec(c2, 0.0F));
        add("mimi.encoder.model.4.block.1.conv.weight", "F32", {static_cast<std::uint64_t>(c2 / 2), static_cast<std::uint64_t>(c2), 3}, det_weights((c2 / 2) * c2 * 3, 0.01F, s));
        add("mimi.encoder.model.4.block.1.conv.bias", "F32", {static_cast<std::uint64_t>(c2 / 2)}, ones_vec(c2 / 2, 0.0F));
        add("mimi.encoder.model.4.block.3.conv.weight", "F32", {static_cast<std::uint64_t>(c2), static_cast<std::uint64_t>(c2 / 2), 1}, det_weights(c2 * (c2 / 2), 0.01F, s));
        add("mimi.encoder.model.4.block.3.conv.bias", "F32", {static_cast<std::uint64_t>(c2)}, ones_vec(c2, 0.0F));
        add("mimi.encoder.model.6.conv.weight", "F32", {static_cast<std::uint64_t>(c1), static_cast<std::uint64_t>(c2), 10}, det_weights(c1 * c2 * 10, 0.01F, s));
        add("mimi.encoder.model.6.conv.bias", "F32", {static_cast<std::uint64_t>(c1)}, ones_vec(c1, 0.0F));
        add("mimi.encoder.model.7.block.1.conv.weight", "F32", {static_cast<std::uint64_t>(c1 / 2), static_cast<std::uint64_t>(c1), 3}, det_weights((c1 / 2) * c1 * 3, 0.01F, s));
        add("mimi.encoder.model.7.block.1.conv.bias", "F32", {static_cast<std::uint64_t>(c1 / 2)}, ones_vec(c1 / 2, 0.0F));
        add("mimi.encoder.model.7.block.3.conv.weight", "F32", {static_cast<std::uint64_t>(c1), static_cast<std::uint64_t>(c1 / 2), 1}, det_weights(c1 * (c1 / 2), 0.01F, s));
        add("mimi.encoder.model.7.block.3.conv.bias", "F32", {static_cast<std::uint64_t>(c1)}, ones_vec(c1, 0.0F));
        add("mimi.encoder.model.9.conv.weight", "F32", {static_cast<std::uint64_t>(c0), static_cast<std::uint64_t>(c1), 12}, det_weights(c0 * c1 * 12, 0.01F, s));
        add("mimi.encoder.model.9.conv.bias", "F32", {static_cast<std::uint64_t>(c0)}, ones_vec(c0, 0.0F));
        add("mimi.encoder.model.11.conv.weight", "F32", {static_cast<std::uint64_t>(ME), static_cast<std::uint64_t>(c0), 3}, det_weights(ME * c0 * 3, 0.01F, s));
        add("mimi.encoder.model.11.conv.bias", "F32", {static_cast<std::uint64_t>(ME)}, ones_vec(ME, 0.0F));

        for (int l = 0; l < cfg.mimi_enc_layers; ++l) {
            const std::string p = "mimi.encoder_transformer.transformer.layers." + std::to_string(l) + ".";
            add(p + "norm1.weight", "F32", {static_cast<std::uint64_t>(ME)}, ones_vec(ME, 1.0F));
            add(p + "norm1.bias", "F32", {static_cast<std::uint64_t>(ME)}, ones_vec(ME, 0.0F));
            add(p + "self_attn.in_proj.weight", "F32", {static_cast<std::uint64_t>(3 * ME), static_cast<std::uint64_t>(ME)}, det_weights(3 * ME * ME, 0.02F, s));
            add(p + "self_attn.out_proj.weight", "F32", {static_cast<std::uint64_t>(ME), static_cast<std::uint64_t>(ME)}, det_weights(ME * ME, 0.02F, s));
            add(p + "layer_scale_1.scale", "F32", {static_cast<std::uint64_t>(ME)}, ones_vec(ME, 0.1F));
            add(p + "norm2.weight", "F32", {static_cast<std::uint64_t>(ME)}, ones_vec(ME, 1.0F));
            add(p + "norm2.bias", "F32", {static_cast<std::uint64_t>(ME)}, ones_vec(ME, 0.0F));
            add(p + "linear1.weight", "F32", {static_cast<std::uint64_t>(MEFFN), static_cast<std::uint64_t>(ME)}, det_weights(MEFFN * ME, 0.02F, s));
            add(p + "linear2.weight", "F32", {static_cast<std::uint64_t>(ME), static_cast<std::uint64_t>(MEFFN)}, det_weights(ME * MEFFN, 0.02F, s));
            add(p + "layer_scale_2.scale", "F32", {static_cast<std::uint64_t>(ME)}, ones_vec(ME, 0.1F));
        }

        add("mimi.downsample.conv.conv.weight", "F32", {static_cast<std::uint64_t>(ds_out), static_cast<std::uint64_t>(ME), 32}, det_weights(ds_out * ME * 32, 0.01F, s));
    }

    // Serialize Safetensors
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

    std::ofstream out(path, std::ios::binary);
    require(static_cast<bool>(out), "Could not create synthetic checkpoint.");
    write_u64_le(out, header_str.size());
    out.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    out.close();
    require(!out.fail(), "Could not write synthetic checkpoint.");
}

void write_synthetic_voice_safetensors(
    const std::filesystem::path& path,
    int flow_layers,
    int offset,
    int heads,
    int head_dim) {
    const std::size_t per_side = static_cast<std::size_t>(offset) * heads * head_dim;
    const std::size_t cache_bytes = per_side * 2U * sizeof(float);
    std::vector<unsigned char> payload;
    std::ostringstream header;
    header << "{";
    for (int l = 0; l < flow_layers; ++l) {
        if (l > 0) header << ",";
        const std::size_t c_start = payload.size();
        payload.resize(c_start + cache_bytes, 0);
        const std::size_t c_end = payload.size();
        header << "\"transformer.layers." << l << ".self_attn.cache\":"
               << "{\"dtype\":\"F32\",\"shape\":[2,1," << offset << "," << heads << "," << head_dim
               << "],\"data_offsets\":[" << c_start << "," << c_end << "]},";
        const std::size_t o_start = payload.size();
        const std::int64_t off64 = offset;
        payload.resize(o_start + sizeof(off64));
        std::memcpy(payload.data() + o_start, &off64, sizeof(off64));
        const std::size_t o_end = payload.size();
        header << "\"transformer.layers." << l << ".self_attn.offset\":"
               << "{\"dtype\":\"I64\",\"shape\":[1],\"data_offsets\":[" << o_start << "," << o_end << "]}";
    }
    header << "}";
    const std::string header_str = header.str();
    std::ofstream out(path, std::ios::binary);
    write_u64_le(out, header_str.size());
    out.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    out.close();
}

void test_end_to_end_variants_quantization_and_streaming(const std::filesystem::path& dir) {
    const auto tok_path = write_unigram_tokenizer_json(dir / "e2e_tokenizer.json");

    // Reference PCM (0.4s sine wave at 24 kHz)
    std::vector<float> ref_pcm(9600);
    for (std::size_t i = 0; i < ref_pcm.size(); ++i) {
        ref_pcm[i] = 0.25F * std::sin(2.0F * 3.14159265F * 240.0F * static_cast<float>(i) / 24000.0F);
    }

    // -----------------------------------------------------------------------
    // Variant A: Classic b6369a24-style + streaming + voice cloning + save/reload
    // -----------------------------------------------------------------------
    {
        SyntheticModelConfig cfg;
        const auto st_path = dir / "classic.safetensors";
        const auto gguf_path = dir / "classic.gguf";
        write_synthetic_checkpoint(st_path, cfg);
        pocket_tts::convert_safetensors_to_gguf(st_path, gguf_path);

        pocket_tts::Engine engine;
        engine.load(gguf_path, tok_path, pocket_tts::ComputeBackend::CPU);
        const auto info = engine.model_info();
        require(info.flow_num_layers == 2 && info.flow_d_model == 256, "Classic ModelInfo mismatch.");
        require(info.has_voice_cloning && !info.insert_bos_before_voice, "Classic voice flags mismatch.");
        require(info.flow_type == "lsd", "Classic flow_type should be lsd.");

        const auto cloned = engine.clone_voice(ref_pcm, 24000);
        require(!cloned.fingerprint().empty(), "Cloned voice fingerprint is empty.");
        const auto saved_voice = dir / "classic_cloned.safetensors";
        engine.save_voice(cloned, saved_voice);
        engine.load_voice(cloned);

        pocket_tts::GenerationOptions opts;
        opts.temperature = 0.0F;
        opts.eos_threshold = 1.0e6F;
        opts.max_frames = 4;
        opts.threads = 1;
        const auto batch_res = engine.generate("Hello world.", opts);
        require(batch_res.frames_generated == 4, "Expected 4 generated frames.");
        require(batch_res.samples.size() == 4U * 1920U, "Expected 4 * 1920 PCM samples.");
        require(batch_res.first_audio_latency_seconds > 0.0, "Expected positive first_audio_latency_seconds.");
        for (float v : batch_res.samples) {
            require(std::isfinite(v), "Batch output contains non-finite sample.");
        }

        // Thread-count determinism (threads = 2, 4 match threads = 1 bit-for-bit)
        for (const std::size_t t : std::array<std::size_t, 2>{2, 4}) {
            opts.threads = t;
            const auto threaded = engine.generate("Hello world.", opts);
            require(threaded.samples == batch_res.samples, "Multi-thread output diverged.");
        }
        opts.threads = 1;

        // Reload saved voice in a fresh Engine -> bit-exact match
        {
            pocket_tts::Engine reloaded;
            reloaded.load(gguf_path, tok_path, pocket_tts::ComputeBackend::CPU);
            reloaded.load_voice(saved_voice);
            const auto reloaded_res = reloaded.generate("Hello world.", opts);
            require(reloaded_res.samples == batch_res.samples, "Reloaded cloned voice diverged.");
        }

        // Streaming session parity (flushed single sentence == batch bit-for-bit)
        {
            auto session = engine.create_session(opts);
            require(!session.is_flushed() && !session.is_cancelled() && !session.is_finished(),
                    "Initial session flags invalid.");
            session.append_text("Hello ");
            session.append_text("world.");
            session.flush();
            require(session.is_flushed(), "Session should report flushed.");

            std::vector<float> streamed;
            std::size_t final_count = 0;
            bool last_final = false;
            while (const auto chunk = session.next_chunk()) {
                streamed.insert(streamed.end(), chunk->samples.begin(), chunk->samples.end());
                if (chunk->final) ++final_count;
                last_final = chunk->final;
            }
            require(streamed == batch_res.samples, "Streamed PCM differs from batch PCM.");
            require(final_count == 1 && last_final, "Exact final chunk flag violated on max_frames stop.");
            require(session.is_finished(), "Session should report finished after drain.");
            require(session.first_audio_latency_seconds() > 0.0, "Session first_audio_latency_seconds not recorded.");
        }

        // Verify upstream 5 ms linear fade-in on non-warmed chunk 0 (sample 0 is 0.0F).
        require(!batch_res.samples.empty() && batch_res.samples[0] == 0.0F,
                "Expected 5 ms linear fade-in to zero sample 0 of non-warmed chunk.");

        // True incremental streaming: emit audio for sentence 1 BEFORE flush(),
        // then append sentence 2, flush(), and verify final == true only on last chunk!
        // Upstream _MIN_FRAMES_BEFORE_EOS = 6 + break-before-emit: with frames_after_eos = 1
        // and eos_threshold = -100, EOS triggers on step 6 and breaks before emitting step 7
        // -> exact 7 frames per sentence.
        {
            pocket_tts::GenerationOptions inc_opts = opts;
            inc_opts.eos_threshold = -100.0F;
            inc_opts.frames_after_eos = 1;
            inc_opts.max_frames = 32;

            auto session = engine.create_session(cloned, inc_opts);
            session.append_text("Hello world. ");
            std::size_t pre_flush_chunks = 0;
            while (const auto chunk = session.next_chunk()) {
                require(!chunk->final, "Pre-flush chunk must NEVER be marked final.");
                require(!chunk->samples.empty(), "Pre-flush chunk must contain PCM.");
                ++pre_flush_chunks;
            }
            require(pre_flush_chunks == 7, "Expected 7 frames (6 min + 1 after EOS) for sentence 1 before flush().");
            require(!session.is_finished(), "Session must not be finished before flush().");

            session.append_text("How are you?");
            session.flush();
            std::size_t post_flush_chunks = 0;
            std::size_t final_count = 0;
            bool last_final = false;
            while (const auto chunk = session.next_chunk()) {
                ++post_flush_chunks;
                if (chunk->final) ++final_count;
                last_final = chunk->final;
            }
            require(post_flush_chunks == 7, "Expected 7 frames (6 min + 1 after EOS) for sentence 2 after flush().");
            require(final_count == 1 && last_final, "Post-flush final chunk flag violated.");

            // Cancel + reset lifecycle
            session.cancel();
            require(session.is_cancelled(), "Cancelled flag not set.");
            require(!session.next_chunk().has_value(), "Cancelled session yielded a chunk.");
            session.reset();
            require(!session.is_cancelled() && !session.is_flushed(), "Reset did not clear flags.");
        }

        // Verify exact upstream EOS + frames_after_eos semantics (explicit 0, explicit 1,
        // auto <= 4 words = +5, auto > 4 words = +3) and bit-exact batch vs streaming parity.
        {
            const std::vector<std::tuple<std::string, std::optional<std::size_t>, std::size_t>> cases = {
                {"Hello world.", std::size_t{0}, 6U},
                {"Hello world.", std::size_t{1}, 7U},
                {"Hello world.", std::nullopt, 11U}, // <= 4 words: 6 + 5
                {"Hello world how are you today.", std::nullopt, 9U}, // > 4 words: 6 + 3
            };
            for (const auto& [prompt, fae, expected_frames] : cases) {
                pocket_tts::GenerationOptions eos_opts = opts;
                eos_opts.eos_threshold = -100.0F;
                eos_opts.frames_after_eos = fae;
                eos_opts.max_frames = 32;

                const auto bres = engine.generate(prompt, eos_opts);
                require(bres.frames_generated == expected_frames,
                        "Batch EOS frame count mismatch for prompt: " + prompt);
                require(bres.samples.size() == expected_frames * 1920U,
                        "Batch EOS sample count mismatch.");

                auto session = engine.create_session(cloned, eos_opts);
                session.append_text(prompt);
                session.flush();
                std::vector<float> streamed;
                std::size_t frames = 0;
                std::size_t final_count = 0;
                bool last_final = false;
                while (const auto chunk = session.next_chunk()) {
                    streamed.insert(streamed.end(), chunk->samples.begin(), chunk->samples.end());
                    frames += chunk->frames_generated;
                    if (chunk->final) ++final_count;
                    last_final = chunk->final;
                }
                require(frames == expected_frames,
                        "Streaming EOS frame count mismatch for prompt: " + prompt);
                require(streamed == bres.samples,
                        "Streaming vs batch EOS PCM mismatch for prompt: " + prompt);
                require(final_count == 1 && last_final,
                        "Exact final chunk flag violated on EOS stop.");
            }
        }

        // -------------------------------------------------------------------
        // Variant B: Selective quantization end-to-end (F16, Q8_0, Q6_K, Q4_K)
        // -------------------------------------------------------------------
        for (const auto qtype : {
                 pocket_tts::QuantizationType::F16,
                 pocket_tts::QuantizationType::Q8_0,
                 pocket_tts::QuantizationType::Q6_K,
                 pocket_tts::QuantizationType::Q4_K}) {
            const std::string qname(pocket_tts::to_string(qtype));
            const auto q_gguf = dir / ("classic_" + qname + ".gguf");
            pocket_tts::ConversionOptions copts;
            copts.quantization = qtype;
            pocket_tts::convert_safetensors_to_gguf(st_path, q_gguf, copts);

            pocket_tts::Engine qengine;
            qengine.load(q_gguf, tok_path, pocket_tts::ComputeBackend::CPU);
            require(qengine.model_info().quantization == qname, "Quantized ModelInfo mismatch.");
            const auto qvoice = qengine.clone_voice(ref_pcm, 24000);
            qengine.load_voice(qvoice);
            const auto qres = qengine.generate("Hello world.", opts);
            require(qres.frames_generated == 4, "Quantized model frame count mismatch.");
            require(qres.samples.size() == 4U * 1920U, "Quantized model sample count mismatch.");
            for (float v : qres.samples) {
                require(std::isfinite(v), "Quantized model emitted non-finite audio.");
            }
        }
    }

    // -----------------------------------------------------------------------
    // Variant C: v2 Multilingual-style (insert_bos_before_voice + downsample_out_dim=latent_dim)
    // -----------------------------------------------------------------------
    {
        SyntheticModelConfig cfg;
        cfg.insert_bos_before_voice = true;
        cfg.downsample_to_latent = true;
        const auto st_path = dir / "v2_german.safetensors";
        const auto gguf_path = dir / "v2_german.gguf";
        write_synthetic_checkpoint(st_path, cfg);

        pocket_tts::ConversionOptions copts;
        copts.language = "german";
        pocket_tts::convert_safetensors_to_gguf(st_path, gguf_path, copts);

        pocket_tts::Engine engine;
        engine.load(gguf_path, tok_path, pocket_tts::ComputeBackend::CPU);
        const auto info = engine.model_info();
        require(info.insert_bos_before_voice, "v2 insert_bos_before_voice not detected.");
        require(info.language == "german", "v2 language metadata not loaded.");
        require(info.default_remove_semicolons, "v2 German remove_semicolons default not loaded.");

        const auto cloned = engine.clone_voice(ref_pcm, 24000);
        engine.load_voice(cloned);
        pocket_tts::GenerationOptions opts;
        opts.temperature = 0.0F;
        opts.eos_threshold = 1.0e6F;
        opts.max_frames = 3;
        const auto res = engine.generate("„Hallo Welt“; über Größe — gut", opts);
        require(res.frames_generated == 3 && res.samples.size() == 3U * 1920U,
                "v2 German generation failed.");
        for (float v : res.samples) {
            require(std::isfinite(v), "v2 German audio contains non-finite sample.");
        }
    }

    // -----------------------------------------------------------------------
    // Variant D: 18M-style Drifting flow + z_proj + without voice cloning
    // -----------------------------------------------------------------------
    {
        SyntheticModelConfig cfg;
        cfg.drifting = true;
        cfg.flow_z_dim = 32;
        cfg.insert_bos_before_voice = true;
        cfg.has_voice_cloning = false;
        cfg.mimi_dec_d_model = 128; // matches 18m decoder dims
        const auto st_path = dir / "drifting_18m.safetensors";
        const auto gguf_path = dir / "drifting_18m.gguf";
        write_synthetic_checkpoint(st_path, cfg);

        pocket_tts::ConversionOptions copts;
        copts.language = "english_18m_2026-10";
        pocket_tts::convert_safetensors_to_gguf(st_path, gguf_path, copts);

        pocket_tts::Engine engine;
        engine.load(gguf_path, tok_path, pocket_tts::ComputeBackend::CPU);
        const auto info = engine.model_info();
        require(info.flow_type == "drifting", "18m flow_type should be drifting.");
        require(!info.has_voice_cloning, "18m without-voice-cloning flag mismatch.");
        require(std::abs(info.default_eos_threshold - (-1.0F)) < 1e-4F,
                "18m default_eos_threshold should be -1.0.");

        bool rejected_clone = false;
        try {
            (void)engine.clone_voice(ref_pcm, 24000);
        } catch (const std::runtime_error&) {
            rejected_clone = true;
        }
        require(rejected_clone, "Model without voice cloning must reject clone_voice().");

        const auto voice_path = dir / "drifting_voice.safetensors";
        write_synthetic_voice_safetensors(
            voice_path, cfg.flow_layers, 4, cfg.flow_heads, cfg.flow_d_model / cfg.flow_heads);
        engine.load_voice(voice_path);

        pocket_tts::GenerationOptions opts;
        opts.temperature = 0.0F;
        opts.eos_threshold = 1.0e6F;
        opts.max_frames = 3;
        const auto res = engine.generate("Hello world.", opts);
        require(res.frames_generated == 3 && res.samples.size() == 3U * 1920U,
                "Drifting 18m generation failed.");
        for (float v : res.samples) {
            require(std::isfinite(v), "Drifting 18m audio contains non-finite sample.");
        }
    }
    // -----------------------------------------------------------------------
    // Variant E: 2M-style GQA (d_model=112, attn_dim=192, 3q/1kv heads) + Low-Rank LUT (rank=64)
    // -----------------------------------------------------------------------
    {
        SyntheticModelConfig cfg;
        cfg.flow_d_model = 112;
        cfg.flow_attn_dim = 192;
        cfg.flow_heads = 3;
        cfg.flow_kv_heads = 1;
        cfg.flow_conditioner_rank = 64;
        cfg.flow_ffn = 192;
        cfg.flow_z_dim = 32;
        cfg.drifting = true;
        cfg.insert_bos_before_voice = true;
        cfg.downsample_to_latent = true;
        cfg.mimi_dec_d_model = 128; // context = 50 -> triggers KV rollover quickly!
        const auto st_path = dir / "gqa_2m.safetensors";
        const auto gguf_path = dir / "gqa_2m.gguf";
        write_synthetic_checkpoint(st_path, cfg);

        pocket_tts::ConversionOptions copts;
        copts.language = "english_2m_2026-10";
        pocket_tts::convert_safetensors_to_gguf(st_path, gguf_path, copts);

        pocket_tts::Engine engine;
        engine.load(gguf_path, tok_path, pocket_tts::ComputeBackend::CPU);
        const auto info = engine.model_info();
        require(info.flow_d_model == 112, "2M flow_d_model mismatch.");
        require(info.flow_attn_dim == 192, "2M GQA flow_attn_dim mismatch.");
        require(info.flow_num_heads == 3, "2M GQA flow_num_heads mismatch.");
        require(info.flow_num_kv_heads == 1, "2M GQA flow_num_kv_heads mismatch.");
        require(info.mimi_decoder_context == 50, "2M Mimi decoder context should be 50.");

        const auto cloned = engine.clone_voice(ref_pcm, 24000);
        const auto saved_voice = dir / "gqa_2m_voice.safetensors";
        engine.save_voice(cloned, saved_voice);
        engine.load_voice(saved_voice);

        // Run 22 latent frames (mimi_offset 0 -> 352) to exercise Mimi KV rollover
        // across BOTH context=50 AND context=250 boundaries!
        pocket_tts::GenerationOptions opts;
        opts.temperature = 0.0F;
        opts.eos_threshold = 1.0e6F;
        opts.max_frames = 22;
        const auto res = engine.generate("Hello world.", opts);
        require(res.frames_generated == 22 && res.samples.size() == 22U * 1920U,
                "2M GQA rollover generation frame/sample count mismatch.");
        for (float v : res.samples) {
            require(std::isfinite(v), "2M GQA rollover emitted non-finite audio.");
        }

        // Verify exact bit-for-bit parity between batch generate() and streaming session across rollover!
        auto session = engine.create_session(opts);
        session.append_text("Hello world.");
        session.flush();
        std::vector<float> streamed;
        while (const auto chunk = session.next_chunk()) {
            streamed.insert(streamed.end(), chunk->samples.begin(), chunk->samples.end());
        }
        require(streamed.size() == res.samples.size(), "2M rollover streaming length mismatch.");
        require(max_abs_diff(streamed, res.samples) < 1e-6F,
                "2M rollover streaming vs batch mismatch.");
    }

    // -----------------------------------------------------------------------
    // Variant F: Infinite unpunctuated text + teacher_force_previous_chunk
    // -----------------------------------------------------------------------
    {
        SyntheticModelConfig cfg;
        cfg.eos_bias = 5.0F; // trigger EOS quickly so multiple chunks synthesize fast
        const auto st_path = dir / "long_tf.safetensors";
        const auto gguf_path = dir / "long_tf.gguf";
        write_synthetic_checkpoint(st_path, cfg);

        pocket_tts::ConversionOptions copts;
        pocket_tts::convert_safetensors_to_gguf(st_path, gguf_path, copts);

        pocket_tts::Engine engine;
        engine.load(gguf_path, tok_path, pocket_tts::ComputeBackend::CPU);
        const auto voice_path = dir / "long_tf_voice.safetensors";
        write_synthetic_voice_safetensors(
            voice_path, cfg.flow_layers, 4, cfg.flow_heads, cfg.flow_d_model / cfg.flow_heads);
        engine.load_voice(voice_path);

        // Construct a 150-word sentence with ZERO punctuation (previously caused unbounded tokens!).
        std::string huge_unpunctuated;
        for (int i = 0; i < 150; ++i) {
            if (i > 0) huge_unpunctuated += ' ';
            huge_unpunctuated += (i % 2 == 0) ? "hello" : "world";
        }

        pocket_tts::GenerationOptions opts;
        opts.temperature = 0.0F;
        opts.eos_threshold = 0.0F;
        opts.frames_after_eos = 1;
        opts.max_tokens = 20;
        opts.max_frames = 60;
        opts.teacher_force_previous_chunk = true;

        const auto batch = engine.generate(huge_unpunctuated, opts);
        require(batch.text_chunks >= 2,
                "Huge unpunctuated text must be split into multiple chunks.");
        require(batch.frames_generated > 0 && batch.samples.size() == batch.frames_generated * 1920U,
                "Teacher-forced long generation failed.");
        for (float v : batch.samples) {
            require(std::isfinite(v), "Teacher-forced audio contains non-finite sample.");
        }

        // Verify GenerationSession also supports teacher_force_previous_chunk identically!
        auto session = engine.create_session(opts);
        session.append_text(huge_unpunctuated);
        session.flush();
        std::vector<float> streamed;
        while (const auto chunk = session.next_chunk()) {
            streamed.insert(streamed.end(), chunk->samples.begin(), chunk->samples.end());
        }
        require(streamed.size() == batch.samples.size(),
                "Teacher-forced streaming vs batch sample count mismatch.");
        require(max_abs_diff(streamed, batch.samples) < 1e-5F,
                "Teacher-forced streaming vs batch audio mismatch.");

        // Verify chunk 0 has 5 ms fade-in (sample 0 == 0.0F) while chunk 1 (warmed via
        // teacher_force_previous_chunk) skips the fresh-state fade-in.
        require(batch.samples[0] == 0.0F,
                "Chunk 0 must apply 5 ms linear fade-in.");
        // With eos_bias = 5.0 and frames_after_eos = 1, chunk 0 emits 7 frames (13,440 samples);
        // compare chunk 1's sample 0 with teacher_force=false (which applies fade-in -> 0.0F).
        pocket_tts::GenerationOptions no_tf_opts = opts;
        no_tf_opts.teacher_force_previous_chunk = false;
        const auto no_tf = engine.generate(huge_unpunctuated, no_tf_opts);
        require(no_tf.samples.size() > 7U * 1920U && no_tf.samples[7U * 1920U] == 0.0F,
                "Non-teacher-forced chunk 1 must apply 5 ms linear fade-in.");
    }
}

// ---------------------------------------------------------------------------
// 8. Exact F32 parity for the GGML graph primitives
//    (ggml_exact_gelu_tanh, ggml_streaming_conv1d, ggml_streaming_convtranspose1d)
// ---------------------------------------------------------------------------
void test_ggml_graph_primitives_exact_parity() {
    using namespace pocket_tts::detail;

    ggml_backend_t cpu = ggml_backend_cpu_init();
    require(cpu != nullptr, "Could not init GGML CPU backend for graph primitive test.");
    ggml_backend_cpu_set_n_threads(cpu, 2);

    GgmlGraphExecutor exec;
    exec.initialize(cpu, 2U * 1024U * 1024U);

    // 8a. ggml_exact_gelu_tanh vs scalar gelu_tanh across [-8, 8]
    {
        constexpr int N = 1024;
        std::vector<float> x(N);
        for (int i = 0; i < N; ++i) {
            x[static_cast<std::size_t>(i)] = -8.0F + 16.0F * static_cast<float>(i) / static_cast<float>(N - 1);
        }
        std::vector<float> ref = x;
        gelu_tanh(ref.data(), N);

        ggml_init_params p{exec.meta_size(), exec.meta_data(), true};
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(p), ggml_free);
        ggml_cgraph* graph = ggml_new_graph_custom(ctx.get(), 256, false);
        ggml_tensor* x_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, N);
        ggml_tensor* y_t = ggml_exact_gelu_tanh(ctx.get(), x_t);
        ggml_set_output(y_t);
        ggml_build_forward_expand(graph, y_t);
        require(ggml_gallocr_alloc_graph(exec.allocr(), graph), "alloc gelu graph failed");
        ggml_backend_tensor_set(x_t, x.data(), 0, ggml_nbytes(x_t));
        require(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS, "gelu compute failed");
        std::vector<float> got(N);
        ggml_backend_tensor_get(y_t, got.data(), 0, ggml_nbytes(y_t));
        const float err = max_abs_diff(got, ref);
        require(err < 1e-5F, "ggml_exact_gelu_tanh exceeded 1e-5 error: " + std::to_string(err));
    }

    // 8b. ggml_streaming_conv1d (K=7, S=1 and K=8, S=4) vs scalar conv1d_forward across 4 chunks
    for (const auto& [C_in, C_out, K, S, T] : std::vector<std::tuple<int, int, int, int, int>>{
             {16, 24, 7, 1, 16},
             {16, 24, 3, 1, 32},
             {16, 24, 1, 1, 16},
             {12, 20, 8, 4, 24}}) {
        std::vector<float> w(static_cast<std::size_t>(C_out) * K * C_in);
        std::vector<float> b(static_cast<std::size_t>(C_out));
        for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.07F * std::sin(static_cast<float>(i) * 0.13F);
        for (std::size_t i = 0; i < b.size(); ++i) b[i] = 0.05F * std::cos(static_cast<float>(i) * 0.29F);

        ggml_init_params wp{65536U, nullptr, true};
        std::unique_ptr<ggml_context, decltype(&ggml_free)> wctx(ggml_init(wp), ggml_free);
        ggml_tensor* w_t = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, K * C_in, C_out);
        ggml_tensor* b_t = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, C_out);
        ggml_tensor* prev_t = (K - S > 0)
            ? ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, C_in, K - S)
            : nullptr;
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx.get(), cpu);
        ggml_backend_buffer_clear(wbuf, 0);
        ggml_backend_tensor_set(w_t, w.data(), 0, ggml_nbytes(w_t));
        ggml_backend_tensor_set(b_t, b.data(), 0, ggml_nbytes(b_t));

        conv1d_state ref_state(C_in, C_out, K, S);
        std::vector<float> scratch;

        for (int chunk = 0; chunk < 4; ++chunk) {
            std::vector<float> x(static_cast<std::size_t>(T) * C_in);
            for (std::size_t i = 0; i < x.size(); ++i) {
                x[i] = std::sin(static_cast<float>(chunk * 97 + static_cast<int>(i)) * 0.17F);
            }
            std::vector<float> ref_out;
            conv1d_forward(ref_state, w.data(), b.data(), x.data(), T, ref_out, scratch);

            ggml_init_params gp{exec.meta_size(), exec.meta_data(), true};
            std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx(ggml_init(gp), ggml_free);
            ggml_cgraph* graph = ggml_new_graph_custom(gctx.get(), 256, false);
            ggml_tensor* x_t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, C_in, T);
            ggml_tensor* y_t = ggml_streaming_conv1d(gctx.get(), graph, x_t, w_t, b_t, prev_t, K, S);
            ggml_set_output(y_t);
            ggml_build_forward_expand(graph, y_t);
            require(ggml_gallocr_alloc_graph(exec.allocr(), graph), "alloc conv1d graph failed");
            ggml_backend_tensor_set(x_t, x.data(), 0, ggml_nbytes(x_t));
            require(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS, "conv1d compute failed");
            std::vector<float> got(ref_out.size());
            ggml_backend_tensor_get(y_t, got.data(), 0, ggml_nbytes(y_t));
            const float err = max_abs_diff(got, ref_out);
            require(err < 1e-5F, "ggml_streaming_conv1d mismatch: " + std::to_string(err));
        }
        ggml_backend_buffer_free(wbuf);
    }

    // 8c. ggml_streaming_convtranspose1d (K=12,S=6 and K=8,S=4) vs scalar convtranspose_forward across 4 chunks
    for (const auto& [C_in, C_out, K, S, T] : std::vector<std::tuple<int, int, int, int, int>>{
             {16, 12, 12, 6, 16},
             {12, 8, 8, 4, 24}}) {
        std::vector<float> scalar_w(static_cast<std::size_t>(K) * C_in * C_out);
        std::vector<float> ggml_w(static_cast<std::size_t>(K) * C_out * C_in);
        std::vector<float> b(static_cast<std::size_t>(C_out));
        for (int k = 0; k < K; ++k) {
            for (int ic = 0; ic < C_in; ++ic) {
                for (int oc = 0; oc < C_out; ++oc) {
                    const float val = 0.08F * std::sin(static_cast<float>((k * C_in + ic) * C_out + oc) * 0.19F);
                    scalar_w[(static_cast<std::size_t>(k) * C_in + ic) * C_out + oc] = val;
                    ggml_w[(static_cast<std::size_t>(k) * C_out + oc) * C_in + ic] = val;
                }
            }
        }
        for (int oc = 0; oc < C_out; ++oc) b[static_cast<std::size_t>(oc)] = 0.04F * std::cos(static_cast<float>(oc));

        ggml_init_params wp{65536U, nullptr, true};
        std::unique_ptr<ggml_context, decltype(&ggml_free)> wctx(ggml_init(wp), ggml_free);
        ggml_tensor* w_t = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, C_in, K * C_out);
        ggml_tensor* b_t = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, C_out);
        ggml_tensor* part_t = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, C_out, S);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx.get(), cpu);
        ggml_backend_buffer_clear(wbuf, 0);
        ggml_backend_tensor_set(w_t, ggml_w.data(), 0, ggml_nbytes(w_t));
        ggml_backend_tensor_set(b_t, b.data(), 0, ggml_nbytes(b_t));

        convtranspose_state ref_state(C_in, C_out, K, S);

        for (int chunk = 0; chunk < 4; ++chunk) {
            std::vector<float> x(static_cast<std::size_t>(T) * C_in);
            for (std::size_t i = 0; i < x.size(); ++i) {
                x[i] = std::cos(static_cast<float>(chunk * 53 + static_cast<int>(i)) * 0.11F);
            }
            std::vector<float> ref_out;
            convtranspose_forward(ref_state, scalar_w.data(), b.data(), x.data(), T, ref_out);

            ggml_init_params gp{exec.meta_size(), exec.meta_data(), true};
            std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx(ggml_init(gp), ggml_free);
            ggml_cgraph* graph = ggml_new_graph_custom(gctx.get(), 256, false);
            ggml_tensor* x_t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, C_in, T);
            ggml_tensor* y_t = ggml_streaming_convtranspose1d(gctx.get(), graph, x_t, w_t, b_t, part_t, K, S);
            ggml_set_output(y_t);
            ggml_build_forward_expand(graph, y_t);
            require(ggml_gallocr_alloc_graph(exec.allocr(), graph), "alloc convtr graph failed");
            ggml_backend_tensor_set(x_t, x.data(), 0, ggml_nbytes(x_t));
            require(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS, "convtr compute failed");
            std::vector<float> got(ref_out.size());
            ggml_backend_tensor_get(y_t, got.data(), 0, ggml_nbytes(y_t));
            const float err = max_abs_diff(got, ref_out);
            require(err < 1e-5F, "ggml_streaming_convtranspose1d mismatch: " + std::to_string(err));
        }
        ggml_backend_buffer_free(wbuf);
    }

    // 8d. Ping-pong sliding-window Mimi Transformer KV rollover vs full-sequence double-precision reference
    //     ctx = 20, 3 calls of frames = 16 (positions 0..15, 16..31, 32..47 -> crosses rollover twice!)
    {
        constexpr int D = 32;
        constexpr int H = 4;
        constexpr int HD = D / H;
        constexpr int CTX = 20;
        constexpr int FRAMES = 16;
        constexpr int CALLS = 3;
        constexpr int TOTAL_T = FRAMES * CALLS; // 48

        std::vector<float> in_proj(static_cast<std::size_t>(3 * D) * D);
        std::vector<float> out_proj(static_cast<std::size_t>(D) * D);
        for (std::size_t i = 0; i < in_proj.size(); ++i) {
            in_proj[i] = 0.09F * std::sin(static_cast<float>(i) * 0.13F);
        }
        for (std::size_t i = 0; i < out_proj.size(); ++i) {
            out_proj[i] = 0.08F * std::cos(static_cast<float>(i) * 0.17F);
        }

        std::vector<float> x_all(static_cast<std::size_t>(TOTAL_T) * D);
        for (std::size_t i = 0; i < x_all.size(); ++i) {
            x_all[i] = std::sin(static_cast<float>(i) * 0.11F);
        }

        // Ground-truth full-sequence double-precision PyTorch-exact sliding-window attention reference
        std::vector<double> q_ref(static_cast<std::size_t>(TOTAL_T) * D, 0.0);
        std::vector<double> k_ref(static_cast<std::size_t>(TOTAL_T) * D, 0.0);
        std::vector<double> v_ref(static_cast<std::size_t>(TOTAL_T) * D, 0.0);
        for (int t = 0; t < TOTAL_T; ++t) {
            const float* xt = x_all.data() + static_cast<std::size_t>(t) * D;
            for (int o = 0; o < 3 * D; ++o) {
                double sum = 0.0;
                for (int i = 0; i < D; ++i) {
                    sum += static_cast<double>(in_proj[static_cast<std::size_t>(o) * D + i]) *
                           static_cast<double>(xt[i]);
                }
                if (o < D) q_ref[static_cast<std::size_t>(t) * D + o] = sum;
                else if (o < 2 * D) k_ref[static_cast<std::size_t>(t) * D + (o - D)] = sum;
                else v_ref[static_cast<std::size_t>(t) * D + (o - 2 * D)] = sum;
            }
            // Apply GGML_ROPE_TYPE_NORMAL / PyTorch interleaved RoPE at absolute position t
            for (int h = 0; h < H; ++h) {
                for (int pair = 0; pair < HD / 2; ++pair) {
                    const double theta = static_cast<double>(t) *
                        std::pow(10000.0, -2.0 * static_cast<double>(pair) / static_cast<double>(HD));
                    const double c = std::cos(theta);
                    const double s = std::sin(theta);
                    const std::size_t i0 = static_cast<std::size_t>(t) * D + h * HD + 2 * pair;
                    const std::size_t i1 = i0 + 1;
                    const double q0 = q_ref[i0], q1 = q_ref[i1];
                    q_ref[i0] = q0 * c - q1 * s;
                    q_ref[i1] = q0 * s + q1 * c;
                    const double k0 = k_ref[i0], k1 = k_ref[i1];
                    k_ref[i0] = k0 * c - k1 * s;
                    k_ref[i1] = k0 * s + k1 * c;
                }
            }
        }
        std::vector<float> ref_out(static_cast<std::size_t>(TOTAL_T) * D, 0.0F);
        const double scale = 1.0 / std::sqrt(static_cast<double>(HD));
        for (int t = 0; t < TOTAL_T; ++t) {
            const int first_j = std::max(0, t - (CTX - 1));
            std::vector<double> att(D, 0.0);
            for (int h = 0; h < H; ++h) {
                double max_s = -1e30;
                std::vector<double> sc(static_cast<std::size_t>(t - first_j + 1));
                for (int j = first_j; j <= t; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d) {
                        dot += q_ref[static_cast<std::size_t>(t) * D + h * HD + d] *
                               k_ref[static_cast<std::size_t>(j) * D + h * HD + d];
                    }
                    sc[static_cast<std::size_t>(j - first_j)] = dot * scale;
                    max_s = std::max(max_s, sc[static_cast<std::size_t>(j - first_j)]);
                }
                double denom = 0.0;
                for (double& sv : sc) { sv = std::exp(sv - max_s); denom += sv; }
                for (int j = first_j; j <= t; ++j) {
                    const double w = sc[static_cast<std::size_t>(j - first_j)] / denom;
                    for (int d = 0; d < HD; ++d) {
                        att[static_cast<std::size_t>(h * HD + d)] +=
                            w * v_ref[static_cast<std::size_t>(j) * D + h * HD + d];
                    }
                }
            }
            for (int o = 0; o < D; ++o) {
                double sum = 0.0;
                for (int i = 0; i < D; ++i) {
                    sum += static_cast<double>(out_proj[static_cast<std::size_t>(o) * D + i]) *
                           att[static_cast<std::size_t>(i)];
                }
                ref_out[static_cast<std::size_t>(t) * D + o] = static_cast<float>(sum);
            }
        }

        // GGML ping-pong sliding-window KV cache (identical logic to engine.cpp mimi_decode)
        const int max_cached = CTX - 1;
        const int kv_cap = max_cached + FRAMES;
        ggml_init_params wp{131072U, nullptr, true};
        std::unique_ptr<ggml_context, decltype(&ggml_free)> wctx(ggml_init(wp), ggml_free);
        ggml_tensor* in_w = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, D, 3 * D);
        ggml_tensor* out_w = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, D, D);
        ggml_tensor* kv_k[2] = {
            ggml_new_tensor_3d(wctx.get(), GGML_TYPE_F32, HD, kv_cap, H),
            ggml_new_tensor_3d(wctx.get(), GGML_TYPE_F32, HD, kv_cap, H)
        };
        ggml_tensor* kv_v[2] = {
            ggml_new_tensor_3d(wctx.get(), GGML_TYPE_F32, kv_cap, HD, H),
            ggml_new_tensor_3d(wctx.get(), GGML_TYPE_F32, kv_cap, HD, H)
        };
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx.get(), cpu);
        ggml_backend_buffer_clear(wbuf, 0);
        ggml_backend_tensor_set(in_w, in_proj.data(), 0, ggml_nbytes(in_w));
        ggml_backend_tensor_set(out_w, out_proj.data(), 0, ggml_nbytes(out_w));

        int offset = 0;
        int slot = 0;
        std::vector<float> ggml_out;
        ggml_out.reserve(ref_out.size());
        for (int call = 0; call < CALLS; ++call) {
            const int cached_len = std::min(offset, max_cached);
            const int total_kv = cached_len + FRAMES;
            const int next_cached = std::min(max_cached, total_kv);
            const int keep_start = total_kv - next_cached;
            const int dst_slot = 1 - slot;

            ggml_init_params gp{exec.meta_size(), exec.meta_data(), true};
            std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx(ggml_init(gp), ggml_free);
            ggml_cgraph* graph = ggml_new_graph_custom(gctx.get(), 1024, false);
            ggml_tensor* x_t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, D, FRAMES);
            ggml_tensor* cos_t = ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, HD / 2, 1, FRAMES);
            ggml_tensor* sin_t = ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, HD / 2, 1, FRAMES);
            ggml_tensor* mask_t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, total_kv, FRAMES);

            ggml_tensor* qkv = ggml_mul_mat_f32(gctx.get(), in_w, x_t);
            ggml_tensor* q3 = ggml_cont_3d(gctx.get(), ggml_view_2d(gctx.get(), qkv, D, FRAMES, qkv->nb[1], 0), HD, H, FRAMES);
            ggml_tensor* k3 = ggml_cont_3d(gctx.get(), ggml_view_2d(gctx.get(), qkv, D, FRAMES, qkv->nb[1], static_cast<std::size_t>(D) * sizeof(float)), HD, H, FRAMES);
            ggml_tensor* v3 = ggml_cont_3d(gctx.get(), ggml_view_2d(gctx.get(), qkv, D, FRAMES, qkv->nb[1], static_cast<std::size_t>(2 * D) * sizeof(float)), HD, H, FRAMES);
            ggml_tensor* qr = ggml_exact_rope(gctx.get(), q3, cos_t, sin_t);
            ggml_tensor* kr = ggml_exact_rope(gctx.get(), k3, cos_t, sin_t);

            ggml_tensor* kw = ggml_view_3d(gctx.get(), kv_k[slot], HD, FRAMES, H, kv_k[slot]->nb[1], kv_k[slot]->nb[2], static_cast<std::size_t>(cached_len) * kv_k[slot]->nb[1]);
            ggml_tensor* vw = ggml_view_3d(gctx.get(), kv_v[slot], FRAMES, HD, H, kv_v[slot]->nb[1], kv_v[slot]->nb[2], static_cast<std::size_t>(cached_len) * kv_v[slot]->nb[0]);
            ggml_build_forward_expand(graph, ggml_cpy(gctx.get(), ggml_permute(gctx.get(), kr, 0, 2, 1, 3), kw));
            ggml_build_forward_expand(graph, ggml_cpy(gctx.get(), ggml_permute(gctx.get(), v3, 1, 2, 0, 3), vw));

            ggml_tensor* qp = ggml_cont(gctx.get(), ggml_permute(gctx.get(), qr, 0, 2, 1, 3));
            ggml_tensor* kv = ggml_view_3d(gctx.get(), kv_k[slot], HD, total_kv, H, kv_k[slot]->nb[1], kv_k[slot]->nb[2], 0);
            ggml_tensor* sc = ggml_mul_mat_f32(gctx.get(), kv, qp);
            ggml_tensor* pr = ggml_soft_max_ext(gctx.get(), sc, mask_t, static_cast<float>(scale), 0.0F);
            ggml_tensor* vv = ggml_view_3d(gctx.get(), kv_v[slot], total_kv, HD, H, kv_v[slot]->nb[1], kv_v[slot]->nb[2], 0);
            ggml_tensor* at = ggml_mul_mat_f32(gctx.get(), vv, pr);
            ggml_tensor* a2 = ggml_cont_2d(gctx.get(), ggml_permute(gctx.get(), at, 0, 2, 1, 3), D, FRAMES);
            ggml_tensor* y = ggml_mul_mat_f32(gctx.get(), out_w, a2);
            ggml_set_output(y);
            ggml_build_forward_expand(graph, y);

            ggml_tensor* kk = ggml_view_3d(gctx.get(), kv_k[slot], HD, next_cached, H, kv_k[slot]->nb[1], kv_k[slot]->nb[2], static_cast<std::size_t>(keep_start) * kv_k[slot]->nb[1]);
            ggml_tensor* kn = ggml_view_3d(gctx.get(), kv_k[dst_slot], HD, next_cached, H, kv_k[dst_slot]->nb[1], kv_k[dst_slot]->nb[2], 0);
            ggml_tensor* vk = ggml_view_3d(gctx.get(), kv_v[slot], next_cached, HD, H, kv_v[slot]->nb[1], kv_v[slot]->nb[2], static_cast<std::size_t>(keep_start) * kv_v[slot]->nb[0]);
            ggml_tensor* vn = ggml_view_3d(gctx.get(), kv_v[dst_slot], next_cached, HD, H, kv_v[dst_slot]->nb[1], kv_v[dst_slot]->nb[2], 0);
            ggml_build_forward_expand(graph, ggml_cpy(gctx.get(), kk, kn));
            ggml_build_forward_expand(graph, ggml_cpy(gctx.get(), vk, vn));

            require(ggml_gallocr_alloc_graph(exec.allocr(), graph), "alloc mimi rollover graph failed");
            ggml_backend_tensor_set(x_t, x_all.data() + static_cast<std::size_t>(offset) * D, 0, ggml_nbytes(x_t));
            std::vector<float> rope_cos;
            std::vector<float> rope_sin;
            fill_rope_cos_sin(HD, offset, FRAMES, 10000.0F, rope_cos, rope_sin);
            ggml_backend_tensor_set(cos_t, rope_cos.data(), 0, ggml_nbytes(cos_t));
            ggml_backend_tensor_set(sin_t, rope_sin.data(), 0, ggml_nbytes(sin_t));
            std::vector<float> mask_v(static_cast<std::size_t>(total_kv) * FRAMES, -std::numeric_limits<float>::infinity());
            for (int f = 0; f < FRAMES; ++f) {
                const int qp_idx = cached_len + f;
                const int fv = std::max(0, qp_idx - (CTX - 1));
                for (int j = fv; j <= qp_idx; ++j) mask_v[static_cast<std::size_t>(f) * total_kv + j] = 0.0F;
            }
            ggml_backend_tensor_set(mask_t, mask_v.data(), 0, ggml_nbytes(mask_t));
            require(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS, "mimi rollover compute failed");
            std::vector<float> chunk_y(static_cast<std::size_t>(FRAMES) * D);
            ggml_backend_tensor_get(y, chunk_y.data(), 0, ggml_nbytes(y));
            ggml_out.insert(ggml_out.end(), chunk_y.begin(), chunk_y.end());
            offset += FRAMES;
            slot = dst_slot;
        }
        ggml_backend_buffer_free(wbuf);
        const float err = max_abs_diff(ggml_out, ref_out);
        require(err < 1e-5F, "Mimi ping-pong sliding-window KV rollover mismatch: " + std::to_string(err));
    }

    // 8e. ggml_exact_rope high-position parity (offset = 240..255, head_dim = 64, heads = 8)
    // vs double-precision pocket_tts/modules/rope.py formula (eliminates ggml_rope_ext's 3e-5 drift).
    {
        constexpr int HD = 64;
        constexpr int H = 8;
        constexpr int F = 16;
        constexpr int OFFSET = 240;
        std::vector<float> x_in(static_cast<std::size_t>(F) * H * HD);
        for (std::size_t i = 0; i < x_in.size(); ++i) {
            x_in[i] = std::sin(static_cast<float>(i) * 0.17F + 0.3F);
        }
        std::vector<float> ref(x_in.size(), 0.0F);
        const float log_scale =
            static_cast<float>(-std::log(10000.0) * 2.0 / static_cast<double>(HD));
        for (int f = 0; f < F; ++f) {
            const float pos = static_cast<float>(OFFSET + f);
            for (int h = 0; h < H; ++h) {
                for (int d = 0; d < HD / 2; ++d) {
                    const float freq = std::exp(static_cast<float>(d) * log_scale);
                    const float angle = freq * pos;
                    const float c = std::cos(angle);
                    const float s = std::sin(angle);
                    const std::size_t base =
                        (static_cast<std::size_t>(f) * H + static_cast<std::size_t>(h)) * HD +
                        static_cast<std::size_t>(2 * d);
                    const float xr = x_in[base];
                    const float xi = x_in[base + 1];
                    ref[base] = xr * c - xi * s;
                    ref[base + 1] = xr * s + xi * c;
                }
            }
        }

        ggml_init_params gp{exec.meta_size(), exec.meta_data(), true};
        std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx(ggml_init(gp), ggml_free);
        ggml_cgraph* graph = ggml_new_graph_custom(gctx.get(), 256, false);
        ggml_tensor* x_t = ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, HD, H, F);
        ggml_tensor* cos_t = ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, HD / 2, 1, F);
        ggml_tensor* sin_t = ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, HD / 2, 1, F);
        ggml_tensor* y_t = ggml_exact_rope(gctx.get(), x_t, cos_t, sin_t);
        ggml_set_output(y_t);
        ggml_build_forward_expand(graph, y_t);
        require(ggml_gallocr_alloc_graph(exec.allocr(), graph), "alloc exact rope graph failed");
        std::vector<float> rope_cos;
        std::vector<float> rope_sin;
        fill_rope_cos_sin(HD, OFFSET, F, 10000.0F, rope_cos, rope_sin);
        ggml_backend_tensor_set(x_t, x_in.data(), 0, ggml_nbytes(x_t));
        ggml_backend_tensor_set(cos_t, rope_cos.data(), 0, ggml_nbytes(cos_t));
        ggml_backend_tensor_set(sin_t, rope_sin.data(), 0, ggml_nbytes(sin_t));
        require(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS, "exact rope compute failed");
        std::vector<float> got(x_in.size());
        ggml_backend_tensor_get(y_t, got.data(), 0, ggml_nbytes(y_t));
        const float err = max_abs_diff(got, ref);
        require(err < 1e-6F, "ggml_exact_rope exceeded 1e-6 high-pos error: " + std::to_string(err));
    }

    exec.reset();
    ggml_backend_free(cpu);
}

// ---------------------------------------------------------------------------
// 9. Fused CPU custom ops vs pure-GGML graph ops exact parity (<1e-6)
// ---------------------------------------------------------------------------
void test_fused_cpu_ops_parity() {
    using namespace pocket_tts::detail;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    require(cpu != nullptr, "Failed to init CPU backend for fused op parity.");
    ggml_backend_cpu_set_n_threads(cpu, 2);
    GgmlGraphExecutor exec;
    exec.initialize(cpu, 4U * 1024U * 1024U);

    // 9a. ggml_exact_gelu_tanh fused vs pure-GGML
    {
        constexpr int N = 256;
        constexpr int F = 17;
        std::vector<float> x_in(static_cast<std::size_t>(N) * F);
        for (std::size_t i = 0; i < x_in.size(); ++i) {
            x_in[i] = -3.0F + 6.0F * static_cast<float>(i) / static_cast<float>(x_in.size());
        }
        auto run = [&](bool fused) {
            ggml_init_params gp{exec.meta_size(), exec.meta_data(), true};
            std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(gp), ggml_free);
            ggml_cgraph* g = ggml_new_graph_custom(ctx.get(), 256, false);
            ggml_tensor* x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, N, F);
            ggml_tensor* y = ggml_exact_gelu_tanh(ctx.get(), x, fused);
            ggml_set_output(y);
            ggml_build_forward_expand(g, y);
            require(ggml_gallocr_alloc_graph(exec.allocr(), g), "alloc gelu graph failed");
            ggml_backend_tensor_set(x, x_in.data(), 0, ggml_nbytes(x));
            require(ggml_backend_graph_compute(cpu, g) == GGML_STATUS_SUCCESS, "gelu compute failed");
            std::vector<float> out(x_in.size());
            ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
            return out;
        };
        const auto ref = run(false);
        const auto got = run(true);
        const float err = max_abs_diff(got, ref);
        require(err < 1.0e-6F, "Fused GELU mismatch vs pure GGML: " + std::to_string(err));
    }

    // 9b. ggml_exact_rope fused vs pure-GGML
    {
        constexpr int HD = 64;
        constexpr int H = 8;
        constexpr int F = 11;
        std::vector<float> x_in(static_cast<std::size_t>(HD) * H * F);
        for (std::size_t i = 0; i < x_in.size(); ++i) {
            x_in[i] = std::sin(static_cast<float>(i) * 0.13F - 0.5F);
        }
        std::vector<float> cos_v, sin_v;
        fill_rope_cos_sin(HD, 137, F, 10000.0F, cos_v, sin_v);
        auto run = [&](bool fused) {
            ggml_init_params gp{exec.meta_size(), exec.meta_data(), true};
            std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(gp), ggml_free);
            ggml_cgraph* g = ggml_new_graph_custom(ctx.get(), 256, false);
            ggml_tensor* x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, HD, H, F);
            ggml_tensor* c = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, HD / 2, 1, F);
            ggml_tensor* s = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, HD / 2, 1, F);
            ggml_tensor* y = ggml_exact_rope(ctx.get(), x, c, s, fused);
            ggml_set_output(y);
            ggml_build_forward_expand(g, y);
            require(ggml_gallocr_alloc_graph(exec.allocr(), g), "alloc rope graph failed");
            ggml_backend_tensor_set(x, x_in.data(), 0, ggml_nbytes(x));
            ggml_backend_tensor_set(c, cos_v.data(), 0, ggml_nbytes(c));
            ggml_backend_tensor_set(s, sin_v.data(), 0, ggml_nbytes(s));
            require(ggml_backend_graph_compute(cpu, g) == GGML_STATUS_SUCCESS, "rope compute failed");
            std::vector<float> out(x_in.size());
            ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
            return out;
        };
        const auto ref = run(false);
        const auto got = run(true);
        const float err = max_abs_diff(got, ref);
        require(err < 1.0e-6F, "Fused RoPE mismatch vs pure GGML: " + std::to_string(err));
    }

    // 9c. ggml_streaming_conv1d fused vs pure-GGML (both t_in >= prev and t_in < prev)
    for (int t_in : {4, 16}) {
        constexpr int C_IN = 16;
        constexpr int C_OUT = 12;
        constexpr int K = 7;
        constexpr int S = 1;
        constexpr int PREV = K - S;
        constexpr int CALLS = 3;
        std::vector<float> w_data(static_cast<std::size_t>(K) * C_IN * C_OUT);
        std::vector<float> b_data(C_OUT);
        std::vector<float> x_all(static_cast<std::size_t>(CALLS) * t_in * C_IN);
        for (std::size_t i = 0; i < w_data.size(); ++i) w_data[i] = 0.07F * std::sin(static_cast<float>(i) * 0.19F);
        for (std::size_t i = 0; i < b_data.size(); ++i) b_data[i] = 0.03F * static_cast<float>(i);
        for (std::size_t i = 0; i < x_all.size(); ++i) x_all[i] = std::cos(static_cast<float>(i) * 0.11F);

        auto run = [&](bool fused) {
            ggml_init_params wp{131072U, nullptr, true};
            std::unique_ptr<ggml_context, decltype(&ggml_free)> wctx(ggml_init(wp), ggml_free);
            ggml_tensor* w = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, K * C_IN, C_OUT);
            ggml_tensor* b = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, C_OUT);
            ggml_tensor* prev = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, C_IN, PREV);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx.get(), cpu);
            ggml_backend_buffer_clear(wbuf, 0);
            ggml_backend_tensor_set(w, w_data.data(), 0, ggml_nbytes(w));
            ggml_backend_tensor_set(b, b_data.data(), 0, ggml_nbytes(b));

            std::vector<float> out_all;
            for (int c = 0; c < CALLS; ++c) {
                ggml_init_params gp{exec.meta_size(), exec.meta_data(), true};
                std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx(ggml_init(gp), ggml_free);
                ggml_cgraph* g = ggml_new_graph_custom(gctx.get(), 512, false);
                ggml_tensor* x = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, C_IN, t_in);
                ggml_tensor* y = ggml_streaming_conv1d(gctx.get(), g, x, w, b, prev, K, S, fused);
                ggml_set_output(y);
                require(ggml_gallocr_alloc_graph(exec.allocr(), g), "alloc conv1d graph failed");
                ggml_backend_tensor_set(
                    x,
                    x_all.data() + static_cast<std::size_t>(c) * t_in * C_IN,
                    0,
                    ggml_nbytes(x));
                require(ggml_backend_graph_compute(cpu, g) == GGML_STATUS_SUCCESS, "conv1d compute failed");
                std::vector<float> chunk(static_cast<std::size_t>(t_in) * C_OUT);
                ggml_backend_tensor_get(y, chunk.data(), 0, ggml_nbytes(y));
                out_all.insert(out_all.end(), chunk.begin(), chunk.end());
            }
            ggml_backend_buffer_free(wbuf);
            return out_all;
        };
        const auto ref = run(false);
        const auto got = run(true);
        const float err = max_abs_diff(got, ref);
        require(err < 1.0e-5F, "Fused streaming Conv1d mismatch vs pure GGML: " + std::to_string(err));
    }

    // 9d. ggml_streaming_convtranspose1d fused vs pure-GGML
    {
        constexpr int C_IN = 16;
        constexpr int C_OUT = 8;
        constexpr int S = 5;
        constexpr int K = 2 * S;
        constexpr int T_IN = 6;
        constexpr int CALLS = 3;
        std::vector<float> w_data(static_cast<std::size_t>(C_IN) * K * C_OUT);
        std::vector<float> b_data(C_OUT);
        std::vector<float> x_all(static_cast<std::size_t>(CALLS) * T_IN * C_IN);
        for (std::size_t i = 0; i < w_data.size(); ++i) w_data[i] = 0.06F * std::cos(static_cast<float>(i) * 0.21F);
        for (std::size_t i = 0; i < b_data.size(); ++i) b_data[i] = -0.04F * static_cast<float>(i);
        for (std::size_t i = 0; i < x_all.size(); ++i) x_all[i] = std::sin(static_cast<float>(i) * 0.17F);

        auto run = [&](bool fused) {
            ggml_init_params wp{131072U, nullptr, true};
            std::unique_ptr<ggml_context, decltype(&ggml_free)> wctx(ggml_init(wp), ggml_free);
            ggml_tensor* w = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, C_IN, K * C_OUT);
            ggml_tensor* b = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, C_OUT);
            ggml_tensor* partial = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, C_OUT, S);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx.get(), cpu);
            ggml_backend_buffer_clear(wbuf, 0);
            ggml_backend_tensor_set(w, w_data.data(), 0, ggml_nbytes(w));
            ggml_backend_tensor_set(b, b_data.data(), 0, ggml_nbytes(b));

            std::vector<float> out_all;
            for (int c = 0; c < CALLS; ++c) {
                ggml_init_params gp{exec.meta_size(), exec.meta_data(), true};
                std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx(ggml_init(gp), ggml_free);
                ggml_cgraph* g = ggml_new_graph_custom(gctx.get(), 512, false);
                ggml_tensor* x = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, C_IN, T_IN);
                ggml_tensor* y = ggml_streaming_convtranspose1d(gctx.get(), g, x, w, b, partial, K, S, fused);
                ggml_set_output(y);
                require(ggml_gallocr_alloc_graph(exec.allocr(), g), "alloc convtr graph failed");
                ggml_backend_tensor_set(
                    x,
                    x_all.data() + static_cast<std::size_t>(c) * T_IN * C_IN,
                    0,
                    ggml_nbytes(x));
                require(ggml_backend_graph_compute(cpu, g) == GGML_STATUS_SUCCESS, "convtr compute failed");
                std::vector<float> chunk(static_cast<std::size_t>(T_IN) * S * C_OUT);
                ggml_backend_tensor_get(y, chunk.data(), 0, ggml_nbytes(y));
                out_all.insert(out_all.end(), chunk.begin(), chunk.end());
            }
            ggml_backend_buffer_free(wbuf);
            return out_all;
        };
        const auto ref = run(false);
        const auto got = run(true);
        const float err = max_abs_diff(got, ref);
        require(err < 1.0e-5F, "Fused streaming ConvTranspose1d mismatch vs pure GGML: " + std::to_string(err));
    }

    exec.reset();
    ggml_backend_free(cpu);
}

// ---------------------------------------------------------------------------
// 10. Anti-aliased resampler, voice prompt diagnostics, and enhanced cloning
// ---------------------------------------------------------------------------
void test_voice_conditioning_and_resampling(const std::filesystem::path& dir) {
    // 10a. Resampler passband fidelity (1 kHz sine, 44.1 kHz -> 24 kHz)
    {
        constexpr std::uint32_t src_sr = 44100;
        constexpr std::uint32_t dst_sr = 24000;
        constexpr double freq = 1000.0;
        std::vector<float> in(src_sr / 2); // 0.5 s
        for (std::size_t i = 0; i < in.size(); ++i) {
            in[i] = 0.5F * static_cast<float>(std::sin(
                2.0 * 3.14159265358979323846 * freq *
                (static_cast<double>(i) + 0.5) / static_cast<double>(src_sr)));
        }
        const auto out = pocket_tts::detail::resample_mono_pcm(in, src_sr, dst_sr);
        require(out.size() == dst_sr / 2, "Resampled output length mismatch.");
        float max_err = 0.0F;
        for (std::size_t i = 200; i + 200 < out.size(); ++i) {
            const float expected = 0.5F * static_cast<float>(std::sin(
                2.0 * 3.14159265358979323846 * freq *
                (static_cast<double>(i) + 0.5) / static_cast<double>(dst_sr)));
            max_err = std::max(max_err, std::fabs(out[i] - expected));
        }
        require(max_err < 1.0e-3F, "Resampler 1 kHz sine error too large: " + std::to_string(max_err));
    }

    // 10b. Anti-aliasing rejection (18 kHz tone > 12 kHz Nyquist -> >60 dB attenuation)
    {
        constexpr std::uint32_t src_sr = 44100;
        constexpr std::uint32_t dst_sr = 24000;
        constexpr double alias_freq = 18000.0;
        std::vector<float> in(src_sr / 4); // 0.25 s
        for (std::size_t i = 0; i < in.size(); ++i) {
            in[i] = 0.8F * static_cast<float>(std::sin(
                2.0 * 3.14159265358979323846 * alias_freq *
                static_cast<double>(i) / static_cast<double>(src_sr)));
        }
        const auto out = pocket_tts::detail::resample_mono_pcm(in, src_sr, dst_sr);
        float max_alias = 0.0F;
        for (std::size_t i = 200; i + 200 < out.size(); ++i) {
            max_alias = std::max(max_alias, std::fabs(out[i]));
        }
        require(max_alias < 1.0e-3F, "Resampler anti-aliasing rejection too weak: " + std::to_string(max_alias));
    }

    // 10c. analyze_voice_prompt diagnostics
    {
        std::vector<float> noisy(44100 * 2, 0.0F);
        for (std::size_t i = 0; i < noisy.size(); ++i) {
            // DC offset + elevated stationary noise + speech burst + clipping
            const float n = 0.03F * std::sin(static_cast<float>(i) * 0.91F);
            const float s = (i >= 22050 && i < 66150)
                                ? 0.98F * std::sin(2.0F * 3.14159265F * 250.0F * static_cast<float>(i) / 44100.0F)
                                : 0.0F;
            noisy[i] = std::clamp(0.05F + n + s, -1.0F, 1.0F);
        }
        const auto analysis = pocket_tts::analyze_voice_prompt(noisy, 44100);
        require(analysis.sample_rate == 44100, "Analysis sample_rate mismatch.");
        require(std::fabs(analysis.duration_seconds - 2.0) < 0.01, "Analysis duration mismatch.");
        require(analysis.dc_offset > 0.02F, "Expected positive DC offset detection.");
        require(analysis.clipping_ratio > 0.001F, "Expected clipping detection.");
        require(analysis.noise_floor_dbfs > -45.0F, "Expected elevated noise floor detection.");
        require(analysis.warnings.size() >= 4, "Expected >= 4 actionable warnings.");
    }

    // 10d. End-to-end VoiceCloneOptions (exact_upstream rejects 44.1 kHz, enhanced succeeds)
    {
        const auto tok_path = write_unigram_tokenizer_json(dir / "vc_tok.json");
        const auto st_path = dir / "vc_model.safetensors";
        const auto gguf_path = dir / "vc_model.gguf";
        SyntheticModelConfig cfg;
        write_synthetic_checkpoint(st_path, cfg);
        pocket_tts::ConversionOptions copts;
        copts.overwrite = true;
        pocket_tts::convert_safetensors_to_gguf(st_path, gguf_path, copts);

        pocket_tts::Engine engine;
        engine.load(gguf_path, tok_path, pocket_tts::ComputeBackend::CPU);

        // Build a 16-second 44.1 kHz prompt with leading silence + speech + DC offset
        std::vector<float> prompt_44k(44100 * 16, 0.04F);
        for (std::size_t i = 44100 * 2; i < 44100 * 15; ++i) {
            const float t = static_cast<float>(i) / 44100.0F;
            const float env = 0.5F + 0.5F * std::sin(2.0F * 3.14159265F * 2.5F * t);
            prompt_44k[i] += 0.25F * env * std::sin(2.0F * 3.14159265F * 220.0F * t);
        }

        bool rejected = false;
        try {
            (void)engine.clone_voice(prompt_44k, 44100);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "Default 2-arg clone_voice must reject non-24kHz audio.");

        const auto conditioned = pocket_tts::detail::condition_voice_prompt(
            prompt_44k, 44100, 24000, pocket_tts::VoiceCloneOptions::enhanced());
        require(
            conditioned.size() <= static_cast<std::size_t>(24000 * 12.2),
            "Enhanced conditioning did not cap prompt duration to ~12 s.");
        const auto after = pocket_tts::analyze_voice_prompt(conditioned, 24000);
        require(std::fabs(after.dc_offset) < 0.01F, "Enhanced conditioning did not remove DC offset.");
        require(after.clipping_ratio == 0.0F, "Enhanced conditioning produced clipping.");

        // 10e. Pause-aligned window snapping must avoid mid-word cuts when capping long prompts.
        {
            std::vector<float> pulsed_24k(24000 * 18, 0.0F);
            // Speech bursts: [0..5s], [5.4..10.5s], [10.9..18s] with clean 400 ms pauses.
            const std::array<std::pair<std::size_t, std::size_t>, 3> bursts = {{
                {0, 24000 * 5},
                {static_cast<std::size_t>(24000 * 5.4), static_cast<std::size_t>(24000 * 10.5)},
                {static_cast<std::size_t>(24000 * 10.9), 24000 * 18},
            }};
            for (const auto& [b0, b1] : bursts) {
                for (std::size_t i = b0; i < b1; ++i) {
                    const float t = static_cast<float>(i) / 24000.0F;
                    pulsed_24k[i] = 0.25F * std::sin(2.0F * 3.14159265F * 220.0F * t);
                }
            }
            pocket_tts::VoiceCloneOptions cap_opts;
            cap_opts.max_duration_seconds = 12.0F;
            cap_opts.end_on_pause = false;
            const auto snapped = pocket_tts::detail::condition_voice_prompt(
                pulsed_24k, 24000, 24000, cap_opts);
            // Must snap back from 12.0 s (mid-burst) to the ~10.5..10.9 s pause!
            require(
                snapped.size() <= static_cast<std::size_t>(24000 * 11.2),
                "Pause-aligned windowing failed to snap end backward to pause boundary.");
            require(
                snapped.size() >= static_cast<std::size_t>(24000 * 6.0),
                "Pause-aligned windowing trimmed too aggressively.");
            // Verify final 40 ms before boundary is low-energy (not mid-burst).
            double tail_sq = 0.0;
            const std::size_t tail_n = 960;
            for (std::size_t i = snapped.size() - tail_n; i < snapped.size(); ++i) {
                tail_sq += static_cast<double>(snapped[i]) * static_cast<double>(snapped[i]);
            }
            const double tail_rms = std::sqrt(tail_sq / static_cast<double>(tail_n));
            require(tail_rms < 0.02, "Snapped window still ended mid-burst (RMS=" + std::to_string(tail_rms) + ").");
        }

        const auto cloned = engine.clone_voice(
            prompt_44k, 44100, pocket_tts::VoiceCloneOptions::enhanced());
        require(!cloned.fingerprint().empty(), "Enhanced clone_voice returned empty fingerprint.");
        engine.load_voice(cloned);

        // Verify decoder_batch_frames=4 vs 1 parity + multi-thread bit-exactness + runtime reuse
        pocket_tts::GenerationOptions opts;
        opts.temperature = 0.3F;
        opts.eos_threshold = 100.0F;
        opts.max_frames = 10;
        opts.seed = 7;
        opts.threads = 1;
        opts.decoder_batch_frames = 1;
        const auto r_b1_t1 = engine.generate("Hello world.", opts);
        const auto r_b1_t1_repeat = engine.generate("Hello world.", opts);
        require(r_b1_t1.samples == r_b1_t1_repeat.samples,
                "Reusable generate_runtime must produce bit-exact repeated output.");

        opts.threads = 2;
        const auto r_b1_t2 = engine.generate("Hello world.", opts);
        require(r_b1_t1.samples == r_b1_t2.samples,
                "Multi-thread generation (2T vs 1T) must remain bit-exact.");

        opts.decoder_batch_frames = 4;
        const auto r_b4_t2 = engine.generate("Hello world.", opts);
        require(r_b4_t2.samples.size() == r_b1_t1.samples.size(),
                "decoder_batch_frames=4 sample count mismatch.");
        const float batch_err = max_abs_diff(r_b4_t2.samples, r_b1_t1.samples);
        require(batch_err < 1.0e-5F,
                "decoder_batch_frames=4 diverged from batch=1: " + std::to_string(batch_err));
    }
}

} // namespace

int main() {
    try {
        TempDir dir;
        test_ggml_matmul_parity();
        std::cout << "[PASS] GGML MatMul parity (F32, F16, BF16, Q8_0, Q6_K, Q4_K)\n";
        test_ggml_graph_primitives_exact_parity();
        std::cout << "[PASS] GGML graph primitives & Mimi KV rollover exact F32 parity (<1e-5)\n";
        test_fused_cpu_ops_parity();
        std::cout << "[PASS] Fused CPU GGML custom ops vs pure-GGML parity (<1e-5)\n";
        test_rope_parity();
        std::cout << "[PASS] RoPE optimization parity\n";
        test_audio_conv_streaming_parity();
        std::cout << "[PASS] Conv1d / ConvTranspose1d / DepthwiseConvTranspose1d streaming parity\n";
        test_end_voice_prompt_on_pause();
        std::cout << "[PASS] end_voice_prompt_on_pause upstream edge cases\n";
        test_voice_io_safety(dir.path);
        std::cout << "[PASS] Voice I/O safety (unsupported dtype rejection & F16)\n";
        test_tokenizer_and_multilingual_text(dir.path);
        std::cout << "[PASS] Unified Tokenizer (tokenizer.json Unigram + BPE) & multilingual text\n";
        test_voice_conditioning_and_resampling(dir.path);
        std::cout << "[PASS] Anti-aliased resampler, voice diagnostics, enhanced cloning, decoder batching & threadpool determinism\n";
        test_end_to_end_variants_quantization_and_streaming(dir.path);
        std::cout << "[PASS] End-to-end synthetic models (classic, quantized, v2 German, 18m drifting, 2m GQA+rollover, infinite teacher-forced)\n";
    } catch (const std::exception& error) {
        std::cerr << "Core parity & streaming test failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
