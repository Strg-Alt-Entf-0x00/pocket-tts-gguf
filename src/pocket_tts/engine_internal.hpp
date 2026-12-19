#pragma once

#include "pocket_tts/engine.hpp"

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>


#ifdef _MSC_VER
#define POCKET_TTS_FORCEINLINE __forceinline
#else
#define POCKET_TTS_FORCEINLINE inline
#endif

namespace pocket_tts::detail {

struct safetensor_file {
    std::uint64_t data_start = 0;
    std::string header;
};

struct conv1d_state {
    int in_channels = 0;
    int out_channels = 0;
    int kernel = 0;
    int stride = 1;
    std::vector<float> previous;
    bool replicate_first = false;
    bool first = true;

    conv1d_state() = default;

    conv1d_state(int input_channels, int output_channels, int kernel_size,
                 int stride_size, bool replicate_initial = false)
        : in_channels(input_channels),
          out_channels(output_channels),
          kernel(kernel_size),
          stride(stride_size),
          replicate_first(replicate_initial) {
        const int effective_previous = std::max(0, kernel - stride);
        previous.assign(
            static_cast<std::size_t>(effective_previous) * in_channels,
            0.0F);
    }

    void reset() {
        std::fill(previous.begin(), previous.end(), 0.0F);
        first = true;
    }
};

struct convtranspose_state {
    int in_channels = 0;
    int out_channels = 0;
    int kernel = 0;
    int stride = 1;
    std::vector<float> partial;

    convtranspose_state() = default;

    convtranspose_state(int input_channels, int output_channels,
                        int kernel_size, int stride_size)
        : in_channels(input_channels),
          out_channels(output_channels),
          kernel(kernel_size),
          stride(stride_size) {
        const int effective_partial = std::max(0, kernel - stride);
        partial.assign(
            static_cast<std::size_t>(effective_partial) * out_channels,
            0.0F);
    }

    void reset() {
        std::fill(partial.begin(), partial.end(), 0.0F);
    }
};

POCKET_TTS_FORCEINLINE float bf16_to_float(std::uint16_t value) {
    const std::uint32_t expanded = static_cast<std::uint32_t>(value) << 16;
    float result = 0.0F;
    std::memcpy(&result, &expanded, sizeof(result));
    return result;
}

POCKET_TTS_FORCEINLINE float half_to_float(std::uint16_t value) {
    const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000U) << 16;
    std::uint32_t exponent = (value >> 10) & 0x1fU;
    std::uint32_t mantissa = value & 0x3ffU;
    std::uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int shift = 0;
            while ((mantissa & 0x400U) == 0) {
                mantissa <<= 1;
                ++shift;
            }
            mantissa &= 0x3ffU;
            exponent = static_cast<std::uint32_t>(127 - 15 - shift);
            bits = sign | (exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000U | (mantissa << 13);
    } else {
        const std::uint32_t expanded = exponent + (127 - 15);
        bits = sign | (expanded << 23) | (mantissa << 13);
    }
    float result = 0.0F;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

POCKET_TTS_FORCEINLINE float tensor_element(
    const ggml_tensor* tensor,
    std::size_t index) {
    if (tensor == nullptr) {
        throw std::runtime_error("Required tensor is missing.");
    }
    switch (tensor->type) {
    case GGML_TYPE_F32:
        return static_cast<const float*>(tensor->data)[index];
    case GGML_TYPE_F16:
        return half_to_float(
            static_cast<const std::uint16_t*>(tensor->data)[index]);
    case GGML_TYPE_BF16:
        return bf16_to_float(
            static_cast<const std::uint16_t*>(tensor->data)[index]);
    case GGML_TYPE_I32:
        return static_cast<float>(
            static_cast<const std::int32_t*>(tensor->data)[index]);
    default:
        throw std::runtime_error(
            "Unsupported tensor dtype: " +
            std::string(ggml_type_name(tensor->type)));
    }
}

POCKET_TTS_FORCEINLINE bool supports_tensor_element_type(
    const ggml_tensor* tensor) {
    if (tensor == nullptr) {
        return false;
    }
    return tensor->type == GGML_TYPE_F32 ||
           tensor->type == GGML_TYPE_F16 ||
           tensor->type == GGML_TYPE_BF16 ||
           tensor->type == GGML_TYPE_I32;
}

POCKET_TTS_FORCEINLINE bool supports_ggml_matmul_weight_type(ggml_type type) {
    switch (type) {
    case GGML_TYPE_F32:
    case GGML_TYPE_F16:
    case GGML_TYPE_BF16:
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q2_K:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
        return true;
    default:
        return false;
    }
}

// Unified tokenizer supporting both SentencePiece (.model) and HuggingFace
// tokenizers JSON (tokenizer.json with Unigram or BPE models).
class Tokenizer {
public:
    Tokenizer();
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;

    void load(const std::filesystem::path& path);
    void load_from_memory(std::span<const std::uint8_t> bytes);
    bool is_loaded() const noexcept;
    int vocab_size() const noexcept;
    std::vector<int> encode(const std::string& text) const;
    std::string decode(std::span<const int> ids) const;

private:
    struct impl;
    std::unique_ptr<impl> impl_;
};

// Reusable GGML matrix multiplication executor backed by a persistent
// ggml_gallocr_t graph allocator and pre-allocated metadata arena to avoid
// per-call context/buffer allocation churn across CPU and CUDA backends.
class GgmlMatMulRunner {
public:
    GgmlMatMulRunner();
    ~GgmlMatMulRunner();
    GgmlMatMulRunner(const GgmlMatMulRunner&) = delete;
    GgmlMatMulRunner& operator=(const GgmlMatMulRunner&) = delete;

    void initialize(ggml_backend_t backend);
    void reset() noexcept;

    void mul_mat(
        ggml_tensor* weight,
        const float* input,
        int input_size,
        int output_size,
        int columns,
        float* output,
        const float* bias = nullptr);

private:
    ggml_backend_t backend_ = nullptr;
    bool is_cuda_ = false;
    ggml_gallocr_t allocr_ = nullptr;
    std::vector<std::uint8_t> graph_meta_buffer_;
    std::vector<float> padded_input_;
    std::vector<float> padded_output_;
};

// Reusable GGML whole-stage graph allocator + metadata arena to run multi-layer
// transformer / flow / SEANet compute graphs with zero per-call heap churn.
class GgmlGraphExecutor {
public:
    GgmlGraphExecutor() = default;
    ~GgmlGraphExecutor();
    GgmlGraphExecutor(const GgmlGraphExecutor&) = delete;
    GgmlGraphExecutor& operator=(const GgmlGraphExecutor&) = delete;
    GgmlGraphExecutor(GgmlGraphExecutor&& other) noexcept;
    GgmlGraphExecutor& operator=(GgmlGraphExecutor&& other) noexcept;

    void initialize(
        ggml_backend_t backend,
        std::size_t meta_bytes = 4U * 1024U * 1024U);
    void reset() noexcept;

    ggml_backend_t backend() const noexcept { return backend_; }
    ggml_gallocr_t allocr() const noexcept { return allocr_; }
    std::uint8_t* meta_data() noexcept { return graph_meta_buffer_.data(); }
    std::size_t meta_size() const noexcept { return graph_meta_buffer_.size(); }

private:
    ggml_backend_t backend_ = nullptr;
    ggml_gallocr_t allocr_ = nullptr;
    std::vector<std::uint8_t> graph_meta_buffer_;
};

// Exact F32 GGML graph-building primitives.
// When avoid_cuda_mmf is true (CUDA backend), non-quantized 2..16-column GEMMs
// are padded to 17 columns so GGML v1.3.0 routes them to cuBLAS IEEE-754 F32
// instead of Ampere MMF Tensor Core TF32/FP16 kernels (which truncate inputs to
// 10-bit mantissas even when GGML_PREC_F32 is requested).
ggml_tensor* ggml_mul_mat_f32(
    ggml_context* ctx,
    ggml_tensor* weight,
    ggml_tensor* input,
    bool avoid_cuda_mmf = false);

ggml_tensor* ggml_linear_f32(
    ggml_context* ctx,
    ggml_tensor* weight,
    ggml_tensor* bias,
    ggml_tensor* input,
    bool avoid_cuda_mmf = false);

ggml_tensor* ggml_layer_norm_affine(
    ggml_context* ctx,
    ggml_tensor* x,
    ggml_tensor* weight,
    ggml_tensor* bias,
    float eps);

// Returns true when the current CPU supports hardware FP16->FP32 dot products
// (AVX-512, AVX+F16C, or ARM FP16 vector arithmetic) used by GGML F16xF32 kernels.
bool cpu_has_fast_f16_f32() noexcept;

// Exact F32 tanh-approximation GELU (avoids GGML's FP16 LUT ggml_gelu).
ggml_tensor* ggml_exact_gelu_tanh(
    ggml_context* ctx,
    ggml_tensor* x,
    bool use_cpu_fused = false);

// Precomputes PyTorch-exact RoPE cos/sin tables [head_dim / 2, frames] matching
// pocket_tts/modules/rope.py (exp(d * (-log(max_period) * 2 / head_dim)) * pos),
// avoiding GGML ggml_rope_ext's cumulative float32 theta *= theta_scale drift.
void fill_rope_cos_sin(
    int head_dim,
    int offset,
    int frames,
    float max_period,
    std::vector<float>& cos_out,
    std::vector<float>& sin_out);

// Exact F32 interleaved RoPE inside a GGML graph.
// x: [head_dim, heads, frames], cos_in/sin_in: [head_dim / 2, 1, frames].
ggml_tensor* ggml_exact_rope(
    ggml_context* ctx,
    ggml_tensor* x,
    ggml_tensor* cos_in,
    ggml_tensor* sin_in,
    bool use_cpu_fused = false);

// Streaming causal Conv1d inside a GGML graph.
// x: [C_in, T_in], weight: [kernel * C_in, C_out], bias: [C_out] (optional),
// prev_state: [C_in, kernel - stride] (required when kernel > stride).
// Expands output into `graph` BEFORE expanding the prev_state update copy.
ggml_tensor* ggml_streaming_conv1d(
    ggml_context* ctx,
    ggml_cgraph* graph,
    ggml_tensor* x,
    ggml_tensor* weight,
    ggml_tensor* bias,
    ggml_tensor* prev_state,
    int kernel,
    int stride,
    bool use_cpu_fused = false,
    bool avoid_cuda_mmf = false);

// Streaming causal ConvTranspose1d (kernel == 2 * stride) inside a GGML graph.
// x: [C_in, T_in], weight: [C_in, kernel * C_out] (row k*C_out + oc),
// bias: [C_out] (optional), partial_state: [C_out, stride].
// Expands output into `graph` BEFORE expanding the unbiased partial_state copy.
ggml_tensor* ggml_streaming_convtranspose1d(
    ggml_context* ctx,
    ggml_cgraph* graph,
    ggml_tensor* x,
    ggml_tensor* weight,
    ggml_tensor* bias,
    ggml_tensor* partial_state,
    int kernel,
    int stride,
    bool use_cpu_fused = false,
    bool avoid_cuda_mmf = false);

int checked_frame_count(std::size_t elements, int channels);

std::vector<std::pair<std::string, std::string>> default_replace_characters_for_language(
    std::string_view language);

bool default_remove_semicolons_for_language(std::string_view language);

std::string normalize_text(
    std::string text,
    bool remove_semicolons,
    bool append_terminal_punctuation,
    bool capitalize_first_letter,
    bool pad_with_spaces_for_short_inputs,
    const std::vector<std::pair<std::string, std::string>>& replace_characters = {});

std::vector<std::string> split_text(
    const Tokenizer& tokenizer,
    const std::string& text,
    std::size_t max_tokens);

// Extracts ready-to-synthesize complete sentence/clause segments from an
// incremental streaming text buffer. When flushed == false, trailing
// incomplete text remains in pending_text for future append_text() calls.
std::vector<std::string> extract_streaming_segments(
    std::string& pending_text,
    const Tokenizer& tokenizer,
    std::size_t max_tokens,
    bool flushed);

std::vector<float> end_voice_prompt_on_pause(
    std::span<const float> samples,
    int sample_rate = 24000);

// Anti-aliased Blackman-Harris windowed-sinc resampler for mono float32 PCM.
std::vector<float> resample_mono_pcm(
    std::span<const float> samples,
    std::uint32_t src_rate,
    std::uint32_t dst_rate);

// Applies VoiceCloneOptions preprocessing pipeline (exact_upstream by default).
std::vector<float> condition_voice_prompt(
    std::span<const float> mono_pcm,
    std::uint32_t sample_rate,
    std::uint32_t target_sample_rate,
    const VoiceCloneOptions& options);

safetensor_file read_safetensor_header(
    const std::filesystem::path& path,
    std::ifstream& input);

safetensor_file read_safetensor_header_from_memory(
    std::span<const std::uint8_t> bytes);

std::vector<float> read_safetensor_tensor(
    const std::filesystem::path& path,
    const safetensor_file& file,
    const std::string& tensor_name,
    std::vector<std::uint64_t>& shape,
    std::string& dtype);

std::vector<float> read_safetensor_tensor_from_memory(
    std::span<const std::uint8_t> bytes,
    const safetensor_file& file,
    const std::string& tensor_name,
    std::vector<std::uint64_t>& shape,
    std::string& dtype);

// Unpacks a 1D or 2D tensor into contiguous F32 values.
std::vector<float> unpack_tensor_f32(const ggml_tensor* tensor);

// Unpacks raw serialized tensor bytes (F32, BF16, F16, or I32) into contiguous F32.
std::vector<float> unpack_raw_f32(
    const void* raw_data,
    ggml_type type,
    std::size_t count);

// Fast F32 matrix-vector product (row-major [output_size, input_size]).
POCKET_TTS_FORCEINLINE void mat_vec_f32(
    const float* weight,
    const float* input,
    int input_size,
    float* output,
    int output_size,
    const float* bias = nullptr) {
    for (int output_index = 0; output_index < output_size; ++output_index) {
        const float* row =
            weight + static_cast<std::size_t>(output_index) * input_size;
        float sum = bias != nullptr ? bias[output_index] : 0.0F;
        for (int input_index = 0; input_index < input_size; ++input_index) {
            sum += row[input_index] * input[input_index];
        }
        output[output_index] = sum;
    }
}

template <typename ReadWeight>
void mat_vec_accumulate(
    const float* input,
    int input_size,
    float* output,
    int output_size,
    const ggml_tensor* bias,
    ReadWeight read_weight) {
    for (int output_index = 0; output_index < output_size; ++output_index) {
        double sum = 0.0;
        for (int input_index = 0; input_index < input_size; ++input_index) {
            sum += static_cast<double>(read_weight(
                       static_cast<std::size_t>(output_index) * input_size +
                       input_index)) *
                   input[input_index];
        }
        if (bias != nullptr) {
            sum += tensor_element(bias, output_index);
        }
        output[output_index] = static_cast<float>(sum);
    }
}

POCKET_TTS_FORCEINLINE void mat_vec(
    const ggml_tensor* weight,
    const float* input,
    int input_size,
    float* output,
    int output_size,
    const ggml_tensor* bias = nullptr) {
    if (weight == nullptr ||
        (weight->ne[0] != input_size &&
         !(weight->ne[0] == 1 && weight->ne[1] == input_size &&
           weight->ne[2] == output_size))) {
        throw std::runtime_error(
            "Matrix dimensions do not match operation dimensions.");
    }
    if (!supports_tensor_element_type(weight) ||
        (bias != nullptr && !supports_tensor_element_type(bias))) {
        throw std::runtime_error(
            "Matrix operation uses an unsupported tensor dtype.");
    }

    switch (weight->type) {
    case GGML_TYPE_F32: {
        const auto* values = static_cast<const float*>(weight->data);
        mat_vec_accumulate(
            input, input_size, output, output_size, bias,
            [values](std::size_t index) { return values[index]; });
        break;
    }
    case GGML_TYPE_F16: {
        const auto* values =
            static_cast<const std::uint16_t*>(weight->data);
        mat_vec_accumulate(
            input, input_size, output, output_size, bias,
            [values](std::size_t index) {
                return half_to_float(values[index]);
            });
        break;
    }
    case GGML_TYPE_BF16: {
        const auto* values =
            static_cast<const std::uint16_t*>(weight->data);
        mat_vec_accumulate(
            input, input_size, output, output_size, bias,
            [values](std::size_t index) {
                return bf16_to_float(values[index]);
            });
        break;
    }
    case GGML_TYPE_I32: {
        const auto* values =
            static_cast<const std::int32_t*>(weight->data);
        mat_vec_accumulate(
            input, input_size, output, output_size, bias,
            [values](std::size_t index) {
                return static_cast<float>(values[index]);
            });
        break;
    }
    default:
        throw std::runtime_error(
            "Matrix operation uses an unsupported tensor dtype.");
    }
}

void conv1d_forward(
    conv1d_state& state,
    const float* packed_weight,
    const float* bias,
    const float* input,
    int input_frames,
    std::vector<float>& output,
    std::vector<float>& padded_scratch);

void convtranspose_forward(
    convtranspose_state& state,
    const float* packed_weight,
    const float* bias,
    const float* input,
    int input_frames,
    std::vector<float>& output);

// Depthwise ConvTranspose1d (groups == channels, weight shape [channels, kernel]).
void depthwise_convtranspose_forward(
    convtranspose_state& state,
    const float* packed_weight,
    const float* input,
    int input_frames,
    std::vector<float>& output);

POCKET_TTS_FORCEINLINE void add(
    float* values,
    const float* other,
    int size) {
    for (int i = 0; i < size; ++i) {
        values[i] += other[i];
    }
}

POCKET_TTS_FORCEINLINE void layer_norm_f32(
    const float* input,
    float* output,
    int size,
    const float* weight,
    const float* bias,
    float epsilon) {
    double sum = 0.0;
    for (int i = 0; i < size; ++i) {
        sum += input[i];
    }
    const double mean = sum / size;
    double squared_deviation_sum = 0.0;
    for (int i = 0; i < size; ++i) {
        const double difference = static_cast<double>(input[i]) - mean;
        squared_deviation_sum += difference * difference;
    }
    const float mean_value = static_cast<float>(mean);
    const float variance =
        static_cast<float>(squared_deviation_sum / size);
    const float inverse =
        1.0F / std::sqrt(std::max(variance, 0.0F) + epsilon);
    for (int i = 0; i < size; ++i) {
        float normalized = (input[i] - mean_value) * inverse;
        if (weight != nullptr) {
            normalized *= weight[i];
        }
        if (bias != nullptr) {
            normalized += bias[i];
        }
        output[i] = normalized;
    }
}

POCKET_TTS_FORCEINLINE void gelu_tanh(float* values, int size) {
    constexpr float coefficient = 0.044715F;
    constexpr float scale = 0.7978845608028654F;
    for (int i = 0; i < size; ++i) {
        const float x = values[i];
        const float cubic = x * x * x;
        values[i] = 0.5F * x *
                    (1.0F + std::tanh(scale * (x + coefficient * cubic)));
    }
}

POCKET_TTS_FORCEINLINE void silu(float* values, int size) {
    for (int i = 0; i < size; ++i) {
        const float input = values[i];
        const float sigmoid = 1.0F / (1.0F + std::exp(-input));
        values[i] = input * sigmoid;
    }
}

POCKET_TTS_FORCEINLINE void elu(float* values, std::size_t size) {
    for (std::size_t i = 0; i < size; ++i) {
        const float value = values[i];
        values[i] = value >= 0.0F ? value : std::exp(value) - 1.0F;
    }
}

void apply_rope(
    float* q,
    float* k,
    int token_count,
    int heads,
    int kv_heads,
    int head_dim,
    int offset,
    float max_period);

} // namespace pocket_tts::detail
