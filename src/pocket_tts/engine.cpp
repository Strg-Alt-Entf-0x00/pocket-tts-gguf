#include "pocket_tts/engine.hpp"

#include "engine_internal.hpp"

#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#ifdef POCKET_TTS_GGML_CUDA
#include <ggml-cuda.h>
#endif
#ifdef POCKET_TTS_GGML_METAL
#include <ggml-metal.h>
#endif
#ifdef POCKET_TTS_GGML_VULKAN
#include <ggml-vulkan.h>
#endif
#include <gguf.h>
#include <yyjson.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <shared_mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pocket_tts {
namespace {

using namespace pocket_tts::detail;

constexpr int kInitialFlowCacheSize = 1000;
constexpr int kMaxFlowCacheSize = 4096;
constexpr std::size_t kMinFramesBeforeEos = 6U;
constexpr std::size_t kDecoderWarmupFrames = 12U;
constexpr std::size_t kFlowLmGraphNodes = 4096U;
constexpr std::size_t kFlowNetGraphNodes = 4096U;
constexpr std::size_t kMimiGraphNodes = 4096U;

enum class FlowType {
    Lsd,
    FlowMatching,
    Drifting,
    Pointwise,
};

struct StagedConv1d {
    int in_channels = 0;
    int out_channels = 0;
    int kernel = 0;
    int stride = 1;
    bool replicate_first = false;
    ggml_tensor* weight = nullptr; // [kernel * in_channels, out_channels]
    ggml_tensor* bias = nullptr;   // [out_channels] or nullptr
};

struct StagedConvTranspose {
    int in_channels = 0;
    int out_channels = 0;
    int kernel = 0;
    int stride = 1;
    ggml_tensor* weight = nullptr; // [in_channels, kernel * out_channels]
    ggml_tensor* bias = nullptr;   // [out_channels] or nullptr
};

struct FlowLayerWeights {
    ggml_tensor* norm1_w = nullptr;
    ggml_tensor* norm1_b = nullptr;
    ggml_tensor* norm2_w = nullptr;
    ggml_tensor* norm2_b = nullptr;
    ggml_tensor* in_proj = nullptr;
    ggml_tensor* out_proj = nullptr;
    ggml_tensor* linear1 = nullptr;
    ggml_tensor* linear2 = nullptr;
};

struct FlowTimeEmbedWeights {
    std::vector<float> freqs;
    std::vector<float> mlp0_w;
    std::vector<float> mlp0_b;
    std::vector<float> mlp2_w;
    std::vector<float> mlp2_b;
    std::vector<float> norm_alpha;
    int freq_dim = 256;
};

struct FlowResBlockWeights {
    ggml_tensor* ada_w = nullptr;
    ggml_tensor* ada_b = nullptr;
    ggml_tensor* in_ln_w = nullptr;
    ggml_tensor* in_ln_b = nullptr;
    ggml_tensor* mlp0_w = nullptr;
    ggml_tensor* mlp0_b = nullptr;
    ggml_tensor* mlp2_w = nullptr;
    ggml_tensor* mlp2_b = nullptr;
};

struct FlowNetWeights {
    ggml_tensor* cond_embed_w = nullptr;
    ggml_tensor* cond_embed_b = nullptr;
    ggml_tensor* input_proj_w = nullptr;
    ggml_tensor* input_proj_b = nullptr;
    std::vector<FlowTimeEmbedWeights> time_embeds;
    std::vector<FlowResBlockWeights> res_blocks;
    ggml_tensor* final_ada_w = nullptr;
    ggml_tensor* final_ada_b = nullptr;
    ggml_tensor* final_linear_w = nullptr;
    ggml_tensor* final_linear_b = nullptr;
};

struct MimiTransformerLayerWeights {
    ggml_tensor* norm1_w = nullptr;
    ggml_tensor* norm1_b = nullptr;
    ggml_tensor* norm2_w = nullptr;
    ggml_tensor* norm2_b = nullptr;
    ggml_tensor* layer_scale_1 = nullptr;
    ggml_tensor* layer_scale_2 = nullptr;
    ggml_tensor* in_proj = nullptr;
    ggml_tensor* out_proj = nullptr;
    ggml_tensor* linear1 = nullptr;
    ggml_tensor* linear2 = nullptr;
};

struct ModelConfig {
    std::string architecture = "pocket_tts";
    std::string name = "Pocket TTS";
    std::string quantization = "none";
    std::string language;
    std::uint32_t sample_rate = 24000;
    float frame_rate = 12.5F;
    int samples_per_frame = 1920;

    int latent_dim = 32;
    int flow_num_layers = 6;
    int flow_d_model = 1024;
    int flow_attn_dim = 1024;
    int flow_num_heads = 16;
    int flow_kv_heads = 16;
    int flow_head_dim = 64;
    int flow_ffn_dim = 4096;
    int flow_vocab_size = 4000;
    int flow_conditioner_rank = 1024;
    bool flow_conditioner_has_proj = false;
    int flow_z_dim = 0; // 0 means no z_proj
    int flow_cond_dim = 1024;
    int flow_depth = 6;
    int flow_dim = 512;
    FlowType flow_type = FlowType::Lsd;
    bool insert_bos_before_voice = false;
    bool has_voice_cloning = false;

    int mimi_decoder_num_layers = 2;
    int mimi_decoder_d_model = 512;
    int mimi_decoder_num_heads = 8;
    int mimi_decoder_head_dim = 64;
    int mimi_decoder_ffn_dim = 2048;
    int mimi_decoder_context = 250;
    int mimi_upsample_stride = 16;
    int mimi_upsample_kernel = 32;

    int mimi_encoder_num_layers = 2;
    int mimi_encoder_d_model = 512;
    int mimi_encoder_num_heads = 8;
    int mimi_encoder_head_dim = 64;
    int mimi_encoder_ffn_dim = 2048;
    int mimi_encoder_context = 250;
    int mimi_downsample_out_dim = 512;
    int mimi_downsample_stride = 16;
    int mimi_downsample_kernel = 32;

    float default_temperature = 0.3F;
    float default_eos_threshold = -4.0F;
    bool default_remove_semicolons = false;
};

struct TelemetryCounters {
    double prompt_seconds = 0.0;
    double flow_seconds = 0.0;
    double mimi_seconds = 0.0;
    double mimi_embedding_seconds = 0.0;
    double mimi_transformer_seconds = 0.0;
    std::array<double, 2> mimi_transformer_layer_seconds{};
    std::array<double, 2> mimi_transformer_ggml_projection_seconds{};
    std::array<double, 2> mimi_transformer_ggml_out_proj_seconds{};
    std::array<double, 2> mimi_transformer_ggml_linear1_seconds{};
    std::array<double, 2> mimi_transformer_ggml_linear2_seconds{};
    double mimi_decoder_seconds = 0.0;
    double mimi_decoder_conv1d_seconds = 0.0;
    double mimi_decoder_convtranspose_seconds = 0.0;
    std::array<double, 6> flow_backbone_layer_seconds{};
    std::array<double, 6> flow_net_block_seconds{};

    bool capture_flow_prompt_activations = false;
    bool flow_prompt_activations_captured = false;
    std::array<std::vector<float>, 6> flow_prompt_layer_outputs{};
    std::size_t flow_prompt_token_count = 0;
    std::size_t flow_prompt_hidden_size = 0;

    bool capture_flow_sampler_activations = false;
    bool flow_sampler_activations_captured = false;
    std::array<std::vector<float>, 6> flow_sampler_block_outputs{};
    std::size_t flow_sampler_hidden_size = 0;

    bool capture_mimi_transformer_activations = false;
    std::array<std::vector<float>, 2> mimi_transformer_layer_outputs{};
    std::size_t mimi_transformer_frames = 0;
    std::array<std::vector<float>, 2> mimi_transformer_second_call_layer_outputs{};
    std::size_t mimi_transformer_second_call_frames = 0;
    std::size_t mimi_transformer_capture_call_count = 0;
    std::size_t mimi_transformer_hidden_size = 0;
};

#ifdef POCKET_TTS_GGML_CUDA
bool cuda_tf32_override_is_disabled() {
#ifdef _MSC_VER
    char* value = nullptr;
    std::size_t length = 0;
    if (_dupenv_s(&value, &length, "NVIDIA_TF32_OVERRIDE") != 0 ||
        value == nullptr) {
        return false;
    }
    const bool disabled = std::string_view(value) == "0";
    std::free(value);
    return disabled;
#else
    const char* value = std::getenv("NVIDIA_TF32_OVERRIDE");
    return value != nullptr && std::string_view(value) == "0";
#endif
}
#endif

int resolve_cpu_thread_count(std::size_t requested) {
    if (requested > 0) {
        return static_cast<int>(requested);
    }
    const unsigned int hw = std::thread::hardware_concurrency();
    if (hw == 0) {
        return 4;
    }
    return static_cast<int>(std::clamp<unsigned int>(hw, 1U, 8U));
}

ggml_threadpool_t create_tuned_cpu_threadpool(int n_threads) noexcept {
    ggml_threadpool_params ttp = ggml_threadpool_params_default(n_threads);
    const unsigned int hw = std::thread::hardware_concurrency();
    // Reduce busy-spin polling when saturating all logical CPUs to avoid
    // OS scheduler starvation and tail-latency spikes.
    ttp.poll = (hw > 0U && static_cast<unsigned int>(n_threads) >= hw) ? 10 : 50;
    ttp.paused = true;
    return ggml_threadpool_new(&ttp);
}

class thread_policy_guard {
public:
    explicit thread_policy_guard(ggml_threadpool_t pool) noexcept : pool_(pool) {
        if (pool_ != nullptr) {
            ggml_threadpool_resume(pool_);
        }
    }

    ~thread_policy_guard() {
        if (pool_ != nullptr) {
            ggml_threadpool_pause(pool_);
        }
    }

    thread_policy_guard(const thread_policy_guard&) = delete;
    thread_policy_guard& operator=(const thread_policy_guard&) = delete;

private:
    ggml_threadpool_t pool_ = nullptr;
};

class GgufByteReader {
public:
    explicit GgufByteReader(std::ifstream& stream) noexcept : stream_(&stream) {}
    explicit GgufByteReader(std::span<const std::uint8_t> memory) noexcept : memory_(memory) {}

    void read_at(
        std::uint64_t offset,
        std::uint8_t* dst,
        std::size_t nbytes,
        const std::string& label) {
        if (nbytes == 0) {
            return;
        }
        if (stream_ != nullptr) {
            stream_->seekg(static_cast<std::streamoff>(offset), std::ios::beg);
            stream_->read(
                reinterpret_cast<char*>(dst),
                static_cast<std::streamsize>(nbytes));
            if (!(*stream_)) {
                throw std::runtime_error(
                    "Could not read tensor payload from GGUF file: " + label);
            }
            return;
        }
        if (offset > static_cast<std::uint64_t>(memory_.size()) ||
            nbytes > memory_.size() - static_cast<std::size_t>(offset)) {
            throw std::runtime_error(
                "GGUF tensor byte range exceeds memory buffer: " + label);
        }
        std::memcpy(dst, memory_.data() + static_cast<std::size_t>(offset), nbytes);
    }

private:
    std::ifstream* stream_ = nullptr;
    std::span<const std::uint8_t> memory_;
};

struct GgufTensorSource {
    ggml_tensor* meta = nullptr;
    std::uint64_t file_offset = 0;
    std::size_t nbytes = 0;
};

void fnv1a_update(std::uint64_t& hash, std::span<const std::uint8_t> bytes) {
    for (const std::uint8_t byte : bytes) {
        hash ^= static_cast<std::uint64_t>(byte);
        hash *= 1099511628211ULL;
    }
}

void fnv1a_update_string(std::uint64_t& hash, std::string_view text) {
    fnv1a_update(
        hash,
        std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(text.data()),
            text.size()));
    const std::uint8_t separator = 0;
    fnv1a_update(hash, std::span<const std::uint8_t>(&separator, 1));
}

std::string hex_hash(std::uint64_t hash) {
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(16) << hash;
    return out.str();
}

std::string stable_model_fingerprint(
    const std::unordered_map<std::string, GgufTensorSource>& tensor_map,
    GgufByteReader& reader) {
    std::vector<std::string> names;
    names.reserve(tensor_map.size());
    for (const auto& entry : tensor_map) {
        names.push_back(entry.first);
    }
    std::sort(names.begin(), names.end());

    std::array<std::uint8_t, 64> sample_buf{};
    std::uint64_t hash = 14695981039346656037ULL;
    for (const std::string& name : names) {
        const GgufTensorSource& src = tensor_map.at(name);
        const ggml_tensor* value = src.meta;
        fnv1a_update_string(hash, name);
        const std::int32_t type = static_cast<std::int32_t>(value->type);
        fnv1a_update(
            hash,
            std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(&type),
                sizeof(type)));
        fnv1a_update(
            hash,
            std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(value->ne),
                sizeof(value->ne)));
        const std::size_t nbytes = src.nbytes;
        if (nbytes > 0) {
            const std::size_t head = std::min<std::size_t>(nbytes, 64U);
            reader.read_at(src.file_offset, sample_buf.data(), head, name);
            fnv1a_update(hash, std::span<const std::uint8_t>(sample_buf.data(), head));
            if (nbytes > head) {
                const std::size_t tail = std::min<std::size_t>(nbytes - head, 64U);
                reader.read_at(src.file_offset + nbytes - tail, sample_buf.data(), tail, name);
                fnv1a_update(hash, std::span<const std::uint8_t>(sample_buf.data(), tail));
            }
        }
    }
    return hex_hash(hash);
}

std::string stable_voice_fingerprint(
    const std::string& model_fingerprint,
    const std::vector<std::vector<float>>& cache_k,
    const std::vector<std::vector<float>>& cache_v,
    std::int64_t offset,
    int kv_heads,
    int head_dim) {
    std::uint64_t hash = 14695981039346656037ULL;
    fnv1a_update_string(hash, model_fingerprint);
    fnv1a_update(
        hash,
        std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(&offset),
            sizeof(offset)));
    const std::size_t used_floats =
        static_cast<std::size_t>(std::max<std::int64_t>(0, offset)) *
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim);
    for (std::size_t layer = 0; layer < cache_k.size(); ++layer) {
        if (used_floats > cache_k[layer].size() || used_floats > cache_v[layer].size()) {
            throw std::runtime_error("Voice cache state is truncated.");
        }
        fnv1a_update(
            hash,
            std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(cache_k[layer].data()),
                used_floats * sizeof(float)));
        fnv1a_update(
            hash,
            std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(cache_v[layer].data()),
                used_floats * sizeof(float)));
    }
    return hex_hash(hash);
}

void write_u64_le(std::ostream& output, std::uint64_t value) {
    std::array<unsigned char, 8> bytes{};
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<unsigned char>((value >> (i * 8U)) & 0xffU);
    }
    output.write(reinterpret_cast<const char*>(bytes.data()), 8);
}

void validate_generation_options(const GenerationOptions& options) {
    if (!std::isfinite(options.temperature) || options.temperature < 0.0F) {
        throw std::invalid_argument(
            "Temperature must be finite and non-negative.");
    }
    if (!std::isfinite(options.eos_threshold)) {
        throw std::invalid_argument("EOS threshold must be finite.");
    }
    if (options.max_frames == 0 ||
        options.max_frames >
            static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Maximum frame count is out of range.");
    }
    if (options.max_tokens == 0) {
        throw std::invalid_argument("Maximum token count must be positive.");
    }
    if (options.threads >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Thread count is out of range.");
    }
    if (options.sampler_decode_steps == 0 ||
        options.sampler_decode_steps >
            static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Sampler decode steps are out of range.");
    }
    if (options.noise_clamp.has_value() &&
        (!std::isfinite(*options.noise_clamp) || *options.noise_clamp <= 0.0F)) {
        throw std::invalid_argument(
            "Noise clamp must be finite and positive when specified.");
    }
    if (options.decoder_batch_frames == 0 || options.decoder_batch_frames > 8U) {
        throw std::invalid_argument(
            "decoder_batch_frames must be between 1 and 8.");
    }
}

std::string flow_type_to_string(FlowType type) {
    switch (type) {
    case FlowType::Lsd:
        return "lsd";
    case FlowType::FlowMatching:
        return "flow_matching";
    case FlowType::Drifting:
        return "drifting";
    case FlowType::Pointwise:
        return "pointwise";
    }
    return "lsd";
}

FlowType parse_flow_type(std::string_view name) {
    if (name == "lsd") {
        return FlowType::Lsd;
    }
    if (name == "flow_matching") {
        return FlowType::FlowMatching;
    }
    if (name == "drifting") {
        return FlowType::Drifting;
    }
    if (name == "pointwise") {
        return FlowType::Pointwise;
    }
    return FlowType::Lsd;
}

bool read_gguf_str(const gguf_context* gguf, const char* key, std::string& out) {
    const std::int64_t idx = gguf_find_key(gguf, key);
    if (idx < 0 || gguf_get_kv_type(gguf, idx) != GGUF_TYPE_STRING) {
        return false;
    }
    const char* val = gguf_get_val_str(gguf, idx);
    if (val == nullptr) {
        return false;
    }
    out = val;
    return true;
}

bool read_gguf_u32(const gguf_context* gguf, const char* key, std::uint32_t& out) {
    const std::int64_t idx = gguf_find_key(gguf, key);
    if (idx < 0 || gguf_get_kv_type(gguf, idx) != GGUF_TYPE_UINT32) {
        return false;
    }
    out = gguf_get_val_u32(gguf, idx);
    return true;
}

bool read_gguf_f32(const gguf_context* gguf, const char* key, float& out) {
    const std::int64_t idx = gguf_find_key(gguf, key);
    if (idx < 0 || gguf_get_kv_type(gguf, idx) != GGUF_TYPE_FLOAT32) {
        return false;
    }
    out = gguf_get_val_f32(gguf, idx);
    return true;
}

bool read_gguf_bool(const gguf_context* gguf, const char* key, bool& out) {
    const std::int64_t idx = gguf_find_key(gguf, key);
    if (idx < 0 || gguf_get_kv_type(gguf, idx) != GGUF_TYPE_BOOL) {
        return false;
    }
    out = gguf_get_val_bool(gguf, idx);
    return true;
}

std::vector<float> pack_conv1d_weight_f32(
    const float* source,
    int kernel,
    int in_channels,
    int out_channels) {
    if (source == nullptr || kernel <= 0 || in_channels <= 0 || out_channels <= 0) {
        throw std::runtime_error("Conv1d weight tensor is missing or invalid.");
    }
    std::vector<float> packed(
        static_cast<std::size_t>(out_channels) * kernel * in_channels);
    for (int oc = 0; oc < out_channels; ++oc) {
        for (int k = 0; k < kernel; ++k) {
            for (int ic = 0; ic < in_channels; ++ic) {
                const std::size_t src_idx =
                    (static_cast<std::size_t>(oc) * in_channels + ic) * kernel + k;
                const std::size_t dst_idx =
                    (static_cast<std::size_t>(oc) * kernel + k) * in_channels + ic;
                packed[dst_idx] = source[src_idx];
            }
        }
    }
    return packed;
}

// Packs PyTorch ConvTranspose1d weight [in_channels, out_channels, kernel]
// (GGML shape [kernel, out_channels, in_channels]) into GGML 2D matmul weight
// [in_channels, kernel * out_channels] where row r = k * out_channels + oc.
std::vector<float> pack_convtranspose_ggml_weight_f32(
    const float* source,
    int kernel,
    int out_channels,
    int in_channels) {
    if (source == nullptr || kernel <= 0 || out_channels <= 0 || in_channels <= 0) {
        throw std::runtime_error("ConvTranspose weight tensor is missing or invalid.");
    }
    std::vector<float> packed(
        static_cast<std::size_t>(kernel) * out_channels * in_channels);
    for (int k = 0; k < kernel; ++k) {
        for (int oc = 0; oc < out_channels; ++oc) {
            const std::size_t row =
                static_cast<std::size_t>(k) * out_channels + oc;
            for (int ic = 0; ic < in_channels; ++ic) {
                const std::size_t src_idx =
                    (static_cast<std::size_t>(ic) * out_channels + oc) * kernel + k;
                packed[row * in_channels + ic] = source[src_idx];
            }
        }
    }
    return packed;
}

std::vector<float> pack_depthwise_convtranspose_weight_f32(
    const float* source,
    int kernel,
    int channels) {
    if (source == nullptr || kernel <= 0 || channels <= 0) {
        throw std::runtime_error("Upsample ConvTranspose weight tensor is missing or invalid.");
    }
    std::vector<float> packed(static_cast<std::size_t>(kernel) * channels);
    for (int k = 0; k < kernel; ++k) {
        for (int ch = 0; ch < channels; ++ch) {
            const std::size_t src_idx = static_cast<std::size_t>(ch) * kernel + k;
            packed[static_cast<std::size_t>(k) * channels + ch] = source[src_idx];
        }
    }
    return packed;
}

std::size_t count_words(const std::string& text) {
    std::istringstream stream(text);
    std::size_t words = 0;
    std::string token;
    while (stream >> token) {
        ++words;
    }
    return words;
}

std::size_t default_frames_after_eos_for_text(const std::string& text) {
    // Matches pocket_tts/models/text_chunking.py (3 for <= 4 words, 1 otherwise)
    // plus tts_model.py:801 (frames_after_eos_guess += 2).
    const std::size_t words = count_words(text);
    return words <= 4 ? 5U : 3U;
}

// Upstream tts_model.py:529,566-569: fade the first 5 ms of each non-warmed chunk in
// linearly (torch.linspace(0, 1, sample_rate // 200)) to eliminate fresh-state clicks.
void apply_chunk_fade_in(std::vector<float>& audio, std::uint32_t sample_rate) {
    const std::size_t fade_len = static_cast<std::size_t>(sample_rate / 200U);
    const std::size_t n = std::min(fade_len, audio.size());
    if (n == 0U) {
        return;
    }
    if (fade_len == 1U) {
        audio[0] = 0.0F;
        return;
    }
    const float denom = static_cast<float>(fade_len - 1U);
    for (std::size_t i = 0; i < n; ++i) {
        audio[i] *= static_cast<float>(i) / denom;
    }
}

// Persistent per-session GGML backend state (KV caches + streaming SEANet states
// + reusable graph allocators).
struct SessionRuntimeState {
    ggml_backend_t backend = nullptr;
    ggml_backend_t owned_backend = nullptr;
    ggml_threadpool_t owned_threadpool = nullptr;
    int owned_threadpool_n_threads = 0;

    // Optional dedicated CPU backend/threadpool for pipelined Mimi decoding.
    ggml_backend_t mimi_owned_backend = nullptr;
    ggml_threadpool_t mimi_owned_threadpool = nullptr;
    int mimi_owned_threadpool_n_threads = 0;

    // Flow LM KV cache on compute backend:
    //   flow_kv_k[L]: [head_dim, capacity, kv_heads]
    //   flow_kv_v[L]: [capacity, head_dim, kv_heads]
    int flow_cache_capacity = 0;
    std::int64_t flow_offset = 0;
    ggml_context* flow_kv_ctx = nullptr;
    ggml_backend_buffer_t flow_kv_buffer = nullptr;
    std::vector<ggml_tensor*> flow_kv_k;
    std::vector<ggml_tensor*> flow_kv_v;

    // Mimi Decoder persistent backend state (ping-pong KV cache + 11 SEANet conv states)
    int mimi_offset = 0;
    int mimi_kv_slot = 0;
    int mimi_kv_capacity = 0;
    ggml_context* mimi_state_ctx = nullptr;
    ggml_backend_buffer_t mimi_state_buffer = nullptr;
    std::array<std::vector<ggml_tensor*>, 2> mimi_kv_k;
    std::array<std::vector<ggml_tensor*>, 2> mimi_kv_v;

    ggml_tensor* dec_conv0_prev = nullptr;
    ggml_tensor* dec_convtr0_partial = nullptr;
    ggml_tensor* dec_res0_0_prev = nullptr;
    ggml_tensor* dec_res0_1_prev = nullptr;
    ggml_tensor* dec_convtr1_partial = nullptr;
    ggml_tensor* dec_res1_0_prev = nullptr;
    ggml_tensor* dec_res1_1_prev = nullptr;
    ggml_tensor* dec_convtr2_partial = nullptr;
    ggml_tensor* dec_res2_0_prev = nullptr;
    ggml_tensor* dec_res2_1_prev = nullptr;
    ggml_tensor* dec_conv_final_prev = nullptr;

    convtranspose_state mimi_upsample;

    // Whole-stage reusable GGML graph executors
    GgmlGraphExecutor flow_lm_exec;
    GgmlGraphExecutor flow_net_exec;
    GgmlGraphExecutor mimi_dec_exec;

    // Cached precomputed mean timestep embeddings for the active decode_steps
    std::size_t cached_decode_steps = 0;
    std::vector<std::vector<float>> cached_mean_time_embs;

    // Tracks which voice prefix [0 .. loaded_voice_offset - 1] is already
    // resident in flow_kv_buffer so repeated chunks/calls avoid re-uploading.
    std::string loaded_voice_fingerprint;
    std::int64_t loaded_voice_offset = -1;

    // Reusable host staging vectors to avoid per-frame heap allocations.
    // Mimi uses its own rope/mask scratch buffers so Flow LM and Mimi can run
    // concurrently in pipelined mode without sharing mutable vectors.
    std::vector<float> host_stage;
    std::vector<float> k_head_buf;
    std::vector<float> v_dim_buf;
    std::vector<float> rope_cos;
    std::vector<float> rope_sin;
    std::vector<float> mask_vals;
    std::vector<float> cond_emb;
    std::vector<float> unnormalized;
    std::vector<float> quantized;
    std::vector<float> upsampled;
    std::vector<float> mimi_rope_cos;
    std::vector<float> mimi_rope_sin;
    std::vector<float> mimi_mask_vals;
    std::mt19937 rng{0};

    SessionRuntimeState() = default;
    ~SessionRuntimeState() { release(); }
    SessionRuntimeState(const SessionRuntimeState&) = delete;
    SessionRuntimeState& operator=(const SessionRuntimeState&) = delete;

    SessionRuntimeState(SessionRuntimeState&& other) noexcept {
        *this = std::move(other);
    }

    SessionRuntimeState& operator=(SessionRuntimeState&& other) noexcept {
        if (this != &other) {
            release();
            backend = other.backend;
            owned_backend = other.owned_backend;
            owned_threadpool = other.owned_threadpool;
            owned_threadpool_n_threads = other.owned_threadpool_n_threads;
            mimi_owned_backend = other.mimi_owned_backend;
            mimi_owned_threadpool = other.mimi_owned_threadpool;
            mimi_owned_threadpool_n_threads = other.mimi_owned_threadpool_n_threads;

            flow_cache_capacity = other.flow_cache_capacity;
            flow_offset = other.flow_offset;
            flow_kv_ctx = other.flow_kv_ctx;
            flow_kv_buffer = other.flow_kv_buffer;
            flow_kv_k = std::move(other.flow_kv_k);
            flow_kv_v = std::move(other.flow_kv_v);

            mimi_offset = other.mimi_offset;
            mimi_kv_slot = other.mimi_kv_slot;
            mimi_kv_capacity = other.mimi_kv_capacity;
            mimi_state_ctx = other.mimi_state_ctx;
            mimi_state_buffer = other.mimi_state_buffer;
            mimi_kv_k = std::move(other.mimi_kv_k);
            mimi_kv_v = std::move(other.mimi_kv_v);

            dec_conv0_prev = other.dec_conv0_prev;
            dec_convtr0_partial = other.dec_convtr0_partial;
            dec_res0_0_prev = other.dec_res0_0_prev;
            dec_res0_1_prev = other.dec_res0_1_prev;
            dec_convtr1_partial = other.dec_convtr1_partial;
            dec_res1_0_prev = other.dec_res1_0_prev;
            dec_res1_1_prev = other.dec_res1_1_prev;
            dec_convtr2_partial = other.dec_convtr2_partial;
            dec_res2_0_prev = other.dec_res2_0_prev;
            dec_res2_1_prev = other.dec_res2_1_prev;
            dec_conv_final_prev = other.dec_conv_final_prev;

            mimi_upsample = std::move(other.mimi_upsample);
            flow_lm_exec = std::move(other.flow_lm_exec);
            flow_net_exec = std::move(other.flow_net_exec);
            mimi_dec_exec = std::move(other.mimi_dec_exec);
            cached_decode_steps = other.cached_decode_steps;
            cached_mean_time_embs = std::move(other.cached_mean_time_embs);
            loaded_voice_fingerprint = std::move(other.loaded_voice_fingerprint);
            loaded_voice_offset = other.loaded_voice_offset;
            host_stage = std::move(other.host_stage);
            k_head_buf = std::move(other.k_head_buf);
            v_dim_buf = std::move(other.v_dim_buf);
            rope_cos = std::move(other.rope_cos);
            rope_sin = std::move(other.rope_sin);
            mask_vals = std::move(other.mask_vals);
            cond_emb = std::move(other.cond_emb);
            unnormalized = std::move(other.unnormalized);
            quantized = std::move(other.quantized);
            upsampled = std::move(other.upsampled);
            mimi_rope_cos = std::move(other.mimi_rope_cos);
            mimi_rope_sin = std::move(other.mimi_rope_sin);
            mimi_mask_vals = std::move(other.mimi_mask_vals);
            rng = other.rng;

            other.backend = nullptr;
            other.owned_backend = nullptr;
            other.owned_threadpool = nullptr;
            other.owned_threadpool_n_threads = 0;
            other.mimi_owned_backend = nullptr;
            other.mimi_owned_threadpool = nullptr;
            other.mimi_owned_threadpool_n_threads = 0;
            other.flow_cache_capacity = 0;
            other.flow_offset = 0;
            other.loaded_voice_offset = -1;
            other.flow_kv_ctx = nullptr;
            other.flow_kv_buffer = nullptr;
            other.mimi_state_ctx = nullptr;
            other.mimi_state_buffer = nullptr;
            other.dec_conv0_prev = nullptr;
            other.dec_convtr0_partial = nullptr;
            other.dec_res0_0_prev = nullptr;
            other.dec_res0_1_prev = nullptr;
            other.dec_convtr1_partial = nullptr;
            other.dec_res1_0_prev = nullptr;
            other.dec_res1_1_prev = nullptr;
            other.dec_convtr2_partial = nullptr;
            other.dec_res2_0_prev = nullptr;
            other.dec_res2_1_prev = nullptr;
            other.dec_conv_final_prev = nullptr;
        }
        return *this;
    }

    ggml_backend_t mimi_backend() const noexcept {
        return mimi_owned_backend != nullptr ? mimi_owned_backend : backend;
    }

    static ggml_threadpool_t configure_cpu_backend_pool(
        ggml_backend_t cpu_backend,
        ggml_threadpool_t& pool,
        int& pool_n_threads,
        int n_threads) {
        if (cpu_backend == nullptr) {
            return nullptr;
        }
        const int clamped = std::max(1, n_threads);
        ggml_backend_cpu_set_n_threads(cpu_backend, clamped);
        if (clamped <= 1) {
            ggml_backend_cpu_set_threadpool(cpu_backend, nullptr);
            return nullptr;
        }
        if (pool != nullptr && pool_n_threads == clamped) {
            ggml_backend_cpu_set_threadpool(cpu_backend, pool);
            return pool;
        }
        ggml_backend_cpu_set_threadpool(cpu_backend, nullptr);
        if (pool != nullptr) {
            ggml_threadpool_free(pool);
            pool = nullptr;
            pool_n_threads = 0;
        }
        pool = create_tuned_cpu_threadpool(clamped);
        if (pool != nullptr) {
            pool_n_threads = clamped;
            ggml_backend_cpu_set_threadpool(cpu_backend, pool);
        }
        return pool;
    }

    ggml_threadpool_t configure_owned_cpu_threadpool(int n_threads) {
        return configure_cpu_backend_pool(
            owned_backend, owned_threadpool, owned_threadpool_n_threads, n_threads);
    }

    ggml_threadpool_t ensure_mimi_cpu_backend(int n_threads) {
        if (mimi_owned_backend == nullptr) {
            mimi_owned_backend = ggml_backend_cpu_init();
            if (mimi_owned_backend == nullptr) {
                throw std::runtime_error(
                    "Could not initialize pipelined Mimi CPU backend.");
            }
        }
        return configure_cpu_backend_pool(
            mimi_owned_backend,
            mimi_owned_threadpool,
            mimi_owned_threadpool_n_threads,
            n_threads);
    }

    void release_mimi_cpu_backend() noexcept {
        if (mimi_owned_backend != nullptr) {
            ggml_backend_cpu_set_threadpool(mimi_owned_backend, nullptr);
            ggml_backend_free(mimi_owned_backend);
            mimi_owned_backend = nullptr;
        }
        if (mimi_owned_threadpool != nullptr) {
            ggml_threadpool_free(mimi_owned_threadpool);
            mimi_owned_threadpool = nullptr;
            mimi_owned_threadpool_n_threads = 0;
        }
    }

    void release() noexcept {
        flow_lm_exec.reset();
        flow_net_exec.reset();
        mimi_dec_exec.reset();
        if (flow_kv_buffer != nullptr) {
            ggml_backend_buffer_free(flow_kv_buffer);
            flow_kv_buffer = nullptr;
        }
        if (flow_kv_ctx != nullptr) {
            ggml_free(flow_kv_ctx);
            flow_kv_ctx = nullptr;
        }
        if (mimi_state_buffer != nullptr) {
            ggml_backend_buffer_free(mimi_state_buffer);
            mimi_state_buffer = nullptr;
        }
        if (mimi_state_ctx != nullptr) {
            ggml_free(mimi_state_ctx);
            mimi_state_ctx = nullptr;
        }
        release_mimi_cpu_backend();
        if (owned_backend != nullptr) {
            ggml_backend_cpu_set_threadpool(owned_backend, nullptr);
            ggml_backend_free(owned_backend);
            owned_backend = nullptr;
        }
        if (owned_threadpool != nullptr) {
            ggml_threadpool_free(owned_threadpool);
            owned_threadpool = nullptr;
            owned_threadpool_n_threads = 0;
        }
        flow_kv_k.clear();
        flow_kv_v.clear();
        mimi_kv_k[0].clear();
        mimi_kv_k[1].clear();
        mimi_kv_v[0].clear();
        mimi_kv_v[1].clear();
        loaded_voice_fingerprint.clear();
        loaded_voice_offset = -1;
        flow_cache_capacity = 0;
        flow_offset = 0;
        mimi_offset = 0;
        mimi_kv_slot = 0;
        mimi_kv_capacity = 0;
        backend = nullptr;
    }

    void allocate_flow_kv(int capacity, int num_layers, int kv_heads, int head_dim) {
        if (capacity <= 0 || capacity > kMaxFlowCacheSize) {
            throw std::length_error(
                "Prompt and generated sequence exceed maximum Flow LM KV cache capacity.");
        }
        ggml_init_params params{};
        params.mem_size =
            std::max<std::size_t>(65536U, static_cast<std::size_t>(num_layers) * 2U * (sizeof(ggml_tensor) + 128U));
        params.no_alloc = true;
        ggml_context* new_ctx = ggml_init(params);
        if (new_ctx == nullptr) {
            throw std::runtime_error("Could not allocate Flow LM KV cache metadata context.");
        }
        std::vector<ggml_tensor*> new_k(static_cast<std::size_t>(num_layers), nullptr);
        std::vector<ggml_tensor*> new_v(static_cast<std::size_t>(num_layers), nullptr);
        for (int l = 0; l < num_layers; ++l) {
            new_k[static_cast<std::size_t>(l)] =
                ggml_new_tensor_3d(new_ctx, GGML_TYPE_F32, head_dim, capacity, kv_heads);
            new_v[static_cast<std::size_t>(l)] =
                ggml_new_tensor_3d(new_ctx, GGML_TYPE_F32, capacity, head_dim, kv_heads);
        }
        ggml_backend_buffer_t new_buf = ggml_backend_alloc_ctx_tensors(new_ctx, backend);
        if (new_buf == nullptr) {
            ggml_free(new_ctx);
            throw std::runtime_error("Could not allocate Flow LM KV cache on GGML backend.");
        }
        ggml_backend_buffer_clear(new_buf, 0);

        // Preserve any active prefix [0 .. flow_offset - 1] when growing capacity.
        const int keep = static_cast<int>(std::min<std::int64_t>(flow_offset, flow_cache_capacity));
        if (keep > 0 && flow_kv_buffer != nullptr) {
            std::vector<float> tmp_k(static_cast<std::size_t>(keep) * head_dim);
            std::vector<float> tmp_v(static_cast<std::size_t>(keep));
            for (int l = 0; l < num_layers; ++l) {
                ggml_tensor* old_k = flow_kv_k[static_cast<std::size_t>(l)];
                ggml_tensor* dst_k = new_k[static_cast<std::size_t>(l)];
                ggml_tensor* old_v = flow_kv_v[static_cast<std::size_t>(l)];
                ggml_tensor* dst_v = new_v[static_cast<std::size_t>(l)];
                for (int h = 0; h < kv_heads; ++h) {
                    const std::size_t k_bytes = static_cast<std::size_t>(keep) * head_dim * sizeof(float);
                    ggml_backend_tensor_get(
                        old_k, tmp_k.data(), static_cast<std::size_t>(h) * old_k->nb[2], k_bytes);
                    ggml_backend_tensor_set(
                        dst_k, tmp_k.data(), static_cast<std::size_t>(h) * dst_k->nb[2], k_bytes);
                    for (int d = 0; d < head_dim; ++d) {
                        const std::size_t v_bytes = static_cast<std::size_t>(keep) * sizeof(float);
                        ggml_backend_tensor_get(
                            old_v,
                            tmp_v.data(),
                            static_cast<std::size_t>(h) * old_v->nb[2] +
                                static_cast<std::size_t>(d) * old_v->nb[1],
                            v_bytes);
                        ggml_backend_tensor_set(
                            dst_v,
                            tmp_v.data(),
                            static_cast<std::size_t>(h) * dst_v->nb[2] +
                                static_cast<std::size_t>(d) * dst_v->nb[1],
                            v_bytes);
                    }
                }
            }
        }
        if (keep < loaded_voice_offset) {
            loaded_voice_fingerprint.clear();
            loaded_voice_offset = -1;
        }

        if (flow_kv_buffer != nullptr) {
            ggml_backend_buffer_free(flow_kv_buffer);
        }
        if (flow_kv_ctx != nullptr) {
            ggml_free(flow_kv_ctx);
        }
        flow_kv_ctx = new_ctx;
        flow_kv_buffer = new_buf;
        flow_kv_k = std::move(new_k);
        flow_kv_v = std::move(new_v);
        flow_cache_capacity = capacity;
    }

    void ensure_flow_capacity(int required_positions, int num_layers, int kv_heads, int head_dim) {
        if (required_positions <= flow_cache_capacity) {
            return;
        }
        if (required_positions > kMaxFlowCacheSize) {
            throw std::length_error(
                "Prompt and generated sequence exceed maximum Flow LM KV cache capacity.");
        }
        int new_capacity = std::max(flow_cache_capacity, kInitialFlowCacheSize);
        while (new_capacity < required_positions) {
            new_capacity = std::min(kMaxFlowCacheSize, new_capacity * 2);
        }
        allocate_flow_kv(new_capacity, num_layers, kv_heads, head_dim);
    }

    void reset_mimi_state() {
        mimi_offset = 0;
        mimi_kv_slot = 0;
        if (mimi_state_buffer != nullptr) {
            ggml_backend_buffer_clear(mimi_state_buffer, 0);
        }
        mimi_upsample.reset();
    }
};

} // namespace

struct VoiceState::implementation {
    int num_layers = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int cache_capacity = 0;
    std::vector<std::vector<float>> cache_k; // [offset, kv_heads, head_dim]
    std::vector<std::vector<float>> cache_v; // [offset, kv_heads, head_dim]
    std::int64_t offset = 0;
    std::string model_fingerprint;
    std::string state_fingerprint;
};

VoiceState::VoiceState() : implementation_(std::make_unique<implementation>()) {}
VoiceState::~VoiceState() = default;
VoiceState::VoiceState(const VoiceState& other)
    : implementation_(std::make_unique<implementation>(*other.implementation_)) {}
VoiceState& VoiceState::operator=(const VoiceState& other) {
    if (this != &other) {
        *implementation_ = *other.implementation_;
    }
    return *this;
}
VoiceState::VoiceState(VoiceState&&) noexcept = default;
VoiceState& VoiceState::operator=(VoiceState&&) noexcept = default;

std::string VoiceState::fingerprint() const {
    return implementation_->state_fingerprint;
}

struct Engine::implementation {
    ggml_context* backend_weights_ctx = nullptr;
    ggml_context* backend_repack_ctx = nullptr;
    ggml_backend_t compute_backend_handle = nullptr;
    ggml_backend_buffer_t backend_weights_buffer = nullptr;
    ggml_backend_buffer_t backend_repack_buffer = nullptr;
    ggml_backend_buffer_type_t cpu_repack_buft = nullptr;
    ComputeBackend compute_backend = ComputeBackend::CPU;

    Tokenizer tokenizer;
    ModelConfig config;
    std::string model_fingerprint;

    // Small CPU-side constants & embedding lookup tables
    std::vector<float> flow_bos_emb;
    std::vector<float> flow_bos_before_voice;
    std::vector<float> flow_emb_mean;
    std::vector<float> flow_emb_std;
    std::vector<float> flow_conditioner_embed;
    std::vector<float> flow_conditioner_proj_w;
    std::vector<float> flow_speaker_proj_w;
    std::vector<float> mimi_quantizer_w;
    std::vector<float> mimi_upsample_w;

    // Staged GGML backend weights (Flow LM + Flow Net)
    ggml_tensor* flow_input_linear_w = nullptr;
    ggml_tensor* flow_out_norm_w = nullptr;
    ggml_tensor* flow_out_norm_b = nullptr;
    ggml_tensor* flow_z_proj_w = nullptr;
    ggml_tensor* flow_out_eos_w = nullptr;
    ggml_tensor* flow_out_eos_b = nullptr;
    std::vector<FlowLayerWeights> flow_layers;
    FlowNetWeights flow_net;

    // Staged GGML backend weights (Mimi Decoder Transformer + SEANet Decoder)
    std::vector<MimiTransformerLayerWeights> mimi_decoder_layers;
    StagedConv1d mimi_dec_conv0;
    StagedConvTranspose mimi_dec_convtr0;
    StagedConv1d mimi_dec_res0_0;
    StagedConv1d mimi_dec_res0_1;
    StagedConvTranspose mimi_dec_convtr1;
    StagedConv1d mimi_dec_res1_0;
    StagedConv1d mimi_dec_res1_1;
    StagedConvTranspose mimi_dec_convtr2;
    StagedConv1d mimi_dec_res2_0;
    StagedConv1d mimi_dec_res2_1;
    StagedConv1d mimi_dec_conv_final;

    // Staged GGML backend weights (Mimi Encoder when has_voice_cloning)
    std::vector<MimiTransformerLayerWeights> mimi_encoder_layers;
    StagedConv1d mimi_enc_conv0;
    StagedConv1d mimi_enc_res0_0;
    StagedConv1d mimi_enc_res0_1;
    StagedConv1d mimi_enc_conv3;
    StagedConv1d mimi_enc_res1_0;
    StagedConv1d mimi_enc_res1_1;
    StagedConv1d mimi_enc_conv6;
    StagedConv1d mimi_enc_res2_0;
    StagedConv1d mimi_enc_res2_1;
    StagedConv1d mimi_enc_conv9;
    StagedConv1d mimi_enc_conv11;
    StagedConv1d mimi_enc_downsample;

    // Persistent GGML CPU threadpool (eliminates per-graph OS thread spawn/join
    // overhead and tunes poll cycles to prevent tail-latency starvation).
    ggml_threadpool_t cpu_threadpool = nullptr;
    int cpu_threadpool_n_threads = 0;

    // Reusable runtime state for Engine::generate() (zero per-call KV/allocator churn).
    SessionRuntimeState generate_runtime;

    // Synchronization for concurrent multi-session inference on one Engine.
    mutable std::shared_mutex lifecycle_mutex;
    mutable std::mutex gpu_compute_mutex;

    // Active loaded voice for Engine::generate()
    VoiceState active_voice;
    bool model_loaded = false;
    bool voice_loaded = false;
    double model_load_seconds = 0.0;
    double voice_load_seconds = 0.0;

    ~implementation() {
        release();
    }

    bool use_cpu_fused() const noexcept {
        return compute_backend == ComputeBackend::CPU;
    }

    bool avoid_cuda_mmf() const noexcept {
        return compute_backend == ComputeBackend::CUDA;
    }

    ggml_status compute_graph(ggml_backend_t backend, ggml_cgraph* graph) const {
        if (compute_backend != ComputeBackend::CPU) {
            std::lock_guard<std::mutex> lock(gpu_compute_mutex);
            return ggml_backend_graph_compute(backend, graph);
        }
        return ggml_backend_graph_compute(backend, graph);
    }

    static ggml_backend_buffer_type_t discover_cpu_repack_buft(
        ggml_backend_t backend) noexcept {
        if (backend == nullptr) {
            return nullptr;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (dev == nullptr) {
            return nullptr;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (reg == nullptr) {
            return nullptr;
        }
        auto get_extra_bufts = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts"));
        if (get_extra_bufts == nullptr) {
            return nullptr;
        }
        ggml_backend_buffer_type_t* bufts = get_extra_bufts(dev);
        if (bufts == nullptr) {
            return nullptr;
        }
        for (int i = 0; bufts[i] != nullptr; ++i) {
            const char* name = ggml_backend_buft_name(bufts[i]);
            if (name != nullptr && std::string_view(name) == "CPU_REPACK") {
                return bufts[i];
            }
        }
        return nullptr;
    }

    static bool cpu_repack_supports_2d(
        ggml_backend_buffer_type_t buft,
        ggml_type type,
        int output_rows) noexcept {
        if (buft == nullptr || output_rows <= 0 || !ggml_is_quantized(type)) {
            return false;
        }
        const std::int64_t blck = ggml_blck_size(type);
        if (blck <= 0) {
            return false;
        }
        // Probe GGML's compiled CPU_REPACK buffer type directly instead of
        // duplicating GGML's internal ISA/compiler trait matrix (safe across
        // x86 AVX2/AVX-512, Windows/Linux/macOS ARM64 NEON/DotProd/I8MM, etc.).
        ggml_init_params params{};
        params.mem_size = ggml_tensor_overhead() * 4U;
        params.mem_buffer = nullptr;
        params.no_alloc = true;
        ggml_context* probe_ctx = ggml_init(params);
        if (probe_ctx == nullptr) {
            return false;
        }
        ggml_tensor* probe = ggml_new_tensor_2d(probe_ctx, type, blck, output_rows);
        bool supported = false;
        if (probe != nullptr) {
            ggml_backend_buffer_t probe_buf =
                ggml_backend_alloc_ctx_tensors_from_buft(probe_ctx, buft);
            if (probe_buf != nullptr) {
                supported = (probe->extra != nullptr);
                ggml_backend_buffer_free(probe_buf);
            }
        }
        ggml_free(probe_ctx);
        return supported;
    }

    ggml_threadpool_t acquire_cpu_threadpool(int n_threads) {
        if (compute_backend != ComputeBackend::CPU || compute_backend_handle == nullptr) {
            return nullptr;
        }
        return SessionRuntimeState::configure_cpu_backend_pool(
            compute_backend_handle, cpu_threadpool, cpu_threadpool_n_threads, n_threads);
    }

    void release() noexcept {
        generate_runtime.release();
        if (compute_backend_handle != nullptr && compute_backend == ComputeBackend::CPU) {
            ggml_backend_cpu_set_threadpool(compute_backend_handle, nullptr);
        }
        if (backend_repack_buffer != nullptr) {
            ggml_backend_buffer_free(backend_repack_buffer);
            backend_repack_buffer = nullptr;
        }
        if (backend_repack_ctx != nullptr) {
            ggml_free(backend_repack_ctx);
            backend_repack_ctx = nullptr;
        }
        cpu_repack_buft = nullptr;
        if (backend_weights_buffer != nullptr) {
            ggml_backend_buffer_free(backend_weights_buffer);
            backend_weights_buffer = nullptr;
        }
        if (backend_weights_ctx != nullptr) {
            ggml_free(backend_weights_ctx);
            backend_weights_ctx = nullptr;
        }
        if (compute_backend_handle != nullptr) {
            ggml_backend_free(compute_backend_handle);
            compute_backend_handle = nullptr;
        }
        if (cpu_threadpool != nullptr) {
            ggml_threadpool_free(cpu_threadpool);
            cpu_threadpool = nullptr;
            cpu_threadpool_n_threads = 0;
        }
        flow_layers.clear();
        flow_net = FlowNetWeights{};
        mimi_decoder_layers.clear();
        mimi_encoder_layers.clear();
        flow_bos_emb.clear();
        flow_bos_before_voice.clear();
        flow_emb_mean.clear();
        flow_emb_std.clear();
        flow_conditioner_embed.clear();
        flow_conditioner_proj_w.clear();
        flow_speaker_proj_w.clear();
        mimi_quantizer_w.clear();
        mimi_upsample_w.clear();
        model_fingerprint.clear();
        model_loaded = false;
        voice_loaded = false;
    }

    static const GgufTensorSource* find_source(
        const std::unordered_map<std::string, GgufTensorSource>& tensor_map,
        const std::string& name) {
        const auto it = tensor_map.find(name);
        return it == tensor_map.end() ? nullptr : &it->second;
    }

    static const GgufTensorSource& require_source(
        const std::unordered_map<std::string, GgufTensorSource>& tensor_map,
        const std::string& name) {
        const GgufTensorSource* s = find_source(tensor_map, name);
        if (s == nullptr || s->meta == nullptr) {
            throw std::runtime_error("Model is missing tensor: " + name);
        }
        return *s;
    }

    static ggml_tensor* find_tensor(
        const std::unordered_map<std::string, GgufTensorSource>& tensor_map,
        const std::string& name) {
        const GgufTensorSource* s = find_source(tensor_map, name);
        return s == nullptr ? nullptr : s->meta;
    }

    static ggml_tensor* require_tensor(
        const std::unordered_map<std::string, GgufTensorSource>& tensor_map,
        const std::string& name) {
        return require_source(tensor_map, name).meta;
    }

    static void read_source_bytes(
        const GgufTensorSource& src,
        const std::string& name,
        GgufByteReader& reader,
        std::vector<std::uint8_t>& raw_buf) {
        raw_buf.resize(src.nbytes);
        if (src.nbytes == 0) {
            return;
        }
        reader.read_at(src.file_offset, raw_buf.data(), src.nbytes, name);
    }

    static std::vector<float> read_tensor_f32(
        const std::unordered_map<std::string, GgufTensorSource>& tensor_map,
        const std::string& name,
        GgufByteReader& reader,
        std::vector<std::uint8_t>& raw_buf) {
        const GgufTensorSource& src = require_source(tensor_map, name);
        if (!supports_tensor_element_type(src.meta)) {
            throw std::runtime_error("Unsupported tensor dtype for: " + name);
        }
        read_source_bytes(src, name, reader, raw_buf);
        return unpack_raw_f32(
            raw_buf.data(),
            src.meta->type,
            static_cast<std::size_t>(ggml_nelements(src.meta)));
    }

    ggml_type staged_matmul_type_for(const ggml_tensor* source) const {
        if (ggml_is_quantized(source->type)) {
            if (!supports_ggml_matmul_weight_type(source->type)) {
                throw std::runtime_error(
                    "Unsupported quantized tensor type: " +
                    std::string(ggml_type_name(source->type)));
            }
            return source->type;
        }
        // On GPU backends (CUDA, Metal, Vulkan), stage non-quantized weights as
        // exact IEEE-754 F32 so GPU matmuls never truncate BF16/F32 weights or
        // activations to 10-bit FP16 (~400 MiB total VRAM for 100M params).
        if (compute_backend != ComputeBackend::CPU) {
            return GGML_TYPE_F32;
        }
        // On CPUs with hardware F16->F32 dot-product/GEMM kernels (AVX-512,
        // AVX+F16C, ARM FP16), staging BF16/F16 weights as GGML_TYPE_F16 halves
        // weight RAM and memory bandwidth while keeping activations in exact F32.
        if (cpu_has_fast_f16_f32() &&
            (source->type == GGML_TYPE_BF16 || source->type == GGML_TYPE_F16)) {
            return GGML_TYPE_F16;
        }
        return GGML_TYPE_F32;
    }

    ggml_type staged_conv_type_for(const ggml_tensor* source) const {
        if (compute_backend == ComputeBackend::CPU &&
            cpu_has_fast_f16_f32() &&
            (source->type == GGML_TYPE_BF16 || source->type == GGML_TYPE_F16)) {
            return GGML_TYPE_F16;
        }
        return GGML_TYPE_F32;
    }

    static void upload_f32_vector_to_staged(
        const std::vector<float>& f32,
        ggml_tensor* staged,
        const std::string& name) {
        if (staged->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(staged, f32.data(), 0, ggml_nbytes(staged));
            return;
        }
        if (staged->type == GGML_TYPE_F16) {
            for (const float v : f32) {
                if (!std::isfinite(v) || std::abs(v) > 65504.0F) {
                    throw std::runtime_error(
                        "Weight value out of FP16 range while staging: " + name);
                }
            }
            std::vector<ggml_fp16_t> f16(f32.size());
            ggml_fp32_to_fp16_row(f32.data(), f16.data(), static_cast<int64_t>(f32.size()));
            ggml_backend_tensor_set(staged, f16.data(), 0, ggml_nbytes(staged));
            return;
        }
        throw std::runtime_error("Unsupported backend staging target type for: " + name);
    }

    ggml_tensor* declare_staged_2d(
        const std::unordered_map<std::string, GgufTensorSource>& tensor_map,
        const std::string& name,
        int input_size,
        int output_size,
        bool force_f32 = false) const {
        const ggml_tensor* source = require_tensor(tensor_map, name);
        if (source->ne[0] != input_size || source->ne[1] != output_size) {
            throw std::runtime_error(
                "Tensor shape mismatch for " + name + ": expected [" +
                std::to_string(input_size) + ", " + std::to_string(output_size) + "]");
        }
        const ggml_type dst_type = force_f32 ? GGML_TYPE_F32 : staged_matmul_type_for(source);
        const bool use_repack =
            compute_backend == ComputeBackend::CPU &&
            cpu_repack_buft != nullptr &&
            backend_repack_ctx != nullptr &&
            ggml_is_quantized(dst_type) &&
            cpu_repack_supports_2d(cpu_repack_buft, dst_type, output_size);
        ggml_context* target_ctx = use_repack ? backend_repack_ctx : backend_weights_ctx;
        ggml_tensor* staged = ggml_new_tensor_2d(
            target_ctx, dst_type, input_size, output_size);
        if (staged == nullptr || ggml_nelements(staged) != ggml_nelements(source)) {
            throw std::runtime_error("Could not stage backend weight: " + name);
        }
        return staged;
    }

    ggml_tensor* declare_staged_1d_f32(
        const std::unordered_map<std::string, GgufTensorSource>& tensor_map,
        const std::string& name,
        int length) const {
        const ggml_tensor* source = require_tensor(tensor_map, name);
        if (static_cast<int>(ggml_nelements(source)) != length) {
            throw std::runtime_error(
                "1D tensor length mismatch for " + name + ": expected " +
                std::to_string(length));
        }
        ggml_tensor* staged = ggml_new_tensor_1d(backend_weights_ctx, GGML_TYPE_F32, length);
        if (staged == nullptr) {
            throw std::runtime_error("Could not stage 1D backend tensor: " + name);
        }
        return staged;
    }

    static void upload_tensor(
        const std::unordered_map<std::string, GgufTensorSource>& tensor_map,
        const std::string& name,
        ggml_tensor* staged,
        GgufByteReader& reader,
        std::vector<std::uint8_t>& raw_buf) {
        const GgufTensorSource& src = require_source(tensor_map, name);
        read_source_bytes(src, name, reader, raw_buf);
        if (staged->type == src.meta->type) {
            ggml_backend_tensor_set(staged, raw_buf.data(), 0, ggml_nbytes(staged));
            return;
        }
        const std::vector<float> f32 = unpack_raw_f32(
            raw_buf.data(),
            src.meta->type,
            static_cast<std::size_t>(ggml_nelements(src.meta)));
        upload_f32_vector_to_staged(f32, staged, name);
    }

    StagedConv1d declare_conv1d(
        const std::unordered_map<std::string, GgufTensorSource>& tensor_map,
        const std::string& weight_name,
        const std::string& bias_name,
        int stride,
        bool replicate_first = false) const {
        const ggml_tensor* w = require_tensor(tensor_map, weight_name);
        StagedConv1d spec;
        spec.kernel = static_cast<int>(w->ne[0]);
        spec.in_channels = static_cast<int>(w->ne[1]);
        spec.out_channels = static_cast<int>(w->ne[2]);
        spec.stride = stride > 0 ? stride : std::max(1, spec.kernel / 2);
        spec.replicate_first = replicate_first;
        spec.weight = ggml_new_tensor_2d(
            backend_weights_ctx,
            staged_conv_type_for(w),
            static_cast<int64_t>(spec.kernel) * spec.in_channels,
            spec.out_channels);
        if (spec.weight == nullptr) {
            throw std::runtime_error("Could not stage Conv1d weight: " + weight_name);
        }
        if (!bias_name.empty()) {
            spec.bias = declare_staged_1d_f32(tensor_map, bias_name, spec.out_channels);
        }
        return spec;
    }

    static void upload_conv1d(
        const std::unordered_map<std::string, GgufTensorSource>& tensor_map,
        const std::string& weight_name,
        const std::string& bias_name,
        const StagedConv1d& spec,
        GgufByteReader& reader,
        std::vector<std::uint8_t>& raw_buf) {
        const std::vector<float> src_f32 =
            read_tensor_f32(tensor_map, weight_name, reader, raw_buf);
        const std::vector<float> packed = pack_conv1d_weight_f32(
            src_f32.data(), spec.kernel, spec.in_channels, spec.out_channels);
        upload_f32_vector_to_staged(packed, spec.weight, weight_name);
        if (!bias_name.empty() && spec.bias != nullptr) {
            upload_tensor(tensor_map, bias_name, spec.bias, reader, raw_buf);
        }
    }

    StagedConvTranspose declare_convtranspose(
        const std::unordered_map<std::string, GgufTensorSource>& tensor_map,
        const std::string& weight_name,
        const std::string& bias_name) const {
        const ggml_tensor* w = require_tensor(tensor_map, weight_name);
        StagedConvTranspose spec;
        spec.kernel = static_cast<int>(w->ne[0]);
        spec.out_channels = static_cast<int>(w->ne[1]);
        spec.in_channels = static_cast<int>(w->ne[2]);
        spec.stride = std::max(1, spec.kernel / 2);
        spec.weight = ggml_new_tensor_2d(
            backend_weights_ctx,
            staged_conv_type_for(w),
            spec.in_channels,
            static_cast<int64_t>(spec.kernel) * spec.out_channels);
        if (spec.weight == nullptr) {
            throw std::runtime_error("Could not stage ConvTranspose weight: " + weight_name);
        }
        if (!bias_name.empty()) {
            spec.bias = declare_staged_1d_f32(tensor_map, bias_name, spec.out_channels);
        }
        return spec;
    }

    static void upload_convtranspose(
        const std::unordered_map<std::string, GgufTensorSource>& tensor_map,
        const std::string& weight_name,
        const std::string& bias_name,
        const StagedConvTranspose& spec,
        GgufByteReader& reader,
        std::vector<std::uint8_t>& raw_buf) {
        const std::vector<float> src_f32 =
            read_tensor_f32(tensor_map, weight_name, reader, raw_buf);
        const std::vector<float> packed = pack_convtranspose_ggml_weight_f32(
            src_f32.data(), spec.kernel, spec.out_channels, spec.in_channels);
        upload_f32_vector_to_staged(packed, spec.weight, weight_name);
        if (!bias_name.empty() && spec.bias != nullptr) {
            upload_tensor(tensor_map, bias_name, spec.bias, reader, raw_buf);
        }
    }

    void discover_model_config(
        const gguf_context* gguf,
        const std::unordered_map<std::string, GgufTensorSource>& tensor_map) {
        ModelConfig cfg;
        read_gguf_str(gguf, "general.architecture", cfg.architecture);
        read_gguf_str(gguf, "general.name", cfg.name);
        read_gguf_str(gguf, "pocket_tts.quantization", cfg.quantization);
        read_gguf_str(gguf, "pocket_tts.language", cfg.language);
        read_gguf_u32(gguf, "pocket_tts.sample_rate", cfg.sample_rate);
        read_gguf_f32(gguf, "pocket_tts.frame_rate", cfg.frame_rate);
        read_gguf_f32(gguf, "pocket_tts.default_temperature", cfg.default_temperature);
        read_gguf_f32(gguf, "pocket_tts.default_eos_threshold", cfg.default_eos_threshold);
        read_gguf_bool(gguf, "pocket_tts.remove_semicolons", cfg.default_remove_semicolons);

        cfg.samples_per_frame = static_cast<int>(
            std::lround(static_cast<double>(cfg.sample_rate) / static_cast<double>(cfg.frame_rate)));

        const ggml_tensor* bos = require_tensor(tensor_map, "flow_lm.bos_emb");
        cfg.latent_dim = static_cast<int>(ggml_nelements(bos));

        const ggml_tensor* input_linear = require_tensor(tensor_map, "flow_lm.input_linear.weight");
        cfg.flow_d_model = static_cast<int>(input_linear->ne[1]);

        const ggml_tensor* embed = require_tensor(tensor_map, "flow_lm.conditioner.embed.weight");
        cfg.flow_conditioner_rank = static_cast<int>(embed->ne[0]);
        cfg.flow_vocab_size = static_cast<int>(embed->ne[1]);
        if (const ggml_tensor* cond_proj = find_tensor(tensor_map, "flow_lm.conditioner.proj.weight")) {
            cfg.flow_conditioner_has_proj = true;
            if (static_cast<int>(cond_proj->ne[0]) != cfg.flow_conditioner_rank ||
                static_cast<int>(cond_proj->ne[1]) != cfg.flow_d_model) {
                throw std::runtime_error("flow_lm.conditioner.proj.weight shape mismatch.");
            }
        } else if (cfg.flow_conditioner_rank != cfg.flow_d_model) {
            throw std::runtime_error(
                "flow_lm.conditioner.embed.weight dim != d_model without conditioner.proj.weight.");
        }

        if (const ggml_tensor* z_proj = find_tensor(tensor_map, "flow_lm.z_proj.weight")) {
            cfg.flow_z_dim = static_cast<int>(z_proj->ne[1]);
        }
        cfg.flow_cond_dim = cfg.flow_z_dim > 0 ? cfg.flow_z_dim : cfg.flow_d_model;

        int flow_layers_count = 0;
        while (find_tensor(
                   tensor_map,
                   "flow_lm.transformer.layers." + std::to_string(flow_layers_count) +
                       ".self_attn.in_proj.weight") != nullptr) {
            ++flow_layers_count;
        }
        if (flow_layers_count == 0) {
            throw std::runtime_error("Model has no Flow LM transformer layers.");
        }
        cfg.flow_num_layers = flow_layers_count;

        const ggml_tensor* layer0_in =
            require_tensor(tensor_map, "flow_lm.transformer.layers.0.self_attn.in_proj.weight");
        const ggml_tensor* layer0_out =
            require_tensor(tensor_map, "flow_lm.transformer.layers.0.self_attn.out_proj.weight");
        const ggml_tensor* layer0_l1 =
            require_tensor(tensor_map, "flow_lm.transformer.layers.0.linear1.weight");
        cfg.flow_ffn_dim = static_cast<int>(layer0_l1->ne[1]);

        // Discover GQA attention geometry directly from tensor shapes + metadata.
        cfg.flow_attn_dim = static_cast<int>(layer0_out->ne[0]);
        const int in_proj_out = static_cast<int>(layer0_in->ne[1]);
        if (in_proj_out <= cfg.flow_attn_dim ||
            ((in_proj_out - cfg.flow_attn_dim) % 2) != 0) {
            throw std::runtime_error("Flow LM in_proj/out_proj dimensions are inconsistent.");
        }
        const int kv_dim = (in_proj_out - cfg.flow_attn_dim) / 2;

        std::uint32_t meta_flow_heads = 0;
        if (read_gguf_u32(gguf, "pocket_tts.flow_lm.num_heads", meta_flow_heads) &&
            meta_flow_heads > 0) {
            cfg.flow_num_heads = static_cast<int>(meta_flow_heads);
        } else {
            cfg.flow_num_heads = (cfg.flow_attn_dim % 64 == 0)
                                     ? (cfg.flow_attn_dim / 64)
                                     : std::max(1, cfg.flow_attn_dim / 32);
        }
        if (cfg.flow_attn_dim % cfg.flow_num_heads != 0) {
            throw std::runtime_error("Flow LM attn_dim is not divisible by num_heads.");
        }
        cfg.flow_head_dim = cfg.flow_attn_dim / cfg.flow_num_heads;
        if (kv_dim % cfg.flow_head_dim != 0) {
            throw std::runtime_error("Flow LM kv_dim is not divisible by head_dim.");
        }
        cfg.flow_kv_heads = kv_dim / cfg.flow_head_dim;
        if (cfg.flow_kv_heads <= 0 || (cfg.flow_num_heads % cfg.flow_kv_heads) != 0) {
            throw std::runtime_error("Flow LM num_heads must be divisible by num_kv_heads.");
        }

        // Discover Flow Net depth, dim, and flow_type.
        const ggml_tensor* cond_embed =
            require_tensor(tensor_map, "flow_lm.flow_net.cond_embed.weight");
        cfg.flow_dim = static_cast<int>(cond_embed->ne[1]);
        int res_count = 0;
        while (find_tensor(
                   tensor_map,
                   "flow_lm.flow_net.res_blocks." + std::to_string(res_count) +
                       ".in_ln.weight") != nullptr) {
            ++res_count;
        }
        if (res_count == 0) {
            throw std::runtime_error("Model has no flow_net residual blocks.");
        }
        cfg.flow_depth = res_count;

        std::string flow_type_str;
        if (read_gguf_str(gguf, "pocket_tts.flow_lm.flow_type", flow_type_str)) {
            cfg.flow_type = parse_flow_type(flow_type_str);
        } else {
            const bool has_t0 =
                find_tensor(tensor_map, "flow_lm.flow_net.time_embed.0.freqs") != nullptr;
            const bool has_t1 =
                find_tensor(tensor_map, "flow_lm.flow_net.time_embed.1.freqs") != nullptr;
            if (has_t0 && has_t1) {
                cfg.flow_type = FlowType::Lsd;
            } else if (has_t0) {
                cfg.flow_type = FlowType::FlowMatching;
            } else {
                cfg.flow_type = FlowType::Drifting;
            }
        }

        cfg.insert_bos_before_voice =
            find_tensor(tensor_map, "flow_lm.bos_before_voice") != nullptr;
        cfg.has_voice_cloning =
            find_tensor(tensor_map, "flow_lm.speaker_proj_weight") != nullptr &&
            find_tensor(tensor_map, "mimi.encoder.model.0.conv.weight") != nullptr;

        // Discover Mimi decoder transformer architecture.
        int dec_layers = 0;
        while (find_tensor(
                   tensor_map,
                   "mimi.decoder_transformer.transformer.layers." +
                       std::to_string(dec_layers) + ".self_attn.in_proj.weight") != nullptr) {
            ++dec_layers;
        }
        if (dec_layers == 0) {
            throw std::runtime_error("Model has no Mimi decoder transformer layers.");
        }
        cfg.mimi_decoder_num_layers = dec_layers;

        const ggml_tensor* dec_l1 = require_tensor(
            tensor_map, "mimi.decoder_transformer.transformer.layers.0.linear1.weight");
        cfg.mimi_decoder_d_model = static_cast<int>(dec_l1->ne[0]);
        cfg.mimi_decoder_ffn_dim = static_cast<int>(dec_l1->ne[1]);

        std::uint32_t meta_dec_heads = 0;
        if (read_gguf_u32(gguf, "pocket_tts.mimi.decoder_num_heads", meta_dec_heads) &&
            meta_dec_heads > 0) {
            cfg.mimi_decoder_num_heads = static_cast<int>(meta_dec_heads);
        } else if (cfg.mimi_decoder_d_model == 128) {
            cfg.mimi_decoder_num_heads = 4;
        } else {
            cfg.mimi_decoder_num_heads = (cfg.mimi_decoder_d_model % 64 == 0)
                                             ? (cfg.mimi_decoder_d_model / 64)
                                             : std::max(1, cfg.mimi_decoder_d_model / 32);
        }
        cfg.mimi_decoder_head_dim = cfg.mimi_decoder_d_model / cfg.mimi_decoder_num_heads;

        std::uint32_t meta_dec_ctx = 0;
        if (read_gguf_u32(gguf, "pocket_tts.mimi.decoder_context", meta_dec_ctx) &&
            meta_dec_ctx > 0) {
            cfg.mimi_decoder_context = static_cast<int>(meta_dec_ctx);
        } else {
            cfg.mimi_decoder_context = cfg.mimi_decoder_d_model == 128 ? 50 : 250;
        }

        const ggml_tensor* upsample_w =
            require_tensor(tensor_map, "mimi.upsample.convtr.convtr.weight");
        cfg.mimi_upsample_kernel = static_cast<int>(upsample_w->ne[0]);
        cfg.mimi_upsample_stride = cfg.mimi_upsample_kernel / 2;

        // Discover Mimi encoder architecture if voice cloning weights exist.
        if (cfg.has_voice_cloning) {
            int enc_layers = 0;
            while (find_tensor(
                       tensor_map,
                       "mimi.encoder_transformer.transformer.layers." +
                           std::to_string(enc_layers) + ".self_attn.in_proj.weight") != nullptr) {
                ++enc_layers;
            }
            cfg.mimi_encoder_num_layers = enc_layers;
            if (enc_layers > 0) {
                const ggml_tensor* enc_l1 = require_tensor(
                    tensor_map, "mimi.encoder_transformer.transformer.layers.0.linear1.weight");
                cfg.mimi_encoder_d_model = static_cast<int>(enc_l1->ne[0]);
                cfg.mimi_encoder_ffn_dim = static_cast<int>(enc_l1->ne[1]);
                std::uint32_t meta_enc_heads = 0;
                if (read_gguf_u32(gguf, "pocket_tts.mimi.encoder_num_heads", meta_enc_heads) &&
                    meta_enc_heads > 0) {
                    cfg.mimi_encoder_num_heads = static_cast<int>(meta_enc_heads);
                } else {
                    cfg.mimi_encoder_num_heads = (cfg.mimi_encoder_d_model % 64 == 0)
                                                     ? (cfg.mimi_encoder_d_model / 64)
                                                     : std::max(1, cfg.mimi_encoder_d_model / 32);
                }
                cfg.mimi_encoder_head_dim =
                    cfg.mimi_encoder_d_model / cfg.mimi_encoder_num_heads;
            }
            const ggml_tensor* ds_w =
                require_tensor(tensor_map, "mimi.downsample.conv.conv.weight");
            cfg.mimi_downsample_kernel = static_cast<int>(ds_w->ne[0]);
            cfg.mimi_downsample_stride = cfg.mimi_downsample_kernel / 2;
            cfg.mimi_downsample_out_dim = static_cast<int>(ds_w->ne[2]);
        }

        if (cfg.quantization == "none") {
            if (ggml_is_quantized(layer0_in->type) || layer0_in->type == GGML_TYPE_F16) {
                cfg.quantization = ggml_type_name(layer0_in->type);
            }
        }

        config = std::move(cfg);
    }

    void stage_all_weights(
        const std::unordered_map<std::string, GgufTensorSource>& tensor_map,
        GgufByteReader& gguf_stream) {
        // Count every staged tensor generously so backend_weights_ctx never runs short.
        const std::size_t total_staged_tensors =
            static_cast<std::size_t>(config.flow_num_layers) * 8U +
            static_cast<std::size_t>(config.flow_depth) * 8U +
            static_cast<std::size_t>(config.mimi_decoder_num_layers) * 10U +
            static_cast<std::size_t>(config.mimi_encoder_num_layers) * 10U +
            128U;

        ggml_init_params ctx_params{};
        ctx_params.mem_size = std::max<std::size_t>(
            2U * 1024U * 1024U,
            total_staged_tensors * (sizeof(ggml_tensor) + 128U));
        ctx_params.no_alloc = true;
        backend_weights_ctx = ggml_init(ctx_params);
        if (backend_weights_ctx == nullptr) {
            throw std::runtime_error("Could not allocate GGML backend weight context.");
        }
        if (compute_backend == ComputeBackend::CPU) {
            cpu_repack_buft = discover_cpu_repack_buft(compute_backend_handle);
            if (cpu_repack_buft != nullptr) {
                backend_repack_ctx = ggml_init(ctx_params);
                if (backend_repack_ctx == nullptr) {
                    throw std::runtime_error("Could not allocate GGML CPU repack context.");
                }
            }
        }

        const int kv_dim = config.flow_kv_heads * config.flow_head_dim;
        const int flow_in_proj_out = config.flow_attn_dim + 2 * kv_dim;

        // 1. Declare Flow LM tensors on backend_weights_ctx.
        flow_input_linear_w = declare_staged_2d(
            tensor_map, "flow_lm.input_linear.weight", config.latent_dim, config.flow_d_model, true);
        flow_out_norm_w = declare_staged_1d_f32(
            tensor_map, "flow_lm.out_norm.weight", config.flow_d_model);
        flow_out_norm_b = declare_staged_1d_f32(
            tensor_map, "flow_lm.out_norm.bias", config.flow_d_model);
        flow_z_proj_w = config.flow_z_dim > 0
            ? declare_staged_2d(
                  tensor_map, "flow_lm.z_proj.weight", config.flow_d_model, config.flow_z_dim, true)
            : nullptr;
        flow_out_eos_w = declare_staged_2d(
            tensor_map, "flow_lm.out_eos.weight", config.flow_cond_dim, 1, true);
        flow_out_eos_b = declare_staged_1d_f32(tensor_map, "flow_lm.out_eos.bias", 1);

        flow_layers.resize(static_cast<std::size_t>(config.flow_num_layers));
        for (int layer = 0; layer < config.flow_num_layers; ++layer) {
            const std::string p =
                "flow_lm.transformer.layers." + std::to_string(layer) + ".";
            auto& dst = flow_layers[static_cast<std::size_t>(layer)];
            dst.norm1_w = declare_staged_1d_f32(tensor_map, p + "norm1.weight", config.flow_d_model);
            dst.norm1_b = declare_staged_1d_f32(tensor_map, p + "norm1.bias", config.flow_d_model);
            dst.norm2_w = declare_staged_1d_f32(tensor_map, p + "norm2.weight", config.flow_d_model);
            dst.norm2_b = declare_staged_1d_f32(tensor_map, p + "norm2.bias", config.flow_d_model);
            dst.in_proj = declare_staged_2d(
                tensor_map, p + "self_attn.in_proj.weight", config.flow_d_model, flow_in_proj_out);
            dst.out_proj = declare_staged_2d(
                tensor_map, p + "self_attn.out_proj.weight", config.flow_attn_dim, config.flow_d_model);
            dst.linear1 = declare_staged_2d(
                tensor_map, p + "linear1.weight", config.flow_d_model, config.flow_ffn_dim);
            dst.linear2 = declare_staged_2d(
                tensor_map, p + "linear2.weight", config.flow_ffn_dim, config.flow_d_model);
        }

        // 2. Declare Flow Net tensors on backend_weights_ctx.
        const bool flow_net_force_f32 = (compute_backend != ComputeBackend::CPU);
        flow_net = FlowNetWeights{};
        flow_net.cond_embed_w = declare_staged_2d(
            tensor_map, "flow_lm.flow_net.cond_embed.weight", config.flow_cond_dim, config.flow_dim,
            flow_net_force_f32);
        flow_net.cond_embed_b = declare_staged_1d_f32(
            tensor_map, "flow_lm.flow_net.cond_embed.bias", config.flow_dim);
        flow_net.input_proj_w = declare_staged_2d(
            tensor_map, "flow_lm.flow_net.input_proj.weight", config.latent_dim, config.flow_dim, true);
        flow_net.input_proj_b = declare_staged_1d_f32(
            tensor_map, "flow_lm.flow_net.input_proj.bias", config.flow_dim);
        flow_net.res_blocks.resize(static_cast<std::size_t>(config.flow_depth));
        for (int b = 0; b < config.flow_depth; ++b) {
            const std::string p = "flow_lm.flow_net.res_blocks." + std::to_string(b) + ".";
            auto& rb = flow_net.res_blocks[static_cast<std::size_t>(b)];
            rb.ada_w = declare_staged_2d(
                tensor_map, p + "adaLN_modulation.1.weight", config.flow_dim, config.flow_dim * 3,
                flow_net_force_f32);
            rb.ada_b = declare_staged_1d_f32(
                tensor_map, p + "adaLN_modulation.1.bias", config.flow_dim * 3);
            rb.in_ln_w = declare_staged_1d_f32(tensor_map, p + "in_ln.weight", config.flow_dim);
            rb.in_ln_b = declare_staged_1d_f32(tensor_map, p + "in_ln.bias", config.flow_dim);
            rb.mlp0_w = declare_staged_2d(
                tensor_map, p + "mlp.0.weight", config.flow_dim, config.flow_dim, flow_net_force_f32);
            rb.mlp0_b = declare_staged_1d_f32(tensor_map, p + "mlp.0.bias", config.flow_dim);
            rb.mlp2_w = declare_staged_2d(
                tensor_map, p + "mlp.2.weight", config.flow_dim, config.flow_dim, flow_net_force_f32);
            rb.mlp2_b = declare_staged_1d_f32(tensor_map, p + "mlp.2.bias", config.flow_dim);
        }
        flow_net.final_ada_w = declare_staged_2d(
            tensor_map, "flow_lm.flow_net.final_layer.adaLN_modulation.1.weight",
            config.flow_dim, config.flow_dim * 2, flow_net_force_f32);
        flow_net.final_ada_b = declare_staged_1d_f32(
            tensor_map, "flow_lm.flow_net.final_layer.adaLN_modulation.1.bias", config.flow_dim * 2);
        flow_net.final_linear_w = declare_staged_2d(
            tensor_map, "flow_lm.flow_net.final_layer.linear.weight",
            config.flow_dim, config.latent_dim, true);
        flow_net.final_linear_b = declare_staged_1d_f32(
            tensor_map, "flow_lm.flow_net.final_layer.linear.bias", config.latent_dim);

        // 3. Declare Mimi Decoder Transformer + SEANet Decoder tensors.
        mimi_decoder_layers.resize(static_cast<std::size_t>(config.mimi_decoder_num_layers));
        for (int layer = 0; layer < config.mimi_decoder_num_layers; ++layer) {
            const std::string p =
                "mimi.decoder_transformer.transformer.layers." + std::to_string(layer) + ".";
            auto& dst = mimi_decoder_layers[static_cast<std::size_t>(layer)];
            dst.norm1_w = declare_staged_1d_f32(tensor_map, p + "norm1.weight", config.mimi_decoder_d_model);
            dst.norm1_b = declare_staged_1d_f32(tensor_map, p + "norm1.bias", config.mimi_decoder_d_model);
            dst.norm2_w = declare_staged_1d_f32(tensor_map, p + "norm2.weight", config.mimi_decoder_d_model);
            dst.norm2_b = declare_staged_1d_f32(tensor_map, p + "norm2.bias", config.mimi_decoder_d_model);
            dst.layer_scale_1 = declare_staged_1d_f32(
                tensor_map, p + "layer_scale_1.scale", config.mimi_decoder_d_model);
            dst.layer_scale_2 = declare_staged_1d_f32(
                tensor_map, p + "layer_scale_2.scale", config.mimi_decoder_d_model);
            dst.in_proj = declare_staged_2d(
                tensor_map, p + "self_attn.in_proj.weight",
                config.mimi_decoder_d_model, config.mimi_decoder_d_model * 3);
            dst.out_proj = declare_staged_2d(
                tensor_map, p + "self_attn.out_proj.weight",
                config.mimi_decoder_d_model, config.mimi_decoder_d_model);
            dst.linear1 = declare_staged_2d(
                tensor_map, p + "linear1.weight",
                config.mimi_decoder_d_model, config.mimi_decoder_ffn_dim);
            dst.linear2 = declare_staged_2d(
                tensor_map, p + "linear2.weight",
                config.mimi_decoder_ffn_dim, config.mimi_decoder_d_model);
        }

        mimi_dec_conv0 = declare_conv1d(
            tensor_map, "mimi.decoder.model.0.conv.weight", "mimi.decoder.model.0.conv.bias", 1);
        mimi_dec_convtr0 = declare_convtranspose(
            tensor_map, "mimi.decoder.model.2.convtr.weight", "mimi.decoder.model.2.convtr.bias");
        mimi_dec_res0_0 = declare_conv1d(
            tensor_map, "mimi.decoder.model.3.block.1.conv.weight", "mimi.decoder.model.3.block.1.conv.bias", 1);
        mimi_dec_res0_1 = declare_conv1d(
            tensor_map, "mimi.decoder.model.3.block.3.conv.weight", "mimi.decoder.model.3.block.3.conv.bias", 1);
        mimi_dec_convtr1 = declare_convtranspose(
            tensor_map, "mimi.decoder.model.5.convtr.weight", "mimi.decoder.model.5.convtr.bias");
        mimi_dec_res1_0 = declare_conv1d(
            tensor_map, "mimi.decoder.model.6.block.1.conv.weight", "mimi.decoder.model.6.block.1.conv.bias", 1);
        mimi_dec_res1_1 = declare_conv1d(
            tensor_map, "mimi.decoder.model.6.block.3.conv.weight", "mimi.decoder.model.6.block.3.conv.bias", 1);
        mimi_dec_convtr2 = declare_convtranspose(
            tensor_map, "mimi.decoder.model.8.convtr.weight", "mimi.decoder.model.8.convtr.bias");
        mimi_dec_res2_0 = declare_conv1d(
            tensor_map, "mimi.decoder.model.9.block.1.conv.weight", "mimi.decoder.model.9.block.1.conv.bias", 1);
        mimi_dec_res2_1 = declare_conv1d(
            tensor_map, "mimi.decoder.model.9.block.3.conv.weight", "mimi.decoder.model.9.block.3.conv.bias", 1);
        mimi_dec_conv_final = declare_conv1d(
            tensor_map, "mimi.decoder.model.11.conv.weight", "mimi.decoder.model.11.conv.bias", 1);

        // 4. Declare Mimi Encoder tensors when voice cloning is available.
        if (config.has_voice_cloning) {
            if (config.mimi_encoder_num_layers > 0) {
                mimi_encoder_layers.resize(static_cast<std::size_t>(config.mimi_encoder_num_layers));
                for (int layer = 0; layer < config.mimi_encoder_num_layers; ++layer) {
                    const std::string p =
                        "mimi.encoder_transformer.transformer.layers." + std::to_string(layer) + ".";
                    auto& dst = mimi_encoder_layers[static_cast<std::size_t>(layer)];
                    dst.norm1_w = declare_staged_1d_f32(
                        tensor_map, p + "norm1.weight", config.mimi_encoder_d_model);
                    dst.norm1_b = declare_staged_1d_f32(
                        tensor_map, p + "norm1.bias", config.mimi_encoder_d_model);
                    dst.norm2_w = declare_staged_1d_f32(
                        tensor_map, p + "norm2.weight", config.mimi_encoder_d_model);
                    dst.norm2_b = declare_staged_1d_f32(
                        tensor_map, p + "norm2.bias", config.mimi_encoder_d_model);
                    dst.layer_scale_1 = declare_staged_1d_f32(
                        tensor_map, p + "layer_scale_1.scale", config.mimi_encoder_d_model);
                    dst.layer_scale_2 = declare_staged_1d_f32(
                        tensor_map, p + "layer_scale_2.scale", config.mimi_encoder_d_model);
                    dst.in_proj = declare_staged_2d(
                        tensor_map, p + "self_attn.in_proj.weight",
                        config.mimi_encoder_d_model, config.mimi_encoder_d_model * 3);
                    dst.out_proj = declare_staged_2d(
                        tensor_map, p + "self_attn.out_proj.weight",
                        config.mimi_encoder_d_model, config.mimi_encoder_d_model);
                    dst.linear1 = declare_staged_2d(
                        tensor_map, p + "linear1.weight",
                        config.mimi_encoder_d_model, config.mimi_encoder_ffn_dim);
                    dst.linear2 = declare_staged_2d(
                        tensor_map, p + "linear2.weight",
                        config.mimi_encoder_ffn_dim, config.mimi_encoder_d_model);
                }
            }
            mimi_enc_conv0 = declare_conv1d(
                tensor_map, "mimi.encoder.model.0.conv.weight", "mimi.encoder.model.0.conv.bias", 1);
            mimi_enc_res0_0 = declare_conv1d(
                tensor_map, "mimi.encoder.model.1.block.1.conv.weight", "mimi.encoder.model.1.block.1.conv.bias", 1);
            mimi_enc_res0_1 = declare_conv1d(
                tensor_map, "mimi.encoder.model.1.block.3.conv.weight", "mimi.encoder.model.1.block.3.conv.bias", 1);
            mimi_enc_conv3 = declare_conv1d(
                tensor_map, "mimi.encoder.model.3.conv.weight", "mimi.encoder.model.3.conv.bias", 0);
            mimi_enc_res1_0 = declare_conv1d(
                tensor_map, "mimi.encoder.model.4.block.1.conv.weight", "mimi.encoder.model.4.block.1.conv.bias", 1);
            mimi_enc_res1_1 = declare_conv1d(
                tensor_map, "mimi.encoder.model.4.block.3.conv.weight", "mimi.encoder.model.4.block.3.conv.bias", 1);
            mimi_enc_conv6 = declare_conv1d(
                tensor_map, "mimi.encoder.model.6.conv.weight", "mimi.encoder.model.6.conv.bias", 0);
            mimi_enc_res2_0 = declare_conv1d(
                tensor_map, "mimi.encoder.model.7.block.1.conv.weight", "mimi.encoder.model.7.block.1.conv.bias", 1);
            mimi_enc_res2_1 = declare_conv1d(
                tensor_map, "mimi.encoder.model.7.block.3.conv.weight", "mimi.encoder.model.7.block.3.conv.bias", 1);
            mimi_enc_conv9 = declare_conv1d(
                tensor_map, "mimi.encoder.model.9.conv.weight", "mimi.encoder.model.9.conv.bias", 0);
            mimi_enc_conv11 = declare_conv1d(
                tensor_map, "mimi.encoder.model.11.conv.weight", "mimi.encoder.model.11.conv.bias", 1);
            mimi_enc_downsample = declare_conv1d(
                tensor_map, "mimi.downsample.conv.conv.weight", "", config.mimi_downsample_stride, true);
        }

        // Single contiguous backend allocation for all model weights (+ optional
        // CPU_REPACK buffer for SIMD-repacked quantized 2D matrices).
        backend_weights_buffer =
            ggml_backend_alloc_ctx_tensors(backend_weights_ctx, compute_backend_handle);
        if (backend_weights_buffer == nullptr) {
            throw std::runtime_error(
                "Could not allocate model weights on the selected GGML backend.");
        }
        if (backend_repack_ctx != nullptr && ggml_get_first_tensor(backend_repack_ctx) != nullptr) {
            backend_repack_buffer =
                ggml_backend_alloc_ctx_tensors_from_buft(backend_repack_ctx, cpu_repack_buft);
            if (backend_repack_buffer == nullptr) {
                throw std::runtime_error(
                    "Could not allocate CPU_REPACK quantized weight buffer.");
            }
            for (ggml_tensor* t = ggml_get_first_tensor(backend_repack_ctx);
                 t != nullptr;
                 t = ggml_get_next_tensor(backend_repack_ctx, t)) {
                if (t->extra == nullptr) {
                    throw std::runtime_error(
                        "GGML CPU_REPACK did not provide kernel traits for staged tensor.");
                }
            }
        } else if (backend_repack_ctx != nullptr) {
            ggml_free(backend_repack_ctx);
            backend_repack_ctx = nullptr;
        }

        // Stream every tensor one-by-one from the GGUF file using a single
        // reusable scratch buffer (avoids duplicating the entire GGUF in RAM).
        std::vector<std::uint8_t> raw_buf;
        upload_tensor(tensor_map, "flow_lm.input_linear.weight", flow_input_linear_w, gguf_stream, raw_buf);
        upload_tensor(tensor_map, "flow_lm.out_norm.weight", flow_out_norm_w, gguf_stream, raw_buf);
        upload_tensor(tensor_map, "flow_lm.out_norm.bias", flow_out_norm_b, gguf_stream, raw_buf);
        if (flow_z_proj_w != nullptr) {
            upload_tensor(tensor_map, "flow_lm.z_proj.weight", flow_z_proj_w, gguf_stream, raw_buf);
        }
        upload_tensor(tensor_map, "flow_lm.out_eos.weight", flow_out_eos_w, gguf_stream, raw_buf);
        upload_tensor(tensor_map, "flow_lm.out_eos.bias", flow_out_eos_b, gguf_stream, raw_buf);

        for (int layer = 0; layer < config.flow_num_layers; ++layer) {
            const std::string p = "flow_lm.transformer.layers." + std::to_string(layer) + ".";
            const auto& dst = flow_layers[static_cast<std::size_t>(layer)];
            upload_tensor(tensor_map, p + "norm1.weight", dst.norm1_w, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "norm1.bias", dst.norm1_b, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "norm2.weight", dst.norm2_w, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "norm2.bias", dst.norm2_b, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "self_attn.in_proj.weight", dst.in_proj, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "self_attn.out_proj.weight", dst.out_proj, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "linear1.weight", dst.linear1, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "linear2.weight", dst.linear2, gguf_stream, raw_buf);
        }

        upload_tensor(tensor_map, "flow_lm.flow_net.cond_embed.weight", flow_net.cond_embed_w, gguf_stream, raw_buf);
        upload_tensor(tensor_map, "flow_lm.flow_net.cond_embed.bias", flow_net.cond_embed_b, gguf_stream, raw_buf);
        upload_tensor(tensor_map, "flow_lm.flow_net.input_proj.weight", flow_net.input_proj_w, gguf_stream, raw_buf);
        upload_tensor(tensor_map, "flow_lm.flow_net.input_proj.bias", flow_net.input_proj_b, gguf_stream, raw_buf);
        for (int b = 0; b < config.flow_depth; ++b) {
            const std::string p = "flow_lm.flow_net.res_blocks." + std::to_string(b) + ".";
            const auto& rb = flow_net.res_blocks[static_cast<std::size_t>(b)];
            upload_tensor(tensor_map, p + "adaLN_modulation.1.weight", rb.ada_w, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "adaLN_modulation.1.bias", rb.ada_b, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "in_ln.weight", rb.in_ln_w, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "in_ln.bias", rb.in_ln_b, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "mlp.0.weight", rb.mlp0_w, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "mlp.0.bias", rb.mlp0_b, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "mlp.2.weight", rb.mlp2_w, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "mlp.2.bias", rb.mlp2_b, gguf_stream, raw_buf);
        }
        upload_tensor(
            tensor_map, "flow_lm.flow_net.final_layer.adaLN_modulation.1.weight",
            flow_net.final_ada_w, gguf_stream, raw_buf);
        upload_tensor(
            tensor_map, "flow_lm.flow_net.final_layer.adaLN_modulation.1.bias",
            flow_net.final_ada_b, gguf_stream, raw_buf);
        upload_tensor(
            tensor_map, "flow_lm.flow_net.final_layer.linear.weight",
            flow_net.final_linear_w, gguf_stream, raw_buf);
        upload_tensor(
            tensor_map, "flow_lm.flow_net.final_layer.linear.bias",
            flow_net.final_linear_b, gguf_stream, raw_buf);

        for (int layer = 0; layer < config.mimi_decoder_num_layers; ++layer) {
            const std::string p =
                "mimi.decoder_transformer.transformer.layers." + std::to_string(layer) + ".";
            const auto& dst = mimi_decoder_layers[static_cast<std::size_t>(layer)];
            upload_tensor(tensor_map, p + "norm1.weight", dst.norm1_w, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "norm1.bias", dst.norm1_b, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "norm2.weight", dst.norm2_w, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "norm2.bias", dst.norm2_b, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "layer_scale_1.scale", dst.layer_scale_1, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "layer_scale_2.scale", dst.layer_scale_2, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "self_attn.in_proj.weight", dst.in_proj, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "self_attn.out_proj.weight", dst.out_proj, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "linear1.weight", dst.linear1, gguf_stream, raw_buf);
            upload_tensor(tensor_map, p + "linear2.weight", dst.linear2, gguf_stream, raw_buf);
        }

        upload_conv1d(tensor_map, "mimi.decoder.model.0.conv.weight", "mimi.decoder.model.0.conv.bias", mimi_dec_conv0, gguf_stream, raw_buf);
        upload_convtranspose(tensor_map, "mimi.decoder.model.2.convtr.weight", "mimi.decoder.model.2.convtr.bias", mimi_dec_convtr0, gguf_stream, raw_buf);
        upload_conv1d(tensor_map, "mimi.decoder.model.3.block.1.conv.weight", "mimi.decoder.model.3.block.1.conv.bias", mimi_dec_res0_0, gguf_stream, raw_buf);
        upload_conv1d(tensor_map, "mimi.decoder.model.3.block.3.conv.weight", "mimi.decoder.model.3.block.3.conv.bias", mimi_dec_res0_1, gguf_stream, raw_buf);
        upload_convtranspose(tensor_map, "mimi.decoder.model.5.convtr.weight", "mimi.decoder.model.5.convtr.bias", mimi_dec_convtr1, gguf_stream, raw_buf);
        upload_conv1d(tensor_map, "mimi.decoder.model.6.block.1.conv.weight", "mimi.decoder.model.6.block.1.conv.bias", mimi_dec_res1_0, gguf_stream, raw_buf);
        upload_conv1d(tensor_map, "mimi.decoder.model.6.block.3.conv.weight", "mimi.decoder.model.6.block.3.conv.bias", mimi_dec_res1_1, gguf_stream, raw_buf);
        upload_convtranspose(tensor_map, "mimi.decoder.model.8.convtr.weight", "mimi.decoder.model.8.convtr.bias", mimi_dec_convtr2, gguf_stream, raw_buf);
        upload_conv1d(tensor_map, "mimi.decoder.model.9.block.1.conv.weight", "mimi.decoder.model.9.block.1.conv.bias", mimi_dec_res2_0, gguf_stream, raw_buf);
        upload_conv1d(tensor_map, "mimi.decoder.model.9.block.3.conv.weight", "mimi.decoder.model.9.block.3.conv.bias", mimi_dec_res2_1, gguf_stream, raw_buf);
        upload_conv1d(tensor_map, "mimi.decoder.model.11.conv.weight", "mimi.decoder.model.11.conv.bias", mimi_dec_conv_final, gguf_stream, raw_buf);

        if (config.has_voice_cloning) {
            for (int layer = 0; layer < static_cast<int>(mimi_encoder_layers.size()); ++layer) {
                const std::string p =
                    "mimi.encoder_transformer.transformer.layers." + std::to_string(layer) + ".";
                const auto& dst = mimi_encoder_layers[static_cast<std::size_t>(layer)];
                upload_tensor(tensor_map, p + "norm1.weight", dst.norm1_w, gguf_stream, raw_buf);
                upload_tensor(tensor_map, p + "norm1.bias", dst.norm1_b, gguf_stream, raw_buf);
                upload_tensor(tensor_map, p + "norm2.weight", dst.norm2_w, gguf_stream, raw_buf);
                upload_tensor(tensor_map, p + "norm2.bias", dst.norm2_b, gguf_stream, raw_buf);
                upload_tensor(tensor_map, p + "layer_scale_1.scale", dst.layer_scale_1, gguf_stream, raw_buf);
                upload_tensor(tensor_map, p + "layer_scale_2.scale", dst.layer_scale_2, gguf_stream, raw_buf);
                upload_tensor(tensor_map, p + "self_attn.in_proj.weight", dst.in_proj, gguf_stream, raw_buf);
                upload_tensor(tensor_map, p + "self_attn.out_proj.weight", dst.out_proj, gguf_stream, raw_buf);
                upload_tensor(tensor_map, p + "linear1.weight", dst.linear1, gguf_stream, raw_buf);
                upload_tensor(tensor_map, p + "linear2.weight", dst.linear2, gguf_stream, raw_buf);
            }
            upload_conv1d(tensor_map, "mimi.encoder.model.0.conv.weight", "mimi.encoder.model.0.conv.bias", mimi_enc_conv0, gguf_stream, raw_buf);
            upload_conv1d(tensor_map, "mimi.encoder.model.1.block.1.conv.weight", "mimi.encoder.model.1.block.1.conv.bias", mimi_enc_res0_0, gguf_stream, raw_buf);
            upload_conv1d(tensor_map, "mimi.encoder.model.1.block.3.conv.weight", "mimi.encoder.model.1.block.3.conv.bias", mimi_enc_res0_1, gguf_stream, raw_buf);
            upload_conv1d(tensor_map, "mimi.encoder.model.3.conv.weight", "mimi.encoder.model.3.conv.bias", mimi_enc_conv3, gguf_stream, raw_buf);
            upload_conv1d(tensor_map, "mimi.encoder.model.4.block.1.conv.weight", "mimi.encoder.model.4.block.1.conv.bias", mimi_enc_res1_0, gguf_stream, raw_buf);
            upload_conv1d(tensor_map, "mimi.encoder.model.4.block.3.conv.weight", "mimi.encoder.model.4.block.3.conv.bias", mimi_enc_res1_1, gguf_stream, raw_buf);
            upload_conv1d(tensor_map, "mimi.encoder.model.6.conv.weight", "mimi.encoder.model.6.conv.bias", mimi_enc_conv6, gguf_stream, raw_buf);
            upload_conv1d(tensor_map, "mimi.encoder.model.7.block.1.conv.weight", "mimi.encoder.model.7.block.1.conv.bias", mimi_enc_res2_0, gguf_stream, raw_buf);
            upload_conv1d(tensor_map, "mimi.encoder.model.7.block.3.conv.weight", "mimi.encoder.model.7.block.3.conv.bias", mimi_enc_res2_1, gguf_stream, raw_buf);
            upload_conv1d(tensor_map, "mimi.encoder.model.9.conv.weight", "mimi.encoder.model.9.conv.bias", mimi_enc_conv9, gguf_stream, raw_buf);
            upload_conv1d(tensor_map, "mimi.encoder.model.11.conv.weight", "mimi.encoder.model.11.conv.bias", mimi_enc_conv11, gguf_stream, raw_buf);
            upload_conv1d(tensor_map, "mimi.downsample.conv.conv.weight", "", mimi_enc_downsample, gguf_stream, raw_buf);
            flow_speaker_proj_w = read_tensor_f32(tensor_map, "flow_lm.speaker_proj_weight", gguf_stream, raw_buf);
        }

        // Small CPU-only arrays (embeddings, scalars, timestep MLP, quantizer/upsample).
        flow_bos_emb = read_tensor_f32(tensor_map, "flow_lm.bos_emb", gguf_stream, raw_buf);
        if (config.insert_bos_before_voice) {
            flow_bos_before_voice = read_tensor_f32(tensor_map, "flow_lm.bos_before_voice", gguf_stream, raw_buf);
        } else {
            flow_bos_before_voice.clear();
        }
        flow_emb_mean = read_tensor_f32(tensor_map, "flow_lm.emb_mean", gguf_stream, raw_buf);
        flow_emb_std = read_tensor_f32(tensor_map, "flow_lm.emb_std", gguf_stream, raw_buf);
        flow_conditioner_embed = read_tensor_f32(tensor_map, "flow_lm.conditioner.embed.weight", gguf_stream, raw_buf);
        if (config.flow_conditioner_has_proj) {
            flow_conditioner_proj_w = read_tensor_f32(tensor_map, "flow_lm.conditioner.proj.weight", gguf_stream, raw_buf);
        } else {
            flow_conditioner_proj_w.clear();
        }

        const int num_time_conds =
            config.flow_type == FlowType::Lsd
                ? 2
                : (config.flow_type == FlowType::FlowMatching ? 1 : 0);
        flow_net.time_embeds.resize(static_cast<std::size_t>(num_time_conds));
        for (int ti = 0; ti < num_time_conds; ++ti) {
            const std::string p =
                "flow_lm.flow_net.time_embed." + std::to_string(ti) + ".";
            auto& te = flow_net.time_embeds[static_cast<std::size_t>(ti)];
            te.freqs = read_tensor_f32(tensor_map, p + "freqs", gguf_stream, raw_buf);
            te.freq_dim = static_cast<int>(te.freqs.size()) * 2;
            te.mlp0_w = read_tensor_f32(tensor_map, p + "mlp.0.weight", gguf_stream, raw_buf);
            te.mlp0_b = read_tensor_f32(tensor_map, p + "mlp.0.bias", gguf_stream, raw_buf);
            te.mlp2_w = read_tensor_f32(tensor_map, p + "mlp.2.weight", gguf_stream, raw_buf);
            te.mlp2_b = read_tensor_f32(tensor_map, p + "mlp.2.bias", gguf_stream, raw_buf);
            te.norm_alpha = read_tensor_f32(tensor_map, p + "mlp.3.alpha", gguf_stream, raw_buf);
        }

        mimi_quantizer_w = read_tensor_f32(tensor_map, "mimi.quantizer.output_proj.weight", gguf_stream, raw_buf);
        {
            const ggml_tensor* up_meta = require_tensor(tensor_map, "mimi.upsample.convtr.convtr.weight");
            const std::vector<float> up_f32 = read_tensor_f32(
                tensor_map, "mimi.upsample.convtr.convtr.weight", gguf_stream, raw_buf);
            mimi_upsample_w = pack_depthwise_convtranspose_weight_f32(
                up_f32.data(),
                static_cast<int>(up_meta->ne[0]),
                static_cast<int>(up_meta->ne[2]));
        }
    }

    void init_compute_backend(ComputeBackend requested_backend) {
        switch (requested_backend) {
        case ComputeBackend::CPU:
            compute_backend_handle = ggml_backend_cpu_init();
            break;
        case ComputeBackend::CUDA:
#ifdef POCKET_TTS_GGML_CUDA
            if (!cuda_tf32_override_is_disabled()) {
                throw std::runtime_error(
                    "CUDA inference requires NVIDIA_TF32_OVERRIDE=0 before process startup.");
            }
            if (ggml_backend_cuda_get_device_count() < 1) {
                throw std::runtime_error("GGML CUDA backend has no available device.");
            }
            compute_backend_handle = ggml_backend_cuda_init(0);
#else
            throw std::runtime_error("This build does not include GGML CUDA support.");
#endif
            break;
        case ComputeBackend::Metal:
#ifdef POCKET_TTS_GGML_METAL
            compute_backend_handle = ggml_backend_metal_init();
#else
            throw std::runtime_error("This build does not include GGML Metal support.");
#endif
            break;
        case ComputeBackend::Vulkan:
#ifdef POCKET_TTS_GGML_VULKAN
            if (ggml_backend_vk_get_device_count() < 1) {
                throw std::runtime_error("GGML Vulkan backend has no available device.");
            }
            compute_backend_handle = ggml_backend_vk_init(0);
#else
            throw std::runtime_error("This build does not include GGML Vulkan support.");
#endif
            break;
        default:
            throw std::invalid_argument("Unknown GGML compute backend.");
        }
        if (compute_backend_handle == nullptr) {
            throw std::runtime_error("Could not initialize the requested GGML compute backend.");
        }
        compute_backend = requested_backend;
    }

    void populate_from_gguf(
        const gguf_context* temp_gguf,
        ggml_context* temp_tensors,
        GgufByteReader& reader,
        std::uint64_t total_size) {
        const std::uint64_t data_offset =
            static_cast<std::uint64_t>(gguf_get_data_offset(temp_gguf));
        if (data_offset > total_size) {
            throw std::runtime_error("GGUF data offset exceeds container size.");
        }

        std::unordered_map<std::string, GgufTensorSource> tensor_map;
        const std::int64_t count = gguf_get_n_tensors(temp_gguf);
        if (count <= 0) {
            throw std::runtime_error("GGUF model contains no tensors.");
        }
        tensor_map.reserve(static_cast<std::size_t>(count));
        for (std::int64_t i = 0; i < count; ++i) {
            const char* name = gguf_get_tensor_name(temp_gguf, i);
            if (name == nullptr) {
                throw std::runtime_error("GGUF contains a tensor with a null name.");
            }
            auto* value = ggml_get_tensor(temp_tensors, name);
            if (value == nullptr) {
                throw std::runtime_error(
                    "GGUF tensor context is missing tensor: " + std::string(name));
            }
            const std::size_t nbytes = gguf_get_tensor_size(temp_gguf, i);
            if (nbytes != ggml_nbytes(value)) {
                throw std::runtime_error(
                    "GGUF tensor byte size mismatch for: " + std::string(name));
            }
            const std::uint64_t rel_offset =
                static_cast<std::uint64_t>(gguf_get_tensor_offset(temp_gguf, i));
            if (rel_offset > total_size - data_offset ||
                nbytes > total_size - data_offset - rel_offset) {
                throw std::runtime_error(
                    "GGUF tensor byte range exceeds container size for: " +
                    std::string(name));
            }
            GgufTensorSource src;
            src.meta = value;
            src.file_offset = data_offset + rel_offset;
            src.nbytes = nbytes;
            tensor_map.emplace(name, src);
        }

        model_fingerprint = stable_model_fingerprint(tensor_map, reader);
        discover_model_config(temp_gguf, tensor_map);
        stage_all_weights(tensor_map, reader);
    }

    void load_model(
        const std::filesystem::path& gguf_path,
        const std::filesystem::path& tokenizer_path,
        ComputeBackend requested_backend) {
        const auto started = std::chrono::steady_clock::now();
        release();

        gguf_context* temp_gguf = nullptr;
        ggml_context* temp_tensors = nullptr;
        auto cleanup_raw = [&]() noexcept {
            if (temp_tensors != nullptr) {
                ggml_free(temp_tensors);
                temp_tensors = nullptr;
            }
            if (temp_gguf != nullptr) {
                gguf_free(temp_gguf);
                temp_gguf = nullptr;
            }
        };

        try {
            init_compute_backend(requested_backend);

            std::error_code size_ec;
            const std::uint64_t file_size =
                std::filesystem::file_size(gguf_path, size_ec);
            if (size_ec || file_size < 24U) {
                throw std::runtime_error("Could not load GGUF model file.");
            }

            // Open GGUF metadata-only (no_alloc = true) and stream tensor payloads
            // directly into backend_weights_buffer to cut peak RSS nearly in half.
            gguf_init_params params{};
            params.no_alloc = true;
            params.ctx = &temp_tensors;
            temp_gguf = gguf_init_from_file(gguf_path.string().c_str(), params);
            if (temp_gguf == nullptr || temp_tensors == nullptr) {
                throw std::runtime_error("Could not load GGUF model file.");
            }

            std::ifstream gguf_stream(gguf_path, std::ios::binary);
            if (!gguf_stream) {
                throw std::runtime_error("Could not open GGUF model file for streaming.");
            }
            GgufByteReader reader(gguf_stream);
            populate_from_gguf(temp_gguf, temp_tensors, reader, file_size);
            gguf_stream.close();
            cleanup_raw();

            tokenizer.load(tokenizer_path);

            model_loaded = true;
            model_load_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();
        } catch (...) {
            cleanup_raw();
            release();
            throw;
        }
    }

    void load_model_from_memory(
        std::span<const std::uint8_t> gguf_bytes,
        std::span<const std::uint8_t> tokenizer_bytes,
        ComputeBackend requested_backend) {
        const auto started = std::chrono::steady_clock::now();
        release();

        if (gguf_bytes.size() < 24U) {
            throw std::runtime_error("GGUF memory buffer is empty or truncated.");
        }
        if (tokenizer_bytes.empty()) {
            throw std::runtime_error("Tokenizer memory buffer is empty.");
        }

        gguf_context* temp_gguf = nullptr;
        ggml_context* temp_tensors = nullptr;
        auto cleanup_raw = [&]() noexcept {
            if (temp_tensors != nullptr) {
                ggml_free(temp_tensors);
                temp_tensors = nullptr;
            }
            if (temp_gguf != nullptr) {
                gguf_free(temp_gguf);
                temp_gguf = nullptr;
            }
        };

        try {
            init_compute_backend(requested_backend);

            gguf_init_params params{};
            params.no_alloc = true;
            params.ctx = &temp_tensors;
            temp_gguf = gguf_init_from_buffer(
                gguf_bytes.data(), gguf_bytes.size(), params);
            if (temp_gguf == nullptr || temp_tensors == nullptr) {
                throw std::runtime_error("Could not parse GGUF model from memory buffer.");
            }

            GgufByteReader reader(gguf_bytes);
            populate_from_gguf(
                temp_gguf,
                temp_tensors,
                reader,
                static_cast<std::uint64_t>(gguf_bytes.size()));
            cleanup_raw();

            tokenizer.load_from_memory(tokenizer_bytes);

            model_loaded = true;
            model_load_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();
        } catch (...) {
            cleanup_raw();
            release();
            throw;
        }
    }

    // =========================================================================
    // Session Runtime Allocation & Voice Cache Upload
    // =========================================================================

    void upload_voice_prefix(SessionRuntimeState& rt, const VoiceState& voice) const {
        const int offset = static_cast<int>(voice.implementation_->offset);
        const int kv_heads = config.flow_kv_heads;
        const int head_dim = config.flow_head_dim;

        // Flow LM never mutates KV positions [0 .. voice_offset - 1]. When the
        // same VoiceState is already resident in flow_kv_buffer, rewinding the
        // cursor to `offset` is O(1) with zero memcpy and zero 60 MB memset!
        if (rt.flow_kv_buffer != nullptr &&
            rt.loaded_voice_offset == voice.implementation_->offset &&
            !voice.implementation_->state_fingerprint.empty() &&
            rt.loaded_voice_fingerprint == voice.implementation_->state_fingerprint &&
            rt.flow_cache_capacity >= std::max(1, offset + 1)) {
            rt.flow_offset = voice.implementation_->offset;
            return;
        }

        rt.ensure_flow_capacity(
            std::max(1, offset + 1), config.flow_num_layers, kv_heads, head_dim);

        if (offset > 0) {
            rt.k_head_buf.resize(static_cast<std::size_t>(offset) * head_dim);
            rt.v_dim_buf.resize(static_cast<std::size_t>(offset));
            for (int layer = 0; layer < config.flow_num_layers; ++layer) {
                const auto& src_k = voice.implementation_->cache_k[static_cast<std::size_t>(layer)];
                const auto& src_v = voice.implementation_->cache_v[static_cast<std::size_t>(layer)];
                ggml_tensor* dst_k = rt.flow_kv_k[static_cast<std::size_t>(layer)];
                ggml_tensor* dst_v = rt.flow_kv_v[static_cast<std::size_t>(layer)];

                for (int h = 0; h < kv_heads; ++h) {
                    for (int t = 0; t < offset; ++t) {
                        std::memcpy(
                            rt.k_head_buf.data() + static_cast<std::size_t>(t) * head_dim,
                            src_k.data() +
                                (static_cast<std::size_t>(t) * kv_heads + h) * head_dim,
                            static_cast<std::size_t>(head_dim) * sizeof(float));
                    }
                    ggml_backend_tensor_set(
                        dst_k,
                        rt.k_head_buf.data(),
                        static_cast<std::size_t>(h) * dst_k->nb[2],
                        rt.k_head_buf.size() * sizeof(float));

                    for (int d = 0; d < head_dim; ++d) {
                        for (int t = 0; t < offset; ++t) {
                            rt.v_dim_buf[static_cast<std::size_t>(t)] =
                                src_v[(static_cast<std::size_t>(t) * kv_heads + h) * head_dim + d];
                        }
                        ggml_backend_tensor_set(
                            dst_v,
                            rt.v_dim_buf.data(),
                            static_cast<std::size_t>(h) * dst_v->nb[2] +
                                static_cast<std::size_t>(d) * dst_v->nb[1],
                            rt.v_dim_buf.size() * sizeof(float));
                    }
                }
            }
        }
        rt.loaded_voice_fingerprint = voice.implementation_->state_fingerprint;
        rt.loaded_voice_offset = voice.implementation_->offset;
        rt.flow_offset = voice.implementation_->offset;
    }

    SessionRuntimeState create_runtime_state(
        const VoiceState& voice,
        std::uint32_t seed,
        bool skip_voice_upload = false,
        bool own_cpu_backend = false) const {
        if (voice.implementation_->model_fingerprint != model_fingerprint ||
            voice.implementation_->num_layers != config.flow_num_layers ||
            voice.implementation_->num_kv_heads != config.flow_kv_heads ||
            voice.implementation_->head_dim != config.flow_head_dim) {
            throw std::invalid_argument(
                "VoiceState does not match the loaded model.");
        }

        SessionRuntimeState rt;
        if (own_cpu_backend && compute_backend == ComputeBackend::CPU) {
            rt.owned_backend = ggml_backend_cpu_init();
            if (rt.owned_backend == nullptr) {
                throw std::runtime_error(
                    "Could not initialize per-session GGML CPU backend.");
            }
            rt.backend = rt.owned_backend;
        } else {
            rt.backend = compute_backend_handle;
        }
        rt.rng.seed(seed);

        const int init_cap = std::max(
            kInitialFlowCacheSize,
            static_cast<int>(voice.implementation_->offset) + 256);
        rt.allocate_flow_kv(
            init_cap, config.flow_num_layers, config.flow_kv_heads, config.flow_head_dim);
        if (!skip_voice_upload) {
            upload_voice_prefix(rt, voice);
        }

        // Allocate Mimi Decoder ping-pong KV caches (sized for decoder_batch_frames 1..8)
        // + 11 SEANet conv states in one backend buffer.
        const int dec_layers = config.mimi_decoder_num_layers;
        rt.mimi_kv_capacity =
            std::max(1, config.mimi_decoder_context - 1) + config.mimi_upsample_stride * 8;
        const std::size_t mimi_state_tensors = static_cast<std::size_t>(dec_layers) * 4U + 16U;
        ggml_init_params mimi_params{};
        mimi_params.mem_size =
            std::max<std::size_t>(65536U, mimi_state_tensors * (sizeof(ggml_tensor) + 128U));
        mimi_params.no_alloc = true;
        rt.mimi_state_ctx = ggml_init(mimi_params);
        if (rt.mimi_state_ctx == nullptr) {
            throw std::runtime_error("Could not allocate Mimi state metadata context.");
        }

        for (int slot = 0; slot < 2; ++slot) {
            rt.mimi_kv_k[slot].resize(static_cast<std::size_t>(dec_layers), nullptr);
            rt.mimi_kv_v[slot].resize(static_cast<std::size_t>(dec_layers), nullptr);
            for (int l = 0; l < dec_layers; ++l) {
                rt.mimi_kv_k[slot][static_cast<std::size_t>(l)] = ggml_new_tensor_3d(
                    rt.mimi_state_ctx, GGML_TYPE_F32,
                    config.mimi_decoder_head_dim, rt.mimi_kv_capacity, config.mimi_decoder_num_heads);
                rt.mimi_kv_v[slot][static_cast<std::size_t>(l)] = ggml_new_tensor_3d(
                    rt.mimi_state_ctx, GGML_TYPE_F32,
                    rt.mimi_kv_capacity, config.mimi_decoder_head_dim, config.mimi_decoder_num_heads);
            }
        }

        auto make_conv_prev = [&](const StagedConv1d& spec) -> ggml_tensor* {
            const int prev = spec.kernel - spec.stride;
            if (prev <= 0) {
                return nullptr;
            }
            return ggml_new_tensor_2d(rt.mimi_state_ctx, GGML_TYPE_F32, spec.in_channels, prev);
        };
        auto make_convtr_partial = [&](const StagedConvTranspose& spec) -> ggml_tensor* {
            const int partial = spec.kernel - spec.stride;
            if (partial <= 0) {
                return nullptr;
            }
            return ggml_new_tensor_2d(rt.mimi_state_ctx, GGML_TYPE_F32, spec.out_channels, partial);
        };

        rt.dec_conv0_prev = make_conv_prev(mimi_dec_conv0);
        rt.dec_convtr0_partial = make_convtr_partial(mimi_dec_convtr0);
        rt.dec_res0_0_prev = make_conv_prev(mimi_dec_res0_0);
        rt.dec_res0_1_prev = make_conv_prev(mimi_dec_res0_1);
        rt.dec_convtr1_partial = make_convtr_partial(mimi_dec_convtr1);
        rt.dec_res1_0_prev = make_conv_prev(mimi_dec_res1_0);
        rt.dec_res1_1_prev = make_conv_prev(mimi_dec_res1_1);
        rt.dec_convtr2_partial = make_convtr_partial(mimi_dec_convtr2);
        rt.dec_res2_0_prev = make_conv_prev(mimi_dec_res2_0);
        rt.dec_res2_1_prev = make_conv_prev(mimi_dec_res2_1);
        rt.dec_conv_final_prev = make_conv_prev(mimi_dec_conv_final);

        rt.mimi_state_buffer =
            ggml_backend_alloc_ctx_tensors(rt.mimi_state_ctx, rt.backend);
        if (rt.mimi_state_buffer == nullptr) {
            throw std::runtime_error("Could not allocate Mimi state buffer on GGML backend.");
        }

        rt.mimi_upsample = convtranspose_state(
            config.mimi_decoder_d_model,
            config.mimi_decoder_d_model,
            config.mimi_upsample_kernel,
            config.mimi_upsample_stride);
        rt.reset_mimi_state();

        rt.flow_lm_exec.initialize(rt.backend, 4U * 1024U * 1024U);
        rt.flow_net_exec.initialize(rt.backend, 4U * 1024U * 1024U);
        rt.mimi_dec_exec.initialize(rt.backend, 4U * 1024U * 1024U);
        return rt;
    }

    SessionRuntimeState& acquire_generate_runtime(
        const VoiceState& voice,
        std::uint32_t seed) {
        if (generate_runtime.backend != compute_backend_handle ||
            generate_runtime.flow_kv_buffer == nullptr ||
            generate_runtime.mimi_state_buffer == nullptr) {
            generate_runtime = create_runtime_state(voice, seed, /*skip_voice_upload=*/true);
        } else {
            if (voice.implementation_->model_fingerprint != model_fingerprint ||
                voice.implementation_->num_layers != config.flow_num_layers ||
                voice.implementation_->num_kv_heads != config.flow_kv_heads ||
                voice.implementation_->head_dim != config.flow_head_dim) {
                throw std::invalid_argument(
                    "VoiceState does not match the loaded model.");
            }
            generate_runtime.rng.seed(seed);
        }
        return generate_runtime;
    }

    void reset_runtime_to_voice(
        SessionRuntimeState& rt,
        const VoiceState& voice) const {
        upload_voice_prefix(rt, voice);
        rt.reset_mimi_state();
    }

    // =========================================================================
    // Text Token Embeddings (supports full-rank and low-rank LUTConditioner)
    // =========================================================================

    void embed_text_tokens(
        const std::vector<int>& tokens,
        float* output) const {
        const int hidden = config.flow_d_model;
        const int rank = config.flow_conditioner_rank;
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            const int id = tokens[t];
            if (id < 0 || id >= config.flow_vocab_size) {
                throw std::runtime_error("Tokenizer produced an out-of-range token ID.");
            }
            const float* src =
                flow_conditioner_embed.data() + static_cast<std::size_t>(id) * rank;
            float* dst = output + t * static_cast<std::size_t>(hidden);
            if (config.flow_conditioner_has_proj) {
                mat_vec_f32(flow_conditioner_proj_w.data(), src, rank, dst, hidden);
            } else {
                std::memcpy(dst, src, static_cast<std::size_t>(hidden) * sizeof(float));
            }
        }
    }

    // =========================================================================
    // Graph 1: Whole-Stage Flow LM Transformer (Prefill & 1-Step Decode)
    // =========================================================================

    void run_flow_lm_prefill_embeddings(
        SessionRuntimeState& rt,
        const float* embeddings,
        int token_count,
        TelemetryCounters* telemetry) const {
        if (token_count <= 0) {
            return;
        }
        const int hidden = config.flow_d_model;
        const int attn_dim = config.flow_attn_dim;
        const int num_heads = config.flow_num_heads;
        const int kv_heads = config.flow_kv_heads;
        const int head_dim = config.flow_head_dim;
        const int kv_dim = kv_heads * head_dim;
        const int offset = static_cast<int>(rt.flow_offset);
        const int total_kv = offset + token_count;

        rt.ensure_flow_capacity(total_kv, config.flow_num_layers, kv_heads, head_dim);

        const bool capture = telemetry != nullptr &&
                             telemetry->capture_flow_prompt_activations &&
                             !telemetry->flow_prompt_activations_captured;
        if (capture) {
            telemetry->flow_prompt_token_count = static_cast<std::size_t>(token_count);
            telemetry->flow_prompt_hidden_size = static_cast<std::size_t>(hidden);
        }

        ggml_init_params params{};
        params.mem_size = rt.flow_lm_exec.meta_size();
        params.mem_buffer = rt.flow_lm_exec.meta_data();
        params.no_alloc = true;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_guard(
            ggml_init(params), ggml_free);
        ggml_context* ctx = ctx_guard.get();
        if (ctx == nullptr) {
            throw std::runtime_error("Could not initialize Flow LM prefill graph context.");
        }

        ggml_cgraph* graph = ggml_new_graph_custom(ctx, kFlowLmGraphNodes, false);
        ggml_tensor* x_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, token_count);
        ggml_tensor* cos_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim / 2, 1, token_count);
        ggml_tensor* sin_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim / 2, 1, token_count);
        ggml_tensor* mask_in =
            token_count > 1
                ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, total_kv, token_count)
                : nullptr;

        const float attn_scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
        ggml_tensor* x = x_in;
        std::array<ggml_tensor*, 6> captured_nodes{};

        const bool fused = use_cpu_fused();
        const bool no_mmf = avoid_cuda_mmf();
        for (int layer = 0; layer < config.flow_num_layers; ++layer) {
            const auto& lw = flow_layers[static_cast<std::size_t>(layer)];
            ggml_tensor* h = ggml_layer_norm_affine(ctx, x, lw.norm1_w, lw.norm1_b, 1.0e-5F);
            ggml_tensor* qkv = ggml_mul_mat_f32(ctx, lw.in_proj, h, no_mmf);

            ggml_tensor* q_3d = ggml_cont_3d(
                ctx, ggml_view_2d(ctx, qkv, attn_dim, token_count, qkv->nb[1], 0),
                head_dim, num_heads, token_count);
            ggml_tensor* k_3d = ggml_cont_3d(
                ctx,
                ggml_view_2d(
                    ctx, qkv, kv_dim, token_count, qkv->nb[1],
                    static_cast<std::size_t>(attn_dim) * sizeof(float)),
                head_dim, kv_heads, token_count);
            ggml_tensor* v_3d = ggml_cont_3d(
                ctx,
                ggml_view_2d(
                    ctx, qkv, kv_dim, token_count, qkv->nb[1],
                    static_cast<std::size_t>(attn_dim + kv_dim) * sizeof(float)),
                head_dim, kv_heads, token_count);

            ggml_tensor* q_rope = ggml_exact_rope(ctx, q_3d, cos_in, sin_in, fused);
            ggml_tensor* k_rope = ggml_exact_rope(ctx, k_3d, cos_in, sin_in, fused);

            ggml_tensor* cache_k = rt.flow_kv_k[static_cast<std::size_t>(layer)];
            ggml_tensor* cache_v = rt.flow_kv_v[static_cast<std::size_t>(layer)];

            ggml_tensor* k_dst = ggml_view_3d(
                ctx, cache_k, head_dim, token_count, kv_heads,
                cache_k->nb[1], cache_k->nb[2],
                static_cast<std::size_t>(offset) * cache_k->nb[1]);
            ggml_tensor* v_dst = ggml_view_3d(
                ctx, cache_v, token_count, head_dim, kv_heads,
                cache_v->nb[1], cache_v->nb[2],
                static_cast<std::size_t>(offset) * cache_v->nb[0]);

            // Expand KV cache writes BEFORE reading k_view / v_view.
            ggml_build_forward_expand(
                graph, ggml_cpy(ctx, ggml_permute(ctx, k_rope, 0, 2, 1, 3), k_dst));
            ggml_build_forward_expand(
                graph, ggml_cpy(ctx, ggml_permute(ctx, v_3d, 1, 2, 0, 3), v_dst));

            ggml_tensor* q_perm = ggml_cont(ctx, ggml_permute(ctx, q_rope, 0, 2, 1, 3));
            ggml_tensor* k_view = ggml_view_3d(
                ctx, cache_k, head_dim, total_kv, kv_heads,
                cache_k->nb[1], cache_k->nb[2], 0);
            ggml_tensor* scores = ggml_mul_mat_f32(ctx, k_view, q_perm, no_mmf);
            ggml_tensor* probs = ggml_soft_max_ext(ctx, scores, mask_in, attn_scale, 0.0F);

            ggml_tensor* v_view = ggml_view_3d(
                ctx, cache_v, total_kv, head_dim, kv_heads,
                cache_v->nb[1], cache_v->nb[2], 0);
            ggml_tensor* att = ggml_mul_mat_f32(ctx, v_view, probs, no_mmf);
            ggml_tensor* att_2d = ggml_cont_2d(
                ctx, ggml_permute(ctx, att, 0, 2, 1, 3), attn_dim, token_count);

            x = ggml_add(ctx, x, ggml_mul_mat_f32(ctx, lw.out_proj, att_2d, no_mmf));
            ggml_tensor* ff_in = ggml_layer_norm_affine(ctx, x, lw.norm2_w, lw.norm2_b, 1.0e-5F);
            ggml_tensor* ff_h = ggml_exact_gelu_tanh(
                ctx, ggml_mul_mat_f32(ctx, lw.linear1, ff_in, no_mmf), fused);
            x = ggml_add(ctx, x, ggml_mul_mat_f32(ctx, lw.linear2, ff_h, no_mmf));

            if (capture && layer < static_cast<int>(captured_nodes.size())) {
                ggml_set_output(x);
                captured_nodes[static_cast<std::size_t>(layer)] = x;
            }
        }
        ggml_build_forward_expand(graph, x);

        if (!ggml_gallocr_alloc_graph(rt.flow_lm_exec.allocr(), graph)) {
            throw std::runtime_error("Could not allocate Flow LM prefill graph.");
        }

        ggml_backend_tensor_set(x_in, embeddings, 0, ggml_nbytes(x_in));
        fill_rope_cos_sin(head_dim, offset, token_count, 10000.0F, rt.rope_cos, rt.rope_sin);
        ggml_backend_tensor_set(cos_in, rt.rope_cos.data(), 0, ggml_nbytes(cos_in));
        ggml_backend_tensor_set(sin_in, rt.rope_sin.data(), 0, ggml_nbytes(sin_in));

        if (mask_in != nullptr) {
            rt.mask_vals.assign(
                static_cast<std::size_t>(total_kv) * token_count,
                -std::numeric_limits<float>::infinity());
            for (int t = 0; t < token_count; ++t) {
                const int max_k = offset + t;
                float* row = rt.mask_vals.data() + static_cast<std::size_t>(t) * total_kv;
                for (int k = 0; k <= max_k; ++k) {
                    row[k] = 0.0F;
                }
            }
            ggml_backend_tensor_set(mask_in, rt.mask_vals.data(), 0, ggml_nbytes(mask_in));
        }

        const auto compute_started = std::chrono::steady_clock::now();
        if (compute_graph(rt.backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Flow LM prefill graph execution failed.");
        }
        if (telemetry != nullptr) {
            const double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - compute_started).count();
            const double per_layer = elapsed / static_cast<double>(config.flow_num_layers);
            const int n_slots = std::min(
                config.flow_num_layers,
                static_cast<int>(telemetry->flow_backbone_layer_seconds.size()));
            for (int l = 0; l < n_slots; ++l) {
                telemetry->flow_backbone_layer_seconds[static_cast<std::size_t>(l)] += per_layer;
            }
        }

        if (capture) {
            const std::size_t elems = static_cast<std::size_t>(token_count) * hidden;
            for (int l = 0; l < static_cast<int>(captured_nodes.size()); ++l) {
                if (captured_nodes[static_cast<std::size_t>(l)] != nullptr) {
                    auto& dst = telemetry->flow_prompt_layer_outputs[static_cast<std::size_t>(l)];
                    dst.resize(elems);
                    ggml_backend_tensor_get(
                        captured_nodes[static_cast<std::size_t>(l)],
                        dst.data(),
                        0,
                        elems * sizeof(float));
                }
            }
            telemetry->flow_prompt_activations_captured = true;
        }
        rt.flow_offset += token_count;
    }

    void prompt_text(
        SessionRuntimeState& rt,
        const std::vector<int>& tokens,
        TelemetryCounters* telemetry) const {
        if (tokens.empty()) {
            return;
        }
        const int token_count = checked_frame_count(tokens.size(), 1);
        std::vector<float> embeddings(
            static_cast<std::size_t>(token_count) * config.flow_d_model);
        embed_text_tokens(tokens, embeddings.data());
        run_flow_lm_prefill_embeddings(rt, embeddings.data(), token_count, telemetry);
    }

    // Teacher-force text tokens + [bos_emb, forced[0 .. N-2]] in ONE prefill graph!
    void prompt_text_with_forced_latents(
        SessionRuntimeState& rt,
        const std::vector<int>& tokens,
        const std::vector<std::vector<float>>& forced_latents,
        TelemetryCounters* telemetry) const {
        if (tokens.empty() && forced_latents.empty()) {
            return;
        }
        const int hidden = config.flow_d_model;
        const int n_text = static_cast<int>(tokens.size());
        const int n_forced = static_cast<int>(forced_latents.size());
        if (n_forced == 0) {
            prompt_text(rt, tokens, telemetry);
            return;
        }

        // Project [bos_emb, forced[0], ..., forced[n_forced - 2]] via flow_input_linear_w
        // inside a tiny helper or concatenated directly into the prefill graph!
        const int total_tokens = n_text + n_forced;
        std::vector<float> text_embs(static_cast<std::size_t>(n_text) * hidden);
        if (n_text > 0) {
            embed_text_tokens(tokens, text_embs.data());
        }

        std::vector<float> latent_inputs(static_cast<std::size_t>(n_forced) * config.latent_dim);
        std::memcpy(
            latent_inputs.data(),
            flow_bos_emb.data(),
            static_cast<std::size_t>(config.latent_dim) * sizeof(float));
        for (int i = 0; i < n_forced - 1; ++i) {
            std::memcpy(
                latent_inputs.data() + static_cast<std::size_t>(i + 1) * config.latent_dim,
                forced_latents[static_cast<std::size_t>(i)].data(),
                static_cast<std::size_t>(config.latent_dim) * sizeof(float));
        }

        // Project latent inputs on backend using flow_input_linear_w, concat with text_embs,
        // and run full Flow LM prefill in one call.
        std::vector<float> combined(static_cast<std::size_t>(total_tokens) * hidden);
        if (n_text > 0) {
            std::memcpy(
                combined.data(),
                text_embs.data(),
                static_cast<std::size_t>(n_text) * hidden * sizeof(float));
        }
        {
            ggml_init_params params{};
            params.mem_size = rt.flow_lm_exec.meta_size();
            params.mem_buffer = rt.flow_lm_exec.meta_data();
            params.no_alloc = true;
            std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_guard(
                ggml_init(params), ggml_free);
            ggml_context* ctx = ctx_guard.get();
            ggml_cgraph* graph = ggml_new_graph_custom(ctx, 256, false);
            ggml_tensor* lat_in =
                ggml_new_tensor_2d(ctx, GGML_TYPE_F32, config.latent_dim, n_forced);
            ggml_tensor* lat_proj = ggml_mul_mat_f32(ctx, flow_input_linear_w, lat_in, avoid_cuda_mmf());
            ggml_set_output(lat_proj);
            ggml_build_forward_expand(graph, lat_proj);
            if (!ggml_gallocr_alloc_graph(rt.flow_lm_exec.allocr(), graph)) {
                throw std::runtime_error("Could not allocate latent projection graph.");
            }
            ggml_backend_tensor_set(lat_in, latent_inputs.data(), 0, ggml_nbytes(lat_in));
            if (compute_graph(rt.backend, graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Latent projection graph execution failed.");
            }
            ggml_backend_tensor_get(
                lat_proj,
                combined.data() + static_cast<std::size_t>(n_text) * hidden,
                0,
                ggml_nbytes(lat_proj));
        }

        run_flow_lm_prefill_embeddings(rt, combined.data(), total_tokens, telemetry);
    }

    // =========================================================================
    // Graph 2: Flow Net Sampler (Precomputed Timestep Embeddings + Single Graph)
    // =========================================================================

    void compute_timestep_embedding(
        const FlowTimeEmbedWeights& te,
        float time,
        std::vector<float>& periodic,
        std::vector<float>& hidden,
        std::vector<float>& output) const {
        const int half = static_cast<int>(te.freqs.size());
        const int flow_dim = config.flow_dim;
        periodic.resize(static_cast<std::size_t>(half) * 2);
        for (int i = 0; i < half; ++i) {
            const float angle = time * te.freqs[static_cast<std::size_t>(i)];
            periodic[static_cast<std::size_t>(i)] = std::cos(angle);
            periodic[static_cast<std::size_t>(half + i)] = std::sin(angle);
        }
        hidden.resize(static_cast<std::size_t>(flow_dim));
        mat_vec_f32(
            te.mlp0_w.data(), periodic.data(), half * 2,
            hidden.data(), flow_dim, te.mlp0_b.data());
        silu(hidden.data(), flow_dim);
        output.resize(static_cast<std::size_t>(flow_dim));
        mat_vec_f32(
            te.mlp2_w.data(), hidden.data(), flow_dim,
            output.data(), flow_dim, te.mlp2_b.data());

        // Match upstream RMSNorm: var = eps + x.var(dim=-1, unbiased=True)
        double mean = 0.0;
        for (int i = 0; i < flow_dim; ++i) {
            mean += output[static_cast<std::size_t>(i)];
        }
        mean /= static_cast<double>(flow_dim);
        double sq_dev = 0.0;
        for (int i = 0; i < flow_dim; ++i) {
            const double diff = static_cast<double>(output[static_cast<std::size_t>(i)]) - mean;
            sq_dev += diff * diff;
        }
        const double variance = sq_dev / static_cast<double>(std::max(1, flow_dim - 1));
        const float inv = 1.0F / std::sqrt(static_cast<float>(variance) + 1.0e-5F);
        for (int i = 0; i < flow_dim; ++i) {
            output[static_cast<std::size_t>(i)] *= inv * te.norm_alpha[static_cast<std::size_t>(i)];
        }
    }

    void ensure_cached_time_embeddings(
        SessionRuntimeState& rt,
        std::size_t decode_steps) const {
        if (config.flow_type == FlowType::Drifting ||
            config.flow_type == FlowType::Pointwise) {
            return;
        }
        if (rt.cached_decode_steps == decode_steps &&
            rt.cached_mean_time_embs.size() == decode_steps) {
            return;
        }
        const int flow_dim = config.flow_dim;
        rt.cached_mean_time_embs.assign(
            decode_steps, std::vector<float>(static_cast<std::size_t>(flow_dim), 0.0F));
        std::vector<float> periodic;
        std::vector<float> hidden;
        std::vector<float> te_out;
        const float inv_steps = 1.0F / static_cast<float>(decode_steps);
        for (std::size_t step = 0; step < decode_steps; ++step) {
            auto& dst = rt.cached_mean_time_embs[step];
            if (config.flow_type == FlowType::FlowMatching) {
                compute_timestep_embedding(
                    flow_net.time_embeds[0],
                    static_cast<float>(step) * inv_steps,
                    periodic, hidden, te_out);
                dst = te_out;
            } else {
                // LSD: average of time_embed[0](s) and time_embed[1](t)
                compute_timestep_embedding(
                    flow_net.time_embeds[0],
                    static_cast<float>(step) * inv_steps,
                    periodic, hidden, te_out);
                for (int i = 0; i < flow_dim; ++i) {
                    dst[static_cast<std::size_t>(i)] = 0.5F * te_out[static_cast<std::size_t>(i)];
                }
                compute_timestep_embedding(
                    flow_net.time_embeds[1],
                    static_cast<float>(step + 1U) * inv_steps,
                    periodic, hidden, te_out);
                for (int i = 0; i < flow_dim; ++i) {
                    dst[static_cast<std::size_t>(i)] += 0.5F * te_out[static_cast<std::size_t>(i)];
                }
            }
        }
        rt.cached_decode_steps = decode_steps;
    }

    ggml_tensor* build_flow_net_step_ops(
        ggml_context* ctx,
        ggml_tensor* x_cur,
        ggml_tensor* y_step,
        bool capture_blocks,
        std::array<ggml_tensor*, 6>& captured_blocks) const {
        const int flow_dim = config.flow_dim;
        ggml_tensor* hidden = ggml_linear_f32(ctx, flow_net.input_proj_w, flow_net.input_proj_b, x_cur);
        ggml_tensor* silu_y = ggml_silu(ctx, y_step);

        for (int b = 0; b < config.flow_depth; ++b) {
            const auto& rb = flow_net.res_blocks[static_cast<std::size_t>(b)];
            ggml_tensor* mod = ggml_linear_f32(ctx, rb.ada_w, rb.ada_b, silu_y);
            ggml_tensor* shift = ggml_view_1d(ctx, mod, flow_dim, 0);
            ggml_tensor* scale = ggml_view_1d(
                ctx, mod, flow_dim, static_cast<std::size_t>(flow_dim) * sizeof(float));
            ggml_tensor* gate = ggml_view_1d(
                ctx, mod, flow_dim, static_cast<std::size_t>(flow_dim) * 2U * sizeof(float));

            ggml_tensor* h = ggml_layer_norm_affine(ctx, hidden, rb.in_ln_w, rb.in_ln_b, 1.0e-6F);
            h = ggml_add(ctx, ggml_mul(ctx, h, ggml_scale_bias(ctx, scale, 1.0F, 1.0F)), shift);
            ggml_tensor* mlp = ggml_linear_f32(
                ctx, rb.mlp2_w, rb.mlp2_b,
                ggml_silu(ctx, ggml_linear_f32(ctx, rb.mlp0_w, rb.mlp0_b, h)));
            hidden = ggml_add(ctx, hidden, ggml_mul(ctx, gate, mlp));

            if (capture_blocks && b < static_cast<int>(captured_blocks.size())) {
                ggml_set_output(hidden);
                captured_blocks[static_cast<std::size_t>(b)] = hidden;
            }
        }

        ggml_tensor* fmod = ggml_linear_f32(ctx, flow_net.final_ada_w, flow_net.final_ada_b, silu_y);
        ggml_tensor* fshift = ggml_view_1d(ctx, fmod, flow_dim, 0);
        ggml_tensor* fscale = ggml_view_1d(
            ctx, fmod, flow_dim, static_cast<std::size_t>(flow_dim) * sizeof(float));
        ggml_tensor* fh = ggml_norm(ctx, hidden, 1.0e-6F);
        fh = ggml_add(ctx, ggml_mul(ctx, fh, ggml_scale_bias(ctx, fscale, 1.0F, 1.0F)), fshift);
        return ggml_linear_f32(ctx, flow_net.final_linear_w, flow_net.final_linear_b, fh);
    }

    std::vector<float> flow_decode_from_cond_emb(
        SessionRuntimeState& rt,
        const std::vector<float>& cond_embedding,
        float temperature,
        std::size_t decode_steps,
        const std::optional<float>& noise_clamp,
        TelemetryCounters* telemetry) const {
        const int latent_dim = config.latent_dim;
        const int flow_dim = config.flow_dim;

        std::vector<float> x(static_cast<std::size_t>(latent_dim));
        std::normal_distribution<float> normal(0.0F, 1.0F);
        const float std_dev = std::sqrt(temperature);
        for (float& value : x) {
            if (temperature == 0.0F) {
                value = 0.0F;
            } else if (!noise_clamp.has_value()) {
                value = normal(rt.rng) * std_dev;
            } else {
                std::size_t attempts = 0;
                do {
                    value = normal(rt.rng) * std_dev;
                    if (++attempts > 100000U) {
                        throw std::runtime_error(
                            "Could not sample within the configured noise clamp.");
                    }
                } while (std::abs(value) > *noise_clamp);
            }
        }

        ensure_cached_time_embeddings(rt, decode_steps);
        const std::size_t total_steps =
            (config.flow_type == FlowType::Drifting || config.flow_type == FlowType::Pointwise)
                ? 1U
                : decode_steps;
        const float inv_steps = 1.0F / static_cast<float>(decode_steps);
        const bool want_capture = telemetry != nullptr &&
                                  telemetry->capture_flow_sampler_activations &&
                                  !telemetry->flow_sampler_activations_captured;

        // Run up to 16 steps inside a single GGML graph to eliminate dispatch overhead.
        constexpr std::size_t kMaxUnrolledSteps = 16U;
        std::size_t step_base = 0;
        while (step_base < total_steps) {
            const std::size_t batch_steps = std::min(kMaxUnrolledSteps, total_steps - step_base);

            ggml_init_params params{};
            params.mem_size = rt.flow_net_exec.meta_size();
            params.mem_buffer = rt.flow_net_exec.meta_data();
            params.no_alloc = true;
            std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_guard(
                ggml_init(params), ggml_free);
            ggml_context* ctx = ctx_guard.get();
            if (ctx == nullptr) {
                throw std::runtime_error("Could not initialize Flow Net graph context.");
            }

            ggml_cgraph* graph = ggml_new_graph_custom(ctx, kFlowNetGraphNodes, false);
            ggml_tensor* x_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, latent_dim);
            ggml_tensor* y_in = ggml_new_tensor_2d(
                ctx, GGML_TYPE_F32, flow_dim, static_cast<int64_t>(batch_steps));

            std::array<ggml_tensor*, 6> captured_blocks{};
            ggml_tensor* x_cur = x_in;
            for (std::size_t s = 0; s < batch_steps; ++s) {
                ggml_tensor* y_step = ggml_view_1d(
                    ctx, y_in, flow_dim, static_cast<std::size_t>(s) * y_in->nb[1]);
                const bool cap_now = want_capture && (step_base + s == 0U);
                ggml_tensor* flow_out = build_flow_net_step_ops(
                    ctx, x_cur, y_step, cap_now, captured_blocks);
                if (config.flow_type == FlowType::Drifting) {
                    x_cur = flow_out;
                } else if (config.flow_type == FlowType::Pointwise) {
                    x_cur = ggml_add(ctx, x_cur, flow_out);
                } else {
                    x_cur = ggml_add(ctx, x_cur, ggml_scale(ctx, flow_out, inv_steps));
                }
            }
            ggml_set_output(x_cur);
            ggml_build_forward_expand(graph, x_cur);

            if (!ggml_gallocr_alloc_graph(rt.flow_net_exec.allocr(), graph)) {
                throw std::runtime_error("Could not allocate Flow Net graph.");
            }

            std::vector<float> y_host(batch_steps * static_cast<std::size_t>(flow_dim));
            for (std::size_t s = 0; s < batch_steps; ++s) {
                float* dst = y_host.data() + s * static_cast<std::size_t>(flow_dim);
                if (config.flow_type == FlowType::Drifting ||
                    config.flow_type == FlowType::Pointwise) {
                    std::memcpy(dst, cond_embedding.data(), static_cast<std::size_t>(flow_dim) * sizeof(float));
                } else {
                    const auto& te = rt.cached_mean_time_embs[step_base + s];
                    for (int i = 0; i < flow_dim; ++i) {
                        dst[i] = cond_embedding[static_cast<std::size_t>(i)] +
                                 te[static_cast<std::size_t>(i)];
                    }
                }
            }

            ggml_backend_tensor_set(x_in, x.data(), 0, ggml_nbytes(x_in));
            ggml_backend_tensor_set(y_in, y_host.data(), 0, ggml_nbytes(y_in));

            const auto net_started = std::chrono::steady_clock::now();
            if (compute_graph(rt.backend, graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Flow Net graph execution failed.");
            }
            if (telemetry != nullptr) {
                const double elapsed = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - net_started).count();
                const double per_block = elapsed / static_cast<double>(config.flow_depth);
                const int n_slots = std::min(
                    config.flow_depth,
                    static_cast<int>(telemetry->flow_net_block_seconds.size()));
                for (int b = 0; b < n_slots; ++b) {
                    telemetry->flow_net_block_seconds[static_cast<std::size_t>(b)] += per_block;
                }
            }

            ggml_backend_tensor_get(x_cur, x.data(), 0, ggml_nbytes(x_cur));

            if (want_capture && step_base == 0U) {
                telemetry->flow_sampler_hidden_size = static_cast<std::size_t>(flow_dim);
                for (int b = 0; b < static_cast<int>(captured_blocks.size()); ++b) {
                    if (captured_blocks[static_cast<std::size_t>(b)] != nullptr) {
                        auto& dst = telemetry->flow_sampler_block_outputs[static_cast<std::size_t>(b)];
                        dst.resize(static_cast<std::size_t>(flow_dim));
                        ggml_backend_tensor_get(
                            captured_blocks[static_cast<std::size_t>(b)],
                            dst.data(),
                            0,
                            static_cast<std::size_t>(flow_dim) * sizeof(float));
                    }
                }
                telemetry->flow_sampler_activations_captured = true;
            }

            step_base += batch_steps;
        }
        return x;
    }

    struct generated_step {
        std::vector<float> latent;
        bool eos = false;
    };

    generated_step generate_latent(
        SessionRuntimeState& rt,
        const std::vector<float>& prev_latent,
        float temperature,
        float eos_threshold_value,
        std::size_t sampler_decode_steps,
        const std::optional<float>& noise_clamp,
        TelemetryCounters* telemetry) const {
        const std::vector<float>& latent_input =
            prev_latent.empty() ? flow_bos_emb : prev_latent;
        if (static_cast<int>(latent_input.size()) != config.latent_dim) {
            throw std::runtime_error("Backbone latent size does not match model latent_dim.");
        }

        const int attn_dim = config.flow_attn_dim;
        const int num_heads = config.flow_num_heads;
        const int kv_heads = config.flow_kv_heads;
        const int head_dim = config.flow_head_dim;
        const int kv_dim = kv_heads * head_dim;
        const int offset = static_cast<int>(rt.flow_offset);
        const int total_kv = offset + 1;

        rt.ensure_flow_capacity(total_kv, config.flow_num_layers, kv_heads, head_dim);

        ggml_init_params params{};
        params.mem_size = rt.flow_lm_exec.meta_size();
        params.mem_buffer = rt.flow_lm_exec.meta_data();
        params.no_alloc = true;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_guard(
            ggml_init(params), ggml_free);
        ggml_context* ctx = ctx_guard.get();
        if (ctx == nullptr) {
            throw std::runtime_error("Could not initialize Flow LM decode graph context.");
        }

        ggml_cgraph* graph = ggml_new_graph_custom(ctx, kFlowLmGraphNodes, false);
        ggml_tensor* lat_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, config.latent_dim, 1);
        ggml_tensor* cos_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim / 2, 1, 1);
        ggml_tensor* sin_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim / 2, 1, 1);

        ggml_tensor* x = ggml_mul_mat_f32(ctx, flow_input_linear_w, lat_in);
        const float attn_scale = 1.0F / std::sqrt(static_cast<float>(head_dim));

        for (int layer = 0; layer < config.flow_num_layers; ++layer) {
            const auto& lw = flow_layers[static_cast<std::size_t>(layer)];
            ggml_tensor* h = ggml_layer_norm_affine(ctx, x, lw.norm1_w, lw.norm1_b, 1.0e-5F);
            ggml_tensor* qkv = ggml_mul_mat_f32(ctx, lw.in_proj, h);

            ggml_tensor* q_3d = ggml_reshape_3d(
                ctx, ggml_view_1d(ctx, qkv, attn_dim, 0), head_dim, num_heads, 1);
            ggml_tensor* k_3d = ggml_reshape_3d(
                ctx,
                ggml_view_1d(ctx, qkv, kv_dim, static_cast<std::size_t>(attn_dim) * sizeof(float)),
                head_dim, kv_heads, 1);
            ggml_tensor* v_3d = ggml_reshape_3d(
                ctx,
                ggml_view_1d(
                    ctx, qkv, kv_dim,
                    static_cast<std::size_t>(attn_dim + kv_dim) * sizeof(float)),
                head_dim, kv_heads, 1);

            const bool fused = use_cpu_fused();
            ggml_tensor* q_rope = ggml_exact_rope(ctx, q_3d, cos_in, sin_in, fused);
            ggml_tensor* k_rope = ggml_exact_rope(ctx, k_3d, cos_in, sin_in, fused);

            ggml_tensor* cache_k = rt.flow_kv_k[static_cast<std::size_t>(layer)];
            ggml_tensor* cache_v = rt.flow_kv_v[static_cast<std::size_t>(layer)];

            ggml_tensor* k_dst = ggml_view_3d(
                ctx, cache_k, head_dim, 1, kv_heads,
                cache_k->nb[1], cache_k->nb[2],
                static_cast<std::size_t>(offset) * cache_k->nb[1]);
            ggml_tensor* v_dst = ggml_view_3d(
                ctx, cache_v, 1, head_dim, kv_heads,
                cache_v->nb[1], cache_v->nb[2],
                static_cast<std::size_t>(offset) * cache_v->nb[0]);

            ggml_build_forward_expand(
                graph, ggml_cpy(ctx, ggml_permute(ctx, k_rope, 0, 2, 1, 3), k_dst));
            ggml_build_forward_expand(
                graph, ggml_cpy(ctx, ggml_permute(ctx, v_3d, 1, 2, 0, 3), v_dst));

            ggml_tensor* q_perm = ggml_cont(ctx, ggml_permute(ctx, q_rope, 0, 2, 1, 3));
            ggml_tensor* k_view = ggml_view_3d(
                ctx, cache_k, head_dim, total_kv, kv_heads,
                cache_k->nb[1], cache_k->nb[2], 0);
            ggml_tensor* scores = ggml_mul_mat_f32(ctx, k_view, q_perm);
            // T == 1: all keys in [0 .. offset] are valid causal past, so mask = nullptr!
            ggml_tensor* probs = ggml_soft_max_ext(ctx, scores, nullptr, attn_scale, 0.0F);

            ggml_tensor* v_view = ggml_view_3d(
                ctx, cache_v, total_kv, head_dim, kv_heads,
                cache_v->nb[1], cache_v->nb[2], 0);
            ggml_tensor* att = ggml_mul_mat_f32(ctx, v_view, probs);
            ggml_tensor* att_2d = ggml_cont_2d(
                ctx, ggml_permute(ctx, att, 0, 2, 1, 3), attn_dim, 1);

            x = ggml_add(ctx, x, ggml_mul_mat_f32(ctx, lw.out_proj, att_2d));
            ggml_tensor* ff_in = ggml_layer_norm_affine(ctx, x, lw.norm2_w, lw.norm2_b, 1.0e-5F);
            ggml_tensor* ff_h = ggml_exact_gelu_tanh(
                ctx, ggml_mul_mat_f32(ctx, lw.linear1, ff_in), fused);
            x = ggml_add(ctx, x, ggml_mul_mat_f32(ctx, lw.linear2, ff_h));
        }

        ggml_tensor* norm_out = ggml_layer_norm_affine(
            ctx, x, flow_out_norm_w, flow_out_norm_b, 1.0e-5F);
        ggml_tensor* cond = flow_z_proj_w != nullptr
            ? ggml_mul_mat_f32(ctx, flow_z_proj_w, norm_out)
            : norm_out;
        ggml_tensor* eos_t = ggml_linear_f32(ctx, flow_out_eos_w, flow_out_eos_b, cond);
        ggml_tensor* cond_emb_t = ggml_linear_f32(
            ctx, flow_net.cond_embed_w, flow_net.cond_embed_b, cond);

        ggml_set_output(eos_t);
        ggml_set_output(cond_emb_t);
        ggml_build_forward_expand(graph, eos_t);
        ggml_build_forward_expand(graph, cond_emb_t);

        if (!ggml_gallocr_alloc_graph(rt.flow_lm_exec.allocr(), graph)) {
            throw std::runtime_error("Could not allocate Flow LM decode graph.");
        }

        fill_rope_cos_sin(head_dim, offset, 1, 10000.0F, rt.rope_cos, rt.rope_sin);
        ggml_backend_tensor_set(lat_in, latent_input.data(), 0, ggml_nbytes(lat_in));
        ggml_backend_tensor_set(cos_in, rt.rope_cos.data(), 0, ggml_nbytes(cos_in));
        ggml_backend_tensor_set(sin_in, rt.rope_sin.data(), 0, ggml_nbytes(sin_in));

        const auto lm_started = std::chrono::steady_clock::now();
        if (compute_graph(rt.backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Flow LM decode graph execution failed.");
        }
        if (telemetry != nullptr) {
            const double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - lm_started).count();
            const double per_layer = elapsed / static_cast<double>(config.flow_num_layers);
            const int n_slots = std::min(
                config.flow_num_layers,
                static_cast<int>(telemetry->flow_backbone_layer_seconds.size()));
            for (int l = 0; l < n_slots; ++l) {
                telemetry->flow_backbone_layer_seconds[static_cast<std::size_t>(l)] += per_layer;
            }
        }
        ++rt.flow_offset;

        float eos_logit = 0.0F;
        rt.cond_emb.resize(static_cast<std::size_t>(config.flow_dim));
        ggml_backend_tensor_get(eos_t, &eos_logit, 0, sizeof(eos_logit));
        ggml_backend_tensor_get(cond_emb_t, rt.cond_emb.data(), 0, ggml_nbytes(cond_emb_t));

        generated_step result;
        result.eos = eos_logit > eos_threshold_value;
        result.latent = flow_decode_from_cond_emb(
            rt, rt.cond_emb, temperature, sampler_decode_steps, noise_clamp, telemetry);
        return result;
    }

    // =========================================================================
    // Graph 3: Whole-Stage Mimi Decoder (Transformer + ALL 11 SEANet Layers!)
    // =========================================================================

    static ggml_tensor* build_seanet_resblock(
        ggml_context* ctx,
        ggml_cgraph* graph,
        ggml_tensor* input,
        const StagedConv1d& c0,
        ggml_tensor* s0_prev,
        const StagedConv1d& c1,
        ggml_tensor* s1_prev,
        bool fused,
        bool no_mmf) {
        ggml_tensor* r = ggml_elu(ctx, input);
        r = ggml_streaming_conv1d(
            ctx, graph, r, c0.weight, c0.bias, s0_prev, c0.kernel, c0.stride, fused, no_mmf);
        r = ggml_elu(ctx, r);
        r = ggml_streaming_conv1d(
            ctx, graph, r, c1.weight, c1.bias, s1_prev, c1.kernel, c1.stride, fused, no_mmf);
        return ggml_add(ctx, input, r);
    }

    std::vector<float> mimi_decode_batch(
        SessionRuntimeState& rt,
        std::span<const std::vector<float>> latents,
        TelemetryCounters* telemetry) const {
        if (latents.empty()) {
            return {};
        }
        const auto emb_started = std::chrono::steady_clock::now();
        const int batch_frames = static_cast<int>(latents.size());
        const int latent_dim = config.latent_dim;
        const int mimi_hidden = config.mimi_decoder_d_model;
        const int mimi_heads = config.mimi_decoder_num_heads;
        const int mimi_head_dim = config.mimi_decoder_head_dim;
        const int mimi_ctx = config.mimi_decoder_context;

        rt.unnormalized.resize(static_cast<std::size_t>(latent_dim));
        rt.quantized.resize(static_cast<std::size_t>(batch_frames) * mimi_hidden);
        for (int b = 0; b < batch_frames; ++b) {
            const auto& latent = latents[static_cast<std::size_t>(b)];
            for (int i = 0; i < latent_dim; ++i) {
                rt.unnormalized[static_cast<std::size_t>(i)] =
                    latent[static_cast<std::size_t>(i)] * flow_emb_std[static_cast<std::size_t>(i)] +
                    flow_emb_mean[static_cast<std::size_t>(i)];
            }
            mat_vec_f32(
                mimi_quantizer_w.data(), rt.unnormalized.data(), latent_dim,
                rt.quantized.data() + static_cast<std::size_t>(b) * mimi_hidden, mimi_hidden);
        }

        depthwise_convtranspose_forward(
            rt.mimi_upsample, mimi_upsample_w.data(), rt.quantized.data(), batch_frames, rt.upsampled);

        if (telemetry != nullptr) {
            telemetry->mimi_embedding_seconds +=
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - emb_started).count();
        }

        const int frames = checked_frame_count(rt.upsampled.size(), mimi_hidden);
        const int max_cached = std::max(0, mimi_ctx - 1);
        const int cached_len = std::min(rt.mimi_offset, max_cached);
        const int total_kv = cached_len + frames;
        if (total_kv > rt.mimi_kv_capacity) {
            throw std::length_error("Mimi decoder batch exceeds allocated KV cache capacity.");
        }
        const int next_cached = std::min(max_cached, total_kv);
        const int keep_start = total_kv - next_cached;
        const int src_slot = rt.mimi_kv_slot;
        const int dst_slot = 1 - src_slot;
        const bool fused = use_cpu_fused();
        const bool no_mmf = avoid_cuda_mmf();

        const bool capture_first =
            telemetry != nullptr &&
            telemetry->capture_mimi_transformer_activations &&
            telemetry->mimi_transformer_capture_call_count == 0;
        const bool capture_second =
            telemetry != nullptr &&
            telemetry->capture_mimi_transformer_activations &&
            telemetry->mimi_transformer_capture_call_count == 1;

        ggml_init_params params{};
        params.mem_size = rt.mimi_dec_exec.meta_size();
        params.mem_buffer = rt.mimi_dec_exec.meta_data();
        params.no_alloc = true;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_guard(
            ggml_init(params), ggml_free);
        ggml_context* ctx = ctx_guard.get();
        if (ctx == nullptr) {
            throw std::runtime_error("Could not initialize Mimi decoder graph context.");
        }

        ggml_cgraph* graph = ggml_new_graph_custom(ctx, kMimiGraphNodes, false);
        ggml_tensor* x_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mimi_hidden, frames);
        ggml_tensor* cos_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, mimi_head_dim / 2, 1, frames);
        ggml_tensor* sin_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, mimi_head_dim / 2, 1, frames);
        ggml_tensor* mask_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, total_kv, frames);

        const float attn_scale = 1.0F / std::sqrt(static_cast<float>(mimi_head_dim));
        ggml_tensor* x = x_in;
        std::array<ggml_tensor*, 2> captured_mimi_layers{};

        // Stage A: Mimi Decoder Transformer with exact ping-pong sliding-window KV cache.
        for (int layer = 0; layer < config.mimi_decoder_num_layers; ++layer) {
            const auto& lw = mimi_decoder_layers[static_cast<std::size_t>(layer)];
            ggml_tensor* h = ggml_layer_norm_affine(ctx, x, lw.norm1_w, lw.norm1_b, 1.0e-5F);
            ggml_tensor* qkv = ggml_mul_mat_f32(ctx, lw.in_proj, h, no_mmf);

            ggml_tensor* q_3d = ggml_cont_3d(
                ctx, ggml_view_2d(ctx, qkv, mimi_hidden, frames, qkv->nb[1], 0),
                mimi_head_dim, mimi_heads, frames);
            ggml_tensor* k_3d = ggml_cont_3d(
                ctx,
                ggml_view_2d(
                    ctx, qkv, mimi_hidden, frames, qkv->nb[1],
                    static_cast<std::size_t>(mimi_hidden) * sizeof(float)),
                mimi_head_dim, mimi_heads, frames);
            ggml_tensor* v_3d = ggml_cont_3d(
                ctx,
                ggml_view_2d(
                    ctx, qkv, mimi_hidden, frames, qkv->nb[1],
                    static_cast<std::size_t>(mimi_hidden) * 2U * sizeof(float)),
                mimi_head_dim, mimi_heads, frames);

            ggml_tensor* q_rope = ggml_exact_rope(ctx, q_3d, cos_in, sin_in, fused);
            ggml_tensor* k_rope = ggml_exact_rope(ctx, k_3d, cos_in, sin_in, fused);

            ggml_tensor* src_k = rt.mimi_kv_k[src_slot][static_cast<std::size_t>(layer)];
            ggml_tensor* src_v = rt.mimi_kv_v[src_slot][static_cast<std::size_t>(layer)];
            ggml_tensor* dst_k = rt.mimi_kv_k[dst_slot][static_cast<std::size_t>(layer)];
            ggml_tensor* dst_v = rt.mimi_kv_v[dst_slot][static_cast<std::size_t>(layer)];

            // Write new frames strictly AFTER existing [0 .. cached_len - 1] (zero overwrite!).
            ggml_tensor* k_write = ggml_view_3d(
                ctx, src_k, mimi_head_dim, frames, mimi_heads,
                src_k->nb[1], src_k->nb[2],
                static_cast<std::size_t>(cached_len) * src_k->nb[1]);
            ggml_tensor* v_write = ggml_view_3d(
                ctx, src_v, frames, mimi_head_dim, mimi_heads,
                src_v->nb[1], src_v->nb[2],
                static_cast<std::size_t>(cached_len) * src_v->nb[0]);

            ggml_build_forward_expand(
                graph, ggml_cpy(ctx, ggml_permute(ctx, k_rope, 0, 2, 1, 3), k_write));
            ggml_build_forward_expand(
                graph, ggml_cpy(ctx, ggml_permute(ctx, v_3d, 1, 2, 0, 3), v_write));

            ggml_tensor* q_perm = ggml_cont(ctx, ggml_permute(ctx, q_rope, 0, 2, 1, 3));
            ggml_tensor* k_view = ggml_view_3d(
                ctx, src_k, mimi_head_dim, total_kv, mimi_heads,
                src_k->nb[1], src_k->nb[2], 0);
            ggml_tensor* scores = ggml_mul_mat_f32(ctx, k_view, q_perm, no_mmf);
            ggml_tensor* probs = ggml_soft_max_ext(ctx, scores, mask_in, attn_scale, 0.0F);

            ggml_tensor* v_view = ggml_view_3d(
                ctx, src_v, total_kv, mimi_head_dim, mimi_heads,
                src_v->nb[1], src_v->nb[2], 0);
            ggml_tensor* att = ggml_mul_mat_f32(ctx, v_view, probs, no_mmf);
            ggml_tensor* att_2d = ggml_cont_2d(
                ctx, ggml_permute(ctx, att, 0, 2, 1, 3), mimi_hidden, frames);

            ggml_tensor* att_out = ggml_mul_mat_f32(ctx, lw.out_proj, att_2d, no_mmf);
            x = ggml_add(ctx, x, ggml_mul(ctx, att_out, lw.layer_scale_1));

            ggml_tensor* ff_in = ggml_layer_norm_affine(ctx, x, lw.norm2_w, lw.norm2_b, 1.0e-5F);
            ggml_tensor* ff_h = ggml_exact_gelu_tanh(
                ctx, ggml_mul_mat_f32(ctx, lw.linear1, ff_in, no_mmf), fused);
            ggml_tensor* ff_out = ggml_mul_mat_f32(ctx, lw.linear2, ff_h, no_mmf);
            x = ggml_add(ctx, x, ggml_mul(ctx, ff_out, lw.layer_scale_2));

            if ((capture_first || capture_second) &&
                layer < static_cast<int>(captured_mimi_layers.size())) {
                ggml_set_output(x);
                captured_mimi_layers[static_cast<std::size_t>(layer)] = x;
            }

            // Expand layer output first, then copy newest `next_cached` KV frames into dst_slot.
            ggml_build_forward_expand(graph, x);
            if (next_cached > 0) {
                ggml_tensor* k_keep = ggml_view_3d(
                    ctx, src_k, mimi_head_dim, next_cached, mimi_heads,
                    src_k->nb[1], src_k->nb[2],
                    static_cast<std::size_t>(keep_start) * src_k->nb[1]);
                ggml_tensor* k_next = ggml_view_3d(
                    ctx, dst_k, mimi_head_dim, next_cached, mimi_heads,
                    dst_k->nb[1], dst_k->nb[2], 0);
                ggml_tensor* v_keep = ggml_view_3d(
                    ctx, src_v, next_cached, mimi_head_dim, mimi_heads,
                    src_v->nb[1], src_v->nb[2],
                    static_cast<std::size_t>(keep_start) * src_v->nb[0]);
                ggml_tensor* v_next = ggml_view_3d(
                    ctx, dst_v, next_cached, mimi_head_dim, mimi_heads,
                    dst_v->nb[1], dst_v->nb[2], 0);
                ggml_build_forward_expand(graph, ggml_cpy(ctx, k_keep, k_next));
                ggml_build_forward_expand(graph, ggml_cpy(ctx, v_keep, v_next));
            }
        }

        // Stage B: Entire 11-layer SEANet Decoder inside the SAME GGML graph!
        ggml_tensor* h = ggml_streaming_conv1d(
            ctx, graph, x, mimi_dec_conv0.weight, mimi_dec_conv0.bias,
            rt.dec_conv0_prev, mimi_dec_conv0.kernel, mimi_dec_conv0.stride, fused, no_mmf);
        h = ggml_elu(ctx, h);

        h = ggml_streaming_convtranspose1d(
            ctx, graph, h, mimi_dec_convtr0.weight, mimi_dec_convtr0.bias,
            rt.dec_convtr0_partial, mimi_dec_convtr0.kernel, mimi_dec_convtr0.stride, fused, no_mmf);
        h = build_seanet_resblock(
            ctx, graph, h, mimi_dec_res0_0, rt.dec_res0_0_prev,
            mimi_dec_res0_1, rt.dec_res0_1_prev, fused, no_mmf);
        h = ggml_elu(ctx, h);

        h = ggml_streaming_convtranspose1d(
            ctx, graph, h, mimi_dec_convtr1.weight, mimi_dec_convtr1.bias,
            rt.dec_convtr1_partial, mimi_dec_convtr1.kernel, mimi_dec_convtr1.stride, fused, no_mmf);
        h = build_seanet_resblock(
            ctx, graph, h, mimi_dec_res1_0, rt.dec_res1_0_prev,
            mimi_dec_res1_1, rt.dec_res1_1_prev, fused, no_mmf);
        h = ggml_elu(ctx, h);

        h = ggml_streaming_convtranspose1d(
            ctx, graph, h, mimi_dec_convtr2.weight, mimi_dec_convtr2.bias,
            rt.dec_convtr2_partial, mimi_dec_convtr2.kernel, mimi_dec_convtr2.stride, fused, no_mmf);
        h = build_seanet_resblock(
            ctx, graph, h, mimi_dec_res2_0, rt.dec_res2_0_prev,
            mimi_dec_res2_1, rt.dec_res2_1_prev, fused, no_mmf);
        h = ggml_elu(ctx, h);

        ggml_tensor* pcm = ggml_streaming_conv1d(
            ctx, graph, h, mimi_dec_conv_final.weight, mimi_dec_conv_final.bias,
            rt.dec_conv_final_prev, mimi_dec_conv_final.kernel, mimi_dec_conv_final.stride, fused, no_mmf);
        ggml_set_output(pcm);
        ggml_build_forward_expand(graph, pcm);

        if (!ggml_gallocr_alloc_graph(rt.mimi_dec_exec.allocr(), graph)) {
            throw std::runtime_error("Could not allocate Mimi decoder graph.");
        }

        ggml_backend_tensor_set(x_in, rt.upsampled.data(), 0, ggml_nbytes(x_in));

        fill_rope_cos_sin(
            mimi_head_dim, rt.mimi_offset, frames, 10000.0F,
            rt.mimi_rope_cos, rt.mimi_rope_sin);
        ggml_backend_tensor_set(cos_in, rt.mimi_rope_cos.data(), 0, ggml_nbytes(cos_in));
        ggml_backend_tensor_set(sin_in, rt.mimi_rope_sin.data(), 0, ggml_nbytes(sin_in));

        rt.mimi_mask_vals.assign(
            static_cast<std::size_t>(total_kv) * frames,
            -std::numeric_limits<float>::infinity());
        for (int f = 0; f < frames; ++f) {
            const int q_pos = cached_len + f;
            const int first_valid = std::max(0, q_pos - (mimi_ctx - 1));
            float* row = rt.mimi_mask_vals.data() + static_cast<std::size_t>(f) * total_kv;
            for (int j = first_valid; j <= q_pos; ++j) {
                row[j] = 0.0F;
            }
        }
        ggml_backend_tensor_set(mask_in, rt.mimi_mask_vals.data(), 0, ggml_nbytes(mask_in));

        const auto graph_started = std::chrono::steady_clock::now();
        if (compute_graph(rt.mimi_backend(), graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Mimi decoder graph execution failed.");
        }
        const double graph_elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - graph_started).count();

        if (telemetry != nullptr) {
            telemetry->mimi_decoder_seconds += graph_elapsed;
            if (capture_first) {
                telemetry->mimi_transformer_frames = static_cast<std::size_t>(frames);
                telemetry->mimi_transformer_hidden_size = static_cast<std::size_t>(mimi_hidden);
                for (int l = 0; l < 2; ++l) {
                    if (captured_mimi_layers[static_cast<std::size_t>(l)] != nullptr) {
                        auto& dst = telemetry->mimi_transformer_layer_outputs[static_cast<std::size_t>(l)];
                        dst.resize(static_cast<std::size_t>(frames) * mimi_hidden);
                        ggml_backend_tensor_get(
                            captured_mimi_layers[static_cast<std::size_t>(l)],
                            dst.data(),
                            0,
                            dst.size() * sizeof(float));
                    }
                }
                ++telemetry->mimi_transformer_capture_call_count;
            } else if (capture_second) {
                telemetry->mimi_transformer_second_call_frames = static_cast<std::size_t>(frames);
                telemetry->mimi_transformer_hidden_size = static_cast<std::size_t>(mimi_hidden);
                for (int l = 0; l < 2; ++l) {
                    if (captured_mimi_layers[static_cast<std::size_t>(l)] != nullptr) {
                        auto& dst = telemetry->mimi_transformer_second_call_layer_outputs[static_cast<std::size_t>(l)];
                        dst.resize(static_cast<std::size_t>(frames) * mimi_hidden);
                        ggml_backend_tensor_get(
                            captured_mimi_layers[static_cast<std::size_t>(l)],
                            dst.data(),
                            0,
                            dst.size() * sizeof(float));
                    }
                }
                ++telemetry->mimi_transformer_capture_call_count;
            }
        }

        rt.mimi_offset += frames;
        rt.mimi_kv_slot = dst_slot;

        std::vector<float> audio(static_cast<std::size_t>(ggml_nelements(pcm)));
        ggml_backend_tensor_get(pcm, audio.data(), 0, ggml_nbytes(pcm));
        return audio;
    }

    std::vector<float> mimi_decode(
        SessionRuntimeState& rt,
        const std::vector<float>& latent,
        TelemetryCounters* telemetry) const {
        return mimi_decode_batch(rt, std::span<const std::vector<float>>(&latent, 1), telemetry);
    }

    // =========================================================================
    // Mimi Encoder & Voice Cloning (GGML-accelerated SEANet + Transformer + FlowLM)
    // =========================================================================

    std::vector<float> run_ggml_encoder_conv1d(
        GgmlGraphExecutor& exec,
        const StagedConv1d& spec,
        const float* input,
        int input_frames) const {
        if (input_frames <= 0 || (input_frames % spec.stride) != 0) {
            throw std::runtime_error("Encoder Conv1d input length is not aligned to stride.");
        }
        const int prev_frames = spec.kernel - spec.stride;
        ggml_init_params params{};
        params.mem_size = exec.meta_size();
        params.mem_buffer = exec.meta_data();
        params.no_alloc = true;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_guard(
            ggml_init(params), ggml_free);
        ggml_context* ctx = ctx_guard.get();
        ggml_cgraph* graph = ggml_new_graph_custom(ctx, 256, false);

        ggml_tensor* x_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, spec.in_channels, input_frames);
        ggml_tensor* prev_in = prev_frames > 0
            ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, spec.in_channels, prev_frames)
            : nullptr;

        // Pass graph = nullptr so we don't emit a redundant state-update copy.
        ggml_tensor* out = ggml_streaming_conv1d(
            ctx, nullptr, x_in, spec.weight, spec.bias, prev_in,
            spec.kernel, spec.stride, use_cpu_fused(), avoid_cuda_mmf());
        ggml_set_output(out);
        ggml_build_forward_expand(graph, out);

        if (!ggml_gallocr_alloc_graph(exec.allocr(), graph)) {
            throw std::runtime_error("Could not allocate encoder Conv1d graph.");
        }

        ggml_backend_tensor_set(x_in, input, 0, ggml_nbytes(x_in));
        if (prev_in != nullptr) {
            std::vector<float> prev_data(
                static_cast<std::size_t>(prev_frames) * spec.in_channels, 0.0F);
            if (spec.replicate_first) {
                for (int f = 0; f < prev_frames; ++f) {
                    std::memcpy(
                        prev_data.data() + static_cast<std::size_t>(f) * spec.in_channels,
                        input,
                        static_cast<std::size_t>(spec.in_channels) * sizeof(float));
                }
            }
            ggml_backend_tensor_set(prev_in, prev_data.data(), 0, ggml_nbytes(prev_in));
        }

        if (compute_graph(compute_backend_handle, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Encoder Conv1d graph execution failed.");
        }

        std::vector<float> output(static_cast<std::size_t>(ggml_nelements(out)));
        ggml_backend_tensor_get(out, output.data(), 0, ggml_nbytes(out));
        return output;
    }

    void run_ggml_encoder_resblock(
        GgmlGraphExecutor& exec,
        std::vector<float>& block,
        const StagedConv1d& c0,
        const StagedConv1d& c1) const {
        std::vector<float> residual = block;
        elu(block.data(), block.size());
        std::vector<float> hidden = run_ggml_encoder_conv1d(
            exec, c0, block.data(), checked_frame_count(block.size(), c0.in_channels));
        elu(hidden.data(), hidden.size());
        std::vector<float> out = run_ggml_encoder_conv1d(
            exec, c1, hidden.data(), checked_frame_count(hidden.size(), c1.in_channels));
        for (std::size_t i = 0; i < out.size(); ++i) {
            block[i] = residual[i] + out[i];
        }
    }

    void run_mimi_encoder_transformer(
        GgmlGraphExecutor& exec,
        std::vector<float>& hidden) const {
        if (mimi_encoder_layers.empty()) {
            return;
        }
        const int enc_hidden = config.mimi_encoder_d_model;
        const int enc_heads = config.mimi_encoder_num_heads;
        const int enc_head_dim = config.mimi_encoder_head_dim;
        const int enc_ctx = config.mimi_encoder_context;
        const int frames = checked_frame_count(hidden.size(), enc_hidden);
        if (frames <= 0) {
            return;
        }

        ggml_init_params params{};
        params.mem_size = exec.meta_size();
        params.mem_buffer = exec.meta_data();
        params.no_alloc = true;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_guard(
            ggml_init(params), ggml_free);
        ggml_context* ctx = ctx_guard.get();
        ggml_cgraph* graph = ggml_new_graph_custom(ctx, kMimiGraphNodes, false);

        ggml_tensor* x_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, enc_hidden, frames);
        ggml_tensor* cos_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, enc_head_dim / 2, 1, frames);
        ggml_tensor* sin_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, enc_head_dim / 2, 1, frames);
        ggml_tensor* mask_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, frames, frames);
        const float attn_scale = 1.0F / std::sqrt(static_cast<float>(enc_head_dim));

        ggml_tensor* x = x_in;
        const bool fused = use_cpu_fused();
        const bool no_mmf = avoid_cuda_mmf();
        for (int layer = 0; layer < static_cast<int>(mimi_encoder_layers.size()); ++layer) {
            const auto& lw = mimi_encoder_layers[static_cast<std::size_t>(layer)];
            ggml_tensor* h = ggml_layer_norm_affine(ctx, x, lw.norm1_w, lw.norm1_b, 1.0e-5F);
            ggml_tensor* qkv = ggml_mul_mat_f32(ctx, lw.in_proj, h, no_mmf);

            ggml_tensor* q_3d = ggml_cont_3d(
                ctx, ggml_view_2d(ctx, qkv, enc_hidden, frames, qkv->nb[1], 0),
                enc_head_dim, enc_heads, frames);
            ggml_tensor* k_3d = ggml_cont_3d(
                ctx,
                ggml_view_2d(
                    ctx, qkv, enc_hidden, frames, qkv->nb[1],
                    static_cast<std::size_t>(enc_hidden) * sizeof(float)),
                enc_head_dim, enc_heads, frames);
            ggml_tensor* v_3d = ggml_cont_3d(
                ctx,
                ggml_view_2d(
                    ctx, qkv, enc_hidden, frames, qkv->nb[1],
                    static_cast<std::size_t>(enc_hidden) * 2U * sizeof(float)),
                enc_head_dim, enc_heads, frames);

            ggml_tensor* q_rope = ggml_exact_rope(ctx, q_3d, cos_in, sin_in, fused);
            ggml_tensor* k_rope = ggml_exact_rope(ctx, k_3d, cos_in, sin_in, fused);

            ggml_tensor* q_perm = ggml_cont(ctx, ggml_permute(ctx, q_rope, 0, 2, 1, 3));
            ggml_tensor* k_perm = ggml_cont(ctx, ggml_permute(ctx, k_rope, 0, 2, 1, 3));
            ggml_tensor* v_perm = ggml_cont(ctx, ggml_permute(ctx, v_3d, 1, 2, 0, 3));

            ggml_tensor* scores = ggml_mul_mat_f32(ctx, k_perm, q_perm, no_mmf);
            ggml_tensor* probs = ggml_soft_max_ext(ctx, scores, mask_in, attn_scale, 0.0F);
            ggml_tensor* att = ggml_mul_mat_f32(ctx, v_perm, probs, no_mmf);
            ggml_tensor* att_2d = ggml_cont_2d(
                ctx, ggml_permute(ctx, att, 0, 2, 1, 3), enc_hidden, frames);

            ggml_tensor* att_out = ggml_mul_mat_f32(ctx, lw.out_proj, att_2d, no_mmf);
            x = ggml_add(ctx, x, ggml_mul(ctx, att_out, lw.layer_scale_1));

            ggml_tensor* ff_in = ggml_layer_norm_affine(ctx, x, lw.norm2_w, lw.norm2_b, 1.0e-5F);
            ggml_tensor* ff_h = ggml_exact_gelu_tanh(
                ctx, ggml_mul_mat_f32(ctx, lw.linear1, ff_in, no_mmf), fused);
            ggml_tensor* ff_out = ggml_mul_mat_f32(ctx, lw.linear2, ff_h, no_mmf);
            x = ggml_add(ctx, x, ggml_mul(ctx, ff_out, lw.layer_scale_2));
        }

        ggml_set_output(x);
        ggml_build_forward_expand(graph, x);
        if (!ggml_gallocr_alloc_graph(exec.allocr(), graph)) {
            throw std::runtime_error("Could not allocate Mimi encoder transformer graph.");
        }

        ggml_backend_tensor_set(x_in, hidden.data(), 0, ggml_nbytes(x_in));
        std::vector<float> rope_cos;
        std::vector<float> rope_sin;
        fill_rope_cos_sin(enc_head_dim, 0, frames, 10000.0F, rope_cos, rope_sin);
        ggml_backend_tensor_set(cos_in, rope_cos.data(), 0, ggml_nbytes(cos_in));
        ggml_backend_tensor_set(sin_in, rope_sin.data(), 0, ggml_nbytes(sin_in));

        std::vector<float> mask_vals(
            static_cast<std::size_t>(frames) * frames,
            -std::numeric_limits<float>::infinity());
        for (int qf = 0; qf < frames; ++qf) {
            const int first_f = std::max(0, qf - enc_ctx + 1);
            float* row = mask_vals.data() + static_cast<std::size_t>(qf) * frames;
            for (int kf = first_f; kf <= qf; ++kf) {
                row[kf] = 0.0F;
            }
        }
        ggml_backend_tensor_set(mask_in, mask_vals.data(), 0, ggml_nbytes(mask_in));

        if (compute_graph(compute_backend_handle, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Mimi encoder transformer graph execution failed.");
        }
        ggml_backend_tensor_get(x, hidden.data(), 0, ggml_nbytes(x));
    }

    VoiceState clone_voice(
        std::span<const float> mono_pcm,
        std::uint32_t sample_rate,
        const VoiceCloneOptions& options) {
        if (!config.has_voice_cloning) {
            throw std::runtime_error(
                "Loaded Pocket TTS model does not include voice-cloning weights.");
        }
        if (sample_rate == 0U) {
            throw std::invalid_argument("Voice sample rate must be positive.");
        }
        if (!options.resample_to_model_rate && sample_rate != config.sample_rate) {
            throw std::invalid_argument(
                "Voice cloning requires mono PCM at " +
                std::to_string(config.sample_rate) + " Hz.");
        }
        if (mono_pcm.empty()) {
            throw std::invalid_argument(
                "Voice cloning requires non-empty mono PCM.");
        }
        for (const float sample : mono_pcm) {
            if (!std::isfinite(sample) || sample < -1.0F || sample > 1.0F) {
                throw std::invalid_argument(
                    "Voice PCM samples must be finite and in [-1, 1].");
            }
        }

        const int threads = resolve_cpu_thread_count(0);
        thread_policy_guard guard(acquire_cpu_threadpool(threads));

        std::vector<float> audio =
            condition_voice_prompt(mono_pcm, sample_rate, config.sample_rate, options);
        const std::size_t frame_sz = static_cast<std::size_t>(config.samples_per_frame);
        const std::size_t rem = audio.size() % frame_sz;
        if (rem != 0) {
            audio.resize(audio.size() + (frame_sz - rem), 0.0F);
        }

        GgmlGraphExecutor enc_exec;
        enc_exec.initialize(compute_backend_handle, 4U * 1024U * 1024U);

        std::vector<float> hidden = run_ggml_encoder_conv1d(
            enc_exec, mimi_enc_conv0, audio.data(), checked_frame_count(audio.size(), 1));
        run_ggml_encoder_resblock(enc_exec, hidden, mimi_enc_res0_0, mimi_enc_res0_1);
        elu(hidden.data(), hidden.size());

        std::vector<float> stage1 = run_ggml_encoder_conv1d(
            enc_exec, mimi_enc_conv3, hidden.data(),
            checked_frame_count(hidden.size(), mimi_enc_conv3.in_channels));
        run_ggml_encoder_resblock(enc_exec, stage1, mimi_enc_res1_0, mimi_enc_res1_1);
        elu(stage1.data(), stage1.size());

        std::vector<float> stage2 = run_ggml_encoder_conv1d(
            enc_exec, mimi_enc_conv6, stage1.data(),
            checked_frame_count(stage1.size(), mimi_enc_conv6.in_channels));
        run_ggml_encoder_resblock(enc_exec, stage2, mimi_enc_res2_0, mimi_enc_res2_1);
        elu(stage2.data(), stage2.size());

        std::vector<float> stage3 = run_ggml_encoder_conv1d(
            enc_exec, mimi_enc_conv9, stage2.data(),
            checked_frame_count(stage2.size(), mimi_enc_conv9.in_channels));
        elu(stage3.data(), stage3.size());

        std::vector<float> encoded = run_ggml_encoder_conv1d(
            enc_exec, mimi_enc_conv11, stage3.data(),
            checked_frame_count(stage3.size(), mimi_enc_conv11.in_channels));

        run_mimi_encoder_transformer(enc_exec, encoded);

        std::vector<float> downsampled = run_ggml_encoder_conv1d(
            enc_exec, mimi_enc_downsample, encoded.data(),
            checked_frame_count(encoded.size(), mimi_enc_downsample.in_channels));

        const int ds_dim = config.mimi_downsample_out_dim;
        const int encoded_frames = checked_frame_count(downsampled.size(), ds_dim);
        const int bos_frames = config.insert_bos_before_voice ? 1 : 0;
        const int prompt_frames = bos_frames + encoded_frames;
        if (prompt_frames >= kMaxFlowCacheSize) {
            throw std::length_error("Voice prompt exceeds maximum Flow LM cache capacity.");
        }

        const int hidden_dim = config.flow_d_model;
        std::vector<float> conditioning(static_cast<std::size_t>(prompt_frames) * hidden_dim);
        if (config.insert_bos_before_voice) {
            std::memcpy(
                conditioning.data(),
                flow_bos_before_voice.data(),
                static_cast<std::size_t>(hidden_dim) * sizeof(float));
        }
        for (int frame = 0; frame < encoded_frames; ++frame) {
            mat_vec_f32(
                flow_speaker_proj_w.data(),
                downsampled.data() + static_cast<std::size_t>(frame) * ds_dim,
                ds_dim,
                conditioning.data() + static_cast<std::size_t>(bos_frames + frame) * hidden_dim,
                hidden_dim);
        }

        // Run the voice prompt through our whole-stage Flow LM prefill graph!
        SessionRuntimeState rt;
        rt.backend = compute_backend_handle;
        rt.allocate_flow_kv(
            prompt_frames, config.flow_num_layers, config.flow_kv_heads, config.flow_head_dim);
        rt.flow_lm_exec.initialize(compute_backend_handle, 4U * 1024U * 1024U);
        run_flow_lm_prefill_embeddings(rt, conditioning.data(), prompt_frames, nullptr);

        const int kv_heads = config.flow_kv_heads;
        const int head_dim = config.flow_head_dim;
        const std::size_t per_layer_floats =
            static_cast<std::size_t>(prompt_frames) * kv_heads * head_dim;

        VoiceState voice;
        voice.implementation_->num_layers = config.flow_num_layers;
        voice.implementation_->num_kv_heads = kv_heads;
        voice.implementation_->head_dim = head_dim;
        voice.implementation_->cache_capacity = prompt_frames;
        voice.implementation_->cache_k.assign(
            static_cast<std::size_t>(config.flow_num_layers),
            std::vector<float>(per_layer_floats, 0.0F));
        voice.implementation_->cache_v.assign(
            static_cast<std::size_t>(config.flow_num_layers),
            std::vector<float>(per_layer_floats, 0.0F));

        std::vector<float> tmp_k(static_cast<std::size_t>(prompt_frames) * head_dim);
        std::vector<float> tmp_v(static_cast<std::size_t>(prompt_frames));
        for (int layer = 0; layer < config.flow_num_layers; ++layer) {
            ggml_tensor* src_k = rt.flow_kv_k[static_cast<std::size_t>(layer)];
            ggml_tensor* src_v = rt.flow_kv_v[static_cast<std::size_t>(layer)];
            auto& dst_k = voice.implementation_->cache_k[static_cast<std::size_t>(layer)];
            auto& dst_v = voice.implementation_->cache_v[static_cast<std::size_t>(layer)];
            for (int h = 0; h < kv_heads; ++h) {
                ggml_backend_tensor_get(
                    src_k, tmp_k.data(),
                    static_cast<std::size_t>(h) * src_k->nb[2],
                    tmp_k.size() * sizeof(float));
                for (int t = 0; t < prompt_frames; ++t) {
                    std::memcpy(
                        dst_k.data() + (static_cast<std::size_t>(t) * kv_heads + h) * head_dim,
                        tmp_k.data() + static_cast<std::size_t>(t) * head_dim,
                        static_cast<std::size_t>(head_dim) * sizeof(float));
                }
                for (int d = 0; d < head_dim; ++d) {
                    ggml_backend_tensor_get(
                        src_v, tmp_v.data(),
                        static_cast<std::size_t>(h) * src_v->nb[2] +
                            static_cast<std::size_t>(d) * src_v->nb[1],
                        tmp_v.size() * sizeof(float));
                    for (int t = 0; t < prompt_frames; ++t) {
                        dst_v[(static_cast<std::size_t>(t) * kv_heads + h) * head_dim + d] =
                            tmp_v[static_cast<std::size_t>(t)];
                    }
                }
            }
        }

        voice.implementation_->offset = prompt_frames;
        voice.implementation_->model_fingerprint = model_fingerprint;
        voice.implementation_->state_fingerprint = stable_voice_fingerprint(
            model_fingerprint,
            voice.implementation_->cache_k,
            voice.implementation_->cache_v,
            prompt_frames,
            kv_heads,
            head_dim);
        return voice;
    }

    template <typename TensorReader>
    VoiceState parse_voice_state(
        const safetensor_file& file,
        TensorReader&& read_tensor) const {
        std::string saved_model_fingerprint;
        std::string saved_state_fingerprint;
        {
            std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> document(
                yyjson_read(file.header.data(), file.header.size(), YYJSON_READ_NOFLAG),
                &yyjson_doc_free);
            if (!document) {
                throw std::runtime_error("Voice Safetensors header is invalid JSON.");
            }
            const auto* root = yyjson_doc_get_root(document.get());
            const auto* metadata = yyjson_obj_get(root, "__metadata__");
            if (yyjson_is_obj(metadata)) {
                const auto* mf = yyjson_obj_get(metadata, "pocket_tts_model_fingerprint");
                if (yyjson_is_str(mf)) {
                    saved_model_fingerprint = yyjson_get_str(mf);
                }
                const auto* sf = yyjson_obj_get(metadata, "pocket_tts_state_fingerprint");
                if (yyjson_is_str(sf)) {
                    saved_state_fingerprint = yyjson_get_str(sf);
                }
            }
        }

        if (!saved_model_fingerprint.empty() && saved_model_fingerprint != model_fingerprint) {
            throw std::runtime_error("Voice state was created for a different model.");
        }

        VoiceState voice;
        voice.implementation_->num_layers = config.flow_num_layers;
        voice.implementation_->num_kv_heads = config.flow_kv_heads;
        voice.implementation_->head_dim = config.flow_head_dim;
        voice.implementation_->cache_k.resize(static_cast<std::size_t>(config.flow_num_layers));
        voice.implementation_->cache_v.resize(static_cast<std::size_t>(config.flow_num_layers));

        std::int64_t loaded_offset = -1;
        for (int layer = 0; layer < config.flow_num_layers; ++layer) {
            const std::string base =
                "transformer.layers." + std::to_string(layer) + ".self_attn.";
            std::vector<std::uint64_t> cache_shape;
            std::string cache_dtype;
            const std::vector<float> cache =
                read_tensor(base + "cache", cache_shape, cache_dtype);
            if (cache_shape.size() != 5 ||
                cache_shape[0] != 2 ||
                cache_shape[1] != 1 ||
                cache_shape[3] != static_cast<std::uint64_t>(config.flow_kv_heads) ||
                cache_shape[4] != static_cast<std::uint64_t>(config.flow_head_dim)) {
                throw std::runtime_error("Voice cache shape does not match loaded model.");
            }
            const std::int64_t cache_len = static_cast<std::int64_t>(cache_shape[2]);
            if (cache_len <= 0 || cache_len >= kMaxFlowCacheSize) {
                throw std::runtime_error("Voice cache length exceeds supported capacity.");
            }

            std::vector<std::uint64_t> offset_shape;
            std::string offset_dtype;
            std::vector<float> offset_values;
            std::int64_t offset = cache_len;
            try {
                offset_values = read_tensor(base + "offset", offset_shape, offset_dtype);
                if (offset_shape != std::vector<std::uint64_t>{1} ||
                    offset_dtype != "I64" ||
                    offset_values.size() != 1 ||
                    !std::isfinite(offset_values.front()) ||
                    std::trunc(offset_values.front()) != offset_values.front()) {
                    throw std::runtime_error("Voice offset tensor is invalid.");
                }
                offset = static_cast<std::int64_t>(offset_values.front());
            } catch (const std::runtime_error& err) {
                const std::string msg = err.what();
                if (msg.find("Voice tensor not found:") == std::string::npos) {
                    throw;
                }
                offset = cache_len;
            }

            if (offset < 0 || offset > cache_len ||
                (loaded_offset >= 0 && loaded_offset != offset)) {
                throw std::runtime_error("Voice offset is inconsistent with cache shape.");
            }
            loaded_offset = offset;

            const std::size_t per_side =
                static_cast<std::size_t>(cache_len) *
                static_cast<std::size_t>(config.flow_kv_heads) *
                static_cast<std::size_t>(config.flow_head_dim);
            const std::size_t used_floats =
                static_cast<std::size_t>(offset) *
                static_cast<std::size_t>(config.flow_kv_heads) *
                static_cast<std::size_t>(config.flow_head_dim);
            voice.implementation_->cache_k[static_cast<std::size_t>(layer)].assign(
                cache.begin(), cache.begin() + static_cast<std::ptrdiff_t>(used_floats));
            voice.implementation_->cache_v[static_cast<std::size_t>(layer)].assign(
                cache.begin() + static_cast<std::ptrdiff_t>(per_side),
                cache.begin() + static_cast<std::ptrdiff_t>(per_side + used_floats));
        }

        if (loaded_offset < 0) {
            throw std::runtime_error("Voice offset is invalid.");
        }
        voice.implementation_->cache_capacity = static_cast<int>(loaded_offset);
        voice.implementation_->offset = loaded_offset;
        voice.implementation_->model_fingerprint = model_fingerprint;
        voice.implementation_->state_fingerprint = stable_voice_fingerprint(
            model_fingerprint,
            voice.implementation_->cache_k,
            voice.implementation_->cache_v,
            loaded_offset,
            config.flow_kv_heads,
            config.flow_head_dim);
        if (!saved_state_fingerprint.empty() &&
            saved_state_fingerprint != voice.implementation_->state_fingerprint) {
            throw std::runtime_error("Voice state fingerprint is invalid.");
        }
        return voice;
    }

    VoiceState read_voice_state(const std::filesystem::path& voice_path) const {
        std::ifstream header_input;
        const safetensor_file file = read_safetensor_header(voice_path, header_input);
        return parse_voice_state(
            file,
            [&](const std::string& name,
                std::vector<std::uint64_t>& shape,
                std::string& dtype) {
                return read_safetensor_tensor(voice_path, file, name, shape, dtype);
            });
    }

    VoiceState read_voice_state_from_memory(std::span<const std::uint8_t> voice_bytes) const {
        const safetensor_file file = read_safetensor_header_from_memory(voice_bytes);
        return parse_voice_state(
            file,
            [&](const std::string& name,
                std::vector<std::uint64_t>& shape,
                std::string& dtype) {
                return read_safetensor_tensor_from_memory(
                    voice_bytes, file, name, shape, dtype);
            });
    }

    void save_voice_state(
        const VoiceState& voice,
        const std::filesystem::path& output_path) const {
        if (voice.implementation_->model_fingerprint != model_fingerprint ||
            voice.implementation_->state_fingerprint.empty()) {
            throw std::invalid_argument(
                "VoiceState does not belong to the loaded model.");
        }
        if (output_path.empty()) {
            throw std::invalid_argument("Voice output path must not be empty.");
        }
        const std::int64_t offset = voice.implementation_->offset;
        const std::size_t per_side_floats =
            static_cast<std::size_t>(offset) *
            static_cast<std::size_t>(config.flow_kv_heads) *
            static_cast<std::size_t>(config.flow_head_dim);
        const std::size_t cache_bytes = per_side_floats * 2U * sizeof(float);

        yyjson_mut_doc* doc = yyjson_mut_doc_new(nullptr);
        if (doc == nullptr) {
            throw std::runtime_error("Could not allocate voice Safetensors JSON.");
        }
        std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)> doc_guard(
            doc, &yyjson_mut_doc_free);
        yyjson_mut_val* root = yyjson_mut_obj(doc);
        yyjson_mut_doc_set_root(doc, root);

        yyjson_mut_val* meta = yyjson_mut_obj(doc);
        yyjson_mut_obj_add_strcpy(doc, meta, "pocket_tts_model_fingerprint", model_fingerprint.c_str());
        yyjson_mut_obj_add_strcpy(
            doc, meta, "pocket_tts_state_fingerprint",
            voice.implementation_->state_fingerprint.c_str());
        yyjson_mut_obj_add_val(doc, root, "__metadata__", meta);

        std::uint64_t data_offset = 0;
        for (int layer = 0; layer < config.flow_num_layers; ++layer) {
            const std::string cache_key =
                "transformer.layers." + std::to_string(layer) + ".self_attn.cache";
            yyjson_mut_val* cache_obj = yyjson_mut_obj(doc);
            yyjson_mut_obj_add_str(doc, cache_obj, "dtype", "F32");
            yyjson_mut_val* shape = yyjson_mut_arr(doc);
            yyjson_mut_arr_add_uint(doc, shape, 2);
            yyjson_mut_arr_add_uint(doc, shape, 1);
            yyjson_mut_arr_add_uint(doc, shape, static_cast<std::uint64_t>(offset));
            yyjson_mut_arr_add_uint(doc, shape, static_cast<std::uint64_t>(config.flow_kv_heads));
            yyjson_mut_arr_add_uint(doc, shape, static_cast<std::uint64_t>(config.flow_head_dim));
            yyjson_mut_obj_add_val(doc, cache_obj, "shape", shape);
            yyjson_mut_val* range = yyjson_mut_arr(doc);
            yyjson_mut_arr_add_uint(doc, range, data_offset);
            data_offset += cache_bytes;
            yyjson_mut_arr_add_uint(doc, range, data_offset);
            yyjson_mut_obj_add_val(doc, cache_obj, "data_offsets", range);
            yyjson_mut_obj_add(
                root, yyjson_mut_strcpy(doc, cache_key.c_str()), cache_obj);

            const std::string offset_key =
                "transformer.layers." + std::to_string(layer) + ".self_attn.offset";
            yyjson_mut_val* off_obj = yyjson_mut_obj(doc);
            yyjson_mut_obj_add_str(doc, off_obj, "dtype", "I64");
            yyjson_mut_val* off_shape = yyjson_mut_arr(doc);
            yyjson_mut_arr_add_uint(doc, off_shape, 1);
            yyjson_mut_obj_add_val(doc, off_obj, "shape", off_shape);
            yyjson_mut_val* off_range = yyjson_mut_arr(doc);
            yyjson_mut_arr_add_uint(doc, off_range, data_offset);
            data_offset += sizeof(std::int64_t);
            yyjson_mut_arr_add_uint(doc, off_range, data_offset);
            yyjson_mut_obj_add_val(doc, off_obj, "data_offsets", off_range);
            yyjson_mut_obj_add(
                root, yyjson_mut_strcpy(doc, offset_key.c_str()), off_obj);
        }

        std::size_t json_len = 0;
        char* json_raw = yyjson_mut_write(doc, YYJSON_WRITE_NOFLAG, &json_len);
        if (json_raw == nullptr) {
            throw std::runtime_error("Could not serialize voice Safetensors header.");
        }
        std::unique_ptr<char, decltype(&std::free)> json_guard(json_raw, &std::free);

        std::filesystem::path temp_path = output_path;
        temp_path += ".tmp";
        if (output_path.has_parent_path()) {
            std::filesystem::create_directories(output_path.parent_path());
        }

        std::ofstream out(temp_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("Could not create temporary voice output file.");
        }
        write_u64_le(out, static_cast<std::uint64_t>(json_len));
        out.write(json_raw, static_cast<std::streamsize>(json_len));
        for (int layer = 0; layer < config.flow_num_layers; ++layer) {
            out.write(
                reinterpret_cast<const char*>(
                    voice.implementation_->cache_k[static_cast<std::size_t>(layer)].data()),
                static_cast<std::streamsize>(per_side_floats * sizeof(float)));
            out.write(
                reinterpret_cast<const char*>(
                    voice.implementation_->cache_v[static_cast<std::size_t>(layer)].data()),
                static_cast<std::streamsize>(per_side_floats * sizeof(float)));
            out.write(
                reinterpret_cast<const char*>(&offset),
                static_cast<std::streamsize>(sizeof(std::int64_t)));
        }
        out.close();
        if (!out) {
            std::error_code ec;
            std::filesystem::remove(temp_path, ec);
            throw std::runtime_error("Failed writing voice state file.");
        }

        std::error_code ec;
        if (std::filesystem::exists(output_path, ec)) {
            std::filesystem::remove(output_path, ec);
        }
        std::filesystem::rename(temp_path, output_path, ec);
        if (ec) {
            std::error_code rm_ec;
            std::filesystem::remove(temp_path, rm_ec);
            throw std::runtime_error("Could not finalize voice output file: " + ec.message());
        }
    }

    std::vector<std::pair<std::string, std::string>> effective_replace_characters(
        const GenerationOptions& options) const {
        if (!options.replace_characters.empty()) {
            return options.replace_characters;
        }
        const std::string& lang =
            !options.language.empty() ? options.language : config.language;
        return default_replace_characters_for_language(lang);
    }

    bool effective_remove_semicolons(const GenerationOptions& options) const {
        if (options.remove_semicolons) {
            return true;
        }
        if (!options.language.empty()) {
            return default_remove_semicolons_for_language(options.language);
        }
        return config.default_remove_semicolons;
    }

    // Prepares Flow LM + Mimi for a text chunk, optionally teacher-forcing the
    // previous chunk's text + latents and warming up Mimi on the trailing frames.
    bool prepare_chunk_runtime(
        SessionRuntimeState& rt,
        const VoiceState& voice,
        const std::string& raw_chunk,
        const std::string& prev_raw_chunk,
        const std::vector<std::vector<float>>& prev_chunk_latents,
        const GenerationOptions& options,
        std::vector<float>& out_first_latent,
        std::size_t& out_frames_after_eos,
        bool& out_apply_fade_in,
        TelemetryCounters* telemetry) const {
        const auto replace_chars = effective_replace_characters(options);
        const bool remove_semi = effective_remove_semicolons(options);

        const std::string norm_current = normalize_text(
            raw_chunk,
            remove_semi,
            options.append_terminal_punctuation,
            options.capitalize_first_letter,
            options.pad_with_spaces_for_short_inputs,
            replace_chars);
        const std::vector<int> current_tokens = tokenizer.encode(norm_current);
        if (current_tokens.empty()) {
            return false;
        }

        out_frames_after_eos = options.frames_after_eos.has_value()
                                   ? *options.frames_after_eos
                                   : default_frames_after_eos_for_text(norm_current);

        bool use_teacher_force =
            options.teacher_force_previous_chunk &&
            !prev_raw_chunk.empty() &&
            !prev_chunk_latents.empty();

        std::vector<int> prompt_tokens = current_tokens;
        if (use_teacher_force) {
            const std::string combined_text = normalize_text(
                prev_raw_chunk + " " + raw_chunk,
                remove_semi,
                options.append_terminal_punctuation,
                options.capitalize_first_letter,
                options.pad_with_spaces_for_short_inputs,
                replace_chars);
            const std::vector<int> combined_tokens = tokenizer.encode(combined_text);
            const std::size_t needed =
                static_cast<std::size_t>(voice.implementation_->offset) +
                combined_tokens.size() +
                prev_chunk_latents.size() + 64U;
            if (!combined_tokens.empty() && needed <= static_cast<std::size_t>(kMaxFlowCacheSize)) {
                prompt_tokens = combined_tokens;
            } else {
                use_teacher_force = false;
            }
        }

        out_apply_fade_in = !use_teacher_force;

        reset_runtime_to_voice(rt, voice);
        const auto prompt_started = std::chrono::steady_clock::now();
        if (use_teacher_force) {
            prompt_text_with_forced_latents(rt, prompt_tokens, prev_chunk_latents, telemetry);
            out_first_latent = prev_chunk_latents.back();
        } else {
            prompt_text(rt, prompt_tokens, telemetry);
            out_first_latent.clear();
        }
        if (telemetry != nullptr) {
            telemetry->prompt_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - prompt_started).count();
        }

        // Warm up Mimi decoder on trailing forced frames (discarding warmup PCM)
        // so acoustic prosody & SEANet conv states cross the chunk boundary seamlessly.
        if (use_teacher_force) {
            const std::size_t n_warm = std::min(kDecoderWarmupFrames, prev_chunk_latents.size());
            const std::size_t start_idx = prev_chunk_latents.size() - n_warm;
            for (std::size_t i = start_idx; i < prev_chunk_latents.size(); ++i) {
                (void)mimi_decode(rt, prev_chunk_latents[i], nullptr);
            }
        }
        return true;
    }
};

// =============================================================================
// True Incremental Streaming GenerationSession
// =============================================================================

struct GenerationSession::implementation {
    Engine& engine;
    VoiceState voice;
    GenerationOptions options;
    SessionRuntimeState runtime;

    std::string pending_text;
    std::deque<std::string> queued_text_chunks;
    bool active_chunk = false;
    std::string active_raw_chunk;
    std::string previous_raw_chunk;
    std::vector<std::vector<float>> active_chunk_latents;
    std::vector<std::vector<float>> previous_chunk_latents;
    std::vector<float> previous_latent;
    std::size_t current_chunk_frames = 0;
    std::size_t total_frames_generated = 0;
    std::optional<std::size_t> eos_step;
    std::size_t active_frames_after_eos = 3;
    bool chunk_needs_fade_in = true;

    bool has_received_nonempty_text = false;
    bool flushed = false;
    bool cancelled = false;
    bool finished = false;

    std::optional<GenerationChunk> lookahead_chunk;
    std::chrono::steady_clock::time_point created_at = std::chrono::steady_clock::now();
    bool first_audio_recorded = false;
    double first_audio_latency_seconds = 0.0;

    implementation(Engine& eng, const VoiceState& v, const GenerationOptions& opts)
        : engine(eng),
          voice(v),
          options(opts),
          runtime(eng.implementation_->create_runtime_state(
              v, opts.seed, /*skip_voice_upload=*/false, /*own_cpu_backend=*/true)) {}

    void reset_state() {
        std::shared_lock<std::shared_mutex> lock(engine.implementation_->lifecycle_mutex);
        engine.implementation_->reset_runtime_to_voice(runtime, voice);
        runtime.rng.seed(options.seed);
        pending_text.clear();
        queued_text_chunks.clear();
        active_chunk = false;
        active_raw_chunk.clear();
        previous_raw_chunk.clear();
        active_chunk_latents.clear();
        previous_chunk_latents.clear();
        previous_latent.clear();
        current_chunk_frames = 0;
        total_frames_generated = 0;
        eos_step.reset();
        active_frames_after_eos = 3;
        chunk_needs_fade_in = true;
        has_received_nonempty_text = false;
        flushed = false;
        cancelled = false;
        finished = false;
        lookahead_chunk.reset();
        created_at = std::chrono::steady_clock::now();
        first_audio_recorded = false;
        first_audio_latency_seconds = 0.0;
    }

    void enqueue_ready_segments() {
        auto& impl = *engine.implementation_;
        const auto extracted = extract_streaming_segments(
            pending_text, impl.tokenizer, options.max_tokens, flushed);
        for (const auto& segment : extracted) {
            queued_text_chunks.push_back(segment);
        }
    }

    bool start_next_text_chunk() {
        auto& impl = *engine.implementation_;
        while (!queued_text_chunks.empty()) {
            const std::string raw_chunk = std::move(queued_text_chunks.front());
            queued_text_chunks.pop_front();

            if (!impl.prepare_chunk_runtime(
                    runtime, voice, raw_chunk, previous_raw_chunk,
                    previous_chunk_latents, options,
                    previous_latent, active_frames_after_eos, chunk_needs_fade_in, nullptr)) {
                continue;
            }
            active_raw_chunk = raw_chunk;
            active_chunk_latents.clear();
            current_chunk_frames = 0;
            eos_step.reset();
            active_chunk = true;
            return true;
        }
        return false;
    }

    std::optional<GenerationChunk> synthesize_one_chunk() {
        auto& impl = *engine.implementation_;
        std::shared_lock<std::shared_mutex> lock(impl.lifecycle_mutex);
        const int threads = resolve_cpu_thread_count(options.threads);
        ggml_threadpool_t pool =
            runtime.owned_backend != nullptr
                ? runtime.configure_owned_cpu_threadpool(threads)
                : nullptr;
        thread_policy_guard guard(pool);

        while (true) {
            if (total_frames_generated >= options.max_frames) {
                active_chunk = false;
                return std::nullopt;
            }
            if (!active_chunk) {
                enqueue_ready_segments();
                if (!start_next_text_chunk()) {
                    return std::nullopt;
                }
            }

            const auto step = impl.generate_latent(
                runtime,
                previous_latent,
                options.temperature,
                options.eos_threshold,
                options.sampler_decode_steps,
                options.noise_clamp,
                nullptr);
            if (step.eos && !eos_step.has_value() && current_chunk_frames >= kMinFramesBeforeEos) {
                eos_step = current_chunk_frames;
            }
            if (eos_step.has_value() && current_chunk_frames >= *eos_step + active_frames_after_eos) {
                if (options.teacher_force_previous_chunk) {
                    previous_raw_chunk = active_raw_chunk;
                    previous_chunk_latents = std::move(active_chunk_latents);
                }
                active_chunk = false;
                continue;
            }

            previous_latent = step.latent;
            if (options.teacher_force_previous_chunk) {
                active_chunk_latents.push_back(step.latent);
            }
            std::vector<float> audio = impl.mimi_decode(runtime, step.latent, nullptr);
            if (chunk_needs_fade_in) {
                apply_chunk_fade_in(audio, impl.config.sample_rate);
                chunk_needs_fade_in = false;
            }

            ++current_chunk_frames;
            ++total_frames_generated;

            if (total_frames_generated >= options.max_frames) {
                if (options.teacher_force_previous_chunk) {
                    previous_raw_chunk = active_raw_chunk;
                    previous_chunk_latents = std::move(active_chunk_latents);
                }
                active_chunk = false;
            }

            GenerationChunk chunk;
            chunk.sample_rate = impl.config.sample_rate;
            chunk.channels = 1;
            chunk.samples = std::move(audio);
            chunk.frames_generated = 1;
            chunk.final = false;
            return chunk;
        }
    }
};

GenerationSession::GenerationSession(
    Engine& engine,
    const VoiceState& voice_state,
    const GenerationOptions& options)
    : implementation_(std::make_unique<implementation>(engine, voice_state, options)) {}

GenerationSession::~GenerationSession() = default;
GenerationSession::GenerationSession(GenerationSession&&) noexcept = default;
GenerationSession& GenerationSession::operator=(GenerationSession&&) noexcept = default;

void GenerationSession::append_text(std::string_view text) {
    if (implementation_->cancelled) {
        throw std::logic_error("Cannot append text to a cancelled generation session.");
    }
    if (implementation_->flushed) {
        throw std::logic_error("Cannot append text after flushing a generation session.");
    }
    if (text.empty()) {
        return;
    }
    if (!implementation_->has_received_nonempty_text) {
        for (const unsigned char ch : text) {
            if (std::isspace(ch) == 0) {
                implementation_->has_received_nonempty_text = true;
                break;
            }
        }
    }
    implementation_->pending_text.append(text);
}

void GenerationSession::flush() {
    if (implementation_->cancelled) {
        throw std::logic_error("Cannot flush a cancelled generation session.");
    }
    if (implementation_->flushed) {
        return;
    }
    if (!implementation_->has_received_nonempty_text) {
        throw std::invalid_argument("Text prompt cannot be empty.");
    }
    implementation_->flushed = true;
    implementation_->enqueue_ready_segments();
}

void GenerationSession::cancel() {
    implementation_->cancelled = true;
    implementation_->finished = true;
    implementation_->lookahead_chunk.reset();
    implementation_->queued_text_chunks.clear();
    implementation_->pending_text.clear();
    implementation_->active_chunk = false;
}

void GenerationSession::reset() {
    implementation_->reset_state();
}

bool GenerationSession::is_flushed() const noexcept {
    return implementation_->flushed;
}

bool GenerationSession::is_cancelled() const noexcept {
    return implementation_->cancelled;
}

bool GenerationSession::is_finished() const noexcept {
    return implementation_->finished;
}

double GenerationSession::first_audio_latency_seconds() const noexcept {
    return implementation_->first_audio_latency_seconds;
}

std::optional<GenerationChunk> GenerationSession::next_chunk() {
    auto& st = *implementation_;
    if (st.cancelled || st.finished) {
        return std::nullopt;
    }

    if (!st.flushed) {
        if (st.lookahead_chunk.has_value()) {
            GenerationChunk out = std::move(*st.lookahead_chunk);
            st.lookahead_chunk.reset();
            out.final = false;
            return out;
        }
        auto chunk = st.synthesize_one_chunk();
        if (chunk.has_value() && !st.first_audio_recorded) {
            st.first_audio_recorded = true;
            st.first_audio_latency_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - st.created_at).count();
        }
        return chunk;
    }

    if (!st.lookahead_chunk.has_value()) {
        st.lookahead_chunk = st.synthesize_one_chunk();
        if (!st.lookahead_chunk.has_value()) {
            st.finished = true;
            return std::nullopt;
        }
    }

    GenerationChunk current = std::move(*st.lookahead_chunk);
    st.lookahead_chunk = st.synthesize_one_chunk();
    if (!st.lookahead_chunk.has_value()) {
        current.final = true;
        st.finished = true;
    } else {
        current.final = false;
    }

    if (!st.first_audio_recorded) {
        st.first_audio_recorded = true;
        st.first_audio_latency_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - st.created_at).count();
    }
    return current;
}

// =============================================================================
// Engine public methods
// =============================================================================

Engine::Engine() : implementation_(std::make_unique<implementation>()) {}
Engine::~Engine() = default;

void Engine::load(
    const std::filesystem::path& gguf_path,
    const std::filesystem::path& tokenizer_path,
    ComputeBackend backend) {
    std::unique_lock<std::shared_mutex> lock(implementation_->lifecycle_mutex);
    implementation_->load_model(gguf_path, tokenizer_path, backend);
}

void Engine::load_from_memory(
    std::span<const std::uint8_t> gguf_bytes,
    std::span<const std::uint8_t> tokenizer_bytes,
    ComputeBackend backend) {
    std::unique_lock<std::shared_mutex> lock(implementation_->lifecycle_mutex);
    implementation_->load_model_from_memory(gguf_bytes, tokenizer_bytes, backend);
}

ModelInfo Engine::model_info() const {
    std::shared_lock<std::shared_mutex> lock(implementation_->lifecycle_mutex);
    if (!implementation_->model_loaded) {
        throw std::logic_error("Model is not loaded.");
    }
    const auto& cfg = implementation_->config;
    ModelInfo info;
    info.architecture = cfg.architecture;
    info.name = cfg.name;
    info.quantization = cfg.quantization;
    info.language = cfg.language;
    info.flow_type = flow_type_to_string(cfg.flow_type);
    info.ggml_backend =
        implementation_->compute_backend_handle != nullptr
            ? std::string(ggml_backend_name(implementation_->compute_backend_handle))
            : std::string();
    info.sample_rate = cfg.sample_rate;
    info.frame_rate = cfg.frame_rate;
    info.latent_dimension = static_cast<std::uint32_t>(cfg.latent_dim);
    info.flow_num_layers = static_cast<std::uint32_t>(cfg.flow_num_layers);
    info.flow_d_model = static_cast<std::uint32_t>(cfg.flow_d_model);
    info.flow_attn_dim = static_cast<std::uint32_t>(cfg.flow_attn_dim);
    info.flow_num_heads = static_cast<std::uint32_t>(cfg.flow_num_heads);
    info.flow_num_kv_heads = static_cast<std::uint32_t>(cfg.flow_kv_heads);
    info.flow_ffn_dim = static_cast<std::uint32_t>(cfg.flow_ffn_dim);
    info.flow_depth = static_cast<std::uint32_t>(cfg.flow_depth);
    info.flow_dim = static_cast<std::uint32_t>(cfg.flow_dim);
    info.mimi_decoder_num_layers = static_cast<std::uint32_t>(cfg.mimi_decoder_num_layers);
    info.mimi_decoder_d_model = static_cast<std::uint32_t>(cfg.mimi_decoder_d_model);
    info.mimi_decoder_context = static_cast<std::uint32_t>(cfg.mimi_decoder_context);
    info.insert_bos_before_voice = cfg.insert_bos_before_voice;
    info.has_voice_cloning = cfg.has_voice_cloning;
    info.default_temperature = cfg.default_temperature;
    info.default_eos_threshold = cfg.default_eos_threshold;
    info.default_remove_semicolons = cfg.default_remove_semicolons;
    return info;
}

void Engine::load_voice(const std::filesystem::path& voice_state_path) {
    std::unique_lock<std::shared_mutex> lock(implementation_->lifecycle_mutex);
    if (!implementation_->model_loaded) {
        throw std::logic_error("Load the model before loading a voice state.");
    }
    const auto started = std::chrono::steady_clock::now();
    implementation_->active_voice = implementation_->read_voice_state(voice_state_path);
    implementation_->voice_loaded = true;
    implementation_->voice_load_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
}

void Engine::load_voice_from_memory(std::span<const std::uint8_t> voice_state_bytes) {
    std::unique_lock<std::shared_mutex> lock(implementation_->lifecycle_mutex);
    if (!implementation_->model_loaded) {
        throw std::logic_error("Load the model before loading a voice state.");
    }
    const auto started = std::chrono::steady_clock::now();
    implementation_->active_voice =
        implementation_->read_voice_state_from_memory(voice_state_bytes);
    implementation_->voice_loaded = true;
    implementation_->voice_load_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
}

void Engine::load_voice(const VoiceState& voice_state) {
    std::unique_lock<std::shared_mutex> lock(implementation_->lifecycle_mutex);
    if (!implementation_->model_loaded) {
        throw std::logic_error("Load the model before loading a voice state.");
    }
    if (voice_state.implementation_->model_fingerprint != implementation_->model_fingerprint ||
        voice_state.implementation_->state_fingerprint.empty()) {
        throw std::invalid_argument(
            "VoiceState does not match the loaded model.");
    }
    const auto started = std::chrono::steady_clock::now();
    implementation_->active_voice = voice_state;
    implementation_->voice_loaded = true;
    implementation_->voice_load_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
}

VoiceState Engine::clone_voice(
    std::span<const float> mono_pcm,
    std::uint32_t sample_rate) {
    return clone_voice(mono_pcm, sample_rate, VoiceCloneOptions::exact_upstream());
}

VoiceState Engine::clone_voice(
    std::span<const float> mono_pcm,
    std::uint32_t sample_rate,
    const VoiceCloneOptions& options) {
    std::unique_lock<std::shared_mutex> lock(implementation_->lifecycle_mutex);
    if (!implementation_->model_loaded) {
        throw std::logic_error("Load the model before cloning a voice.");
    }
    return implementation_->clone_voice(mono_pcm, sample_rate, options);
}

void Engine::save_voice(
    const VoiceState& voice_state,
    const std::filesystem::path& voice_state_path) const {
    std::shared_lock<std::shared_mutex> lock(implementation_->lifecycle_mutex);
    if (!implementation_->model_loaded) {
        throw std::logic_error("Load the model before saving a voice state.");
    }
    implementation_->save_voice_state(voice_state, voice_state_path);
}

GenerationSession Engine::create_session(
    const VoiceState& voice_state,
    const GenerationOptions& options) {
    validate_generation_options(options);
    std::shared_lock<std::shared_mutex> lock(implementation_->lifecycle_mutex);
    if (!implementation_->model_loaded) {
        throw std::logic_error("Load the model before creating a generation session.");
    }
    return GenerationSession(*this, voice_state, options);
}

GenerationSession Engine::create_session(const GenerationOptions& options) {
    validate_generation_options(options);
    std::shared_lock<std::shared_mutex> lock(implementation_->lifecycle_mutex);
    if (!implementation_->model_loaded) {
        throw std::logic_error("Load the model before creating a generation session.");
    }
    if (!implementation_->voice_loaded) {
        throw std::logic_error("Load a voice before creating a generation session.");
    }
    return GenerationSession(*this, implementation_->active_voice, options);
}

GenerationResult Engine::generate(
    const std::string& text,
    const GenerationOptions& options) {
    validate_generation_options(options);

    bool has_non_ws = false;
    for (const unsigned char ch : text) {
        if (std::isspace(ch) == 0) {
            has_non_ws = true;
            break;
        }
    }
    if (!has_non_ws) {
        throw std::invalid_argument("Text prompt cannot be empty.");
    }

    std::unique_lock<std::shared_mutex> lock(implementation_->lifecycle_mutex);
    if (!implementation_->model_loaded || !implementation_->voice_loaded) {
        throw std::logic_error("Load both the model and a voice state before generating.");
    }

    auto& impl = *implementation_;
    const auto total_started = std::chrono::steady_clock::now();
    const int threads = resolve_cpu_thread_count(options.threads);
    const bool use_pipeline =
        options.enable_pipeline &&
        impl.compute_backend == ComputeBackend::CPU &&
        threads >= 2 &&
        !options.capture_mimi_transformer_activations;

    const int flow_threads = use_pipeline ? std::max(1, threads / 2) : threads;
    const int mimi_threads = use_pipeline ? std::max(1, threads - flow_threads) : 0;

    thread_policy_guard flow_guard(impl.acquire_cpu_threadpool(flow_threads));

    const auto text_started = std::chrono::steady_clock::now();
    const std::vector<std::string> raw_chunks =
        split_text(impl.tokenizer, text, options.max_tokens);
    const auto text_preparation_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - text_started).count();

    TelemetryCounters telemetry;
    telemetry.capture_flow_prompt_activations = options.capture_flow_prompt_activations;
    telemetry.capture_flow_sampler_activations = options.capture_flow_sampler_activations;
    telemetry.capture_mimi_transformer_activations = options.capture_mimi_transformer_activations;

    SessionRuntimeState& rt = impl.acquire_generate_runtime(impl.active_voice, options.seed);
    ggml_threadpool_t mimi_pool = nullptr;
    if (use_pipeline) {
        mimi_pool = rt.ensure_mimi_cpu_backend(mimi_threads);
    } else {
        rt.release_mimi_cpu_backend();
    }
    thread_policy_guard mimi_guard(mimi_pool);

    GenerationResult result;
    result.ggml_backend = ggml_backend_name(impl.compute_backend_handle);
    result.sample_rate = impl.config.sample_rate;
    result.channels = 1;
    result.model_load_seconds = impl.model_load_seconds;
    result.voice_load_seconds = impl.voice_load_seconds;
    result.text_preparation_seconds = text_preparation_seconds;

    bool first_audio_recorded = false;
    std::string prev_raw_chunk;
    std::vector<std::vector<float>> prev_chunk_latents;
    std::vector<std::vector<float>> pending_decode_latents;
    pending_decode_latents.reserve(options.decoder_batch_frames);

    for (const std::string& raw_chunk : raw_chunks) {
        if (result.frames_generated >= options.max_frames) {
            break;
        }

        std::vector<float> previous_latent;
        std::size_t frames_after_eos = 3;
        bool chunk_needs_fade_in = true;
        if (!impl.prepare_chunk_runtime(
                rt, impl.active_voice, raw_chunk, prev_raw_chunk,
                prev_chunk_latents, options,
                previous_latent, frames_after_eos, chunk_needs_fade_in, &telemetry)) {
            continue;
        }
        ++result.text_chunks;

        std::vector<std::vector<float>> current_chunk_latents;
        std::optional<std::size_t> eos_step;
        std::size_t chunk_frames = 0;
        pending_decode_latents.clear();

        if (use_pipeline) {
            constexpr std::size_t kMaxQueuedBatches = 4U;
            std::mutex q_mutex;
            std::condition_variable q_cv;
            std::deque<std::vector<std::vector<float>>> queue;
            bool producer_done = false;
            std::exception_ptr worker_error;

            TelemetryCounters mimi_telemetry;
            std::vector<float> chunk_pcm;
            bool worker_first_audio_recorded = first_audio_recorded;
            double worker_first_audio_latency = 0.0;
            bool worker_fade_in = chunk_needs_fade_in;

            std::thread mimi_worker([&]() {
                try {
                    while (true) {
                        std::vector<std::vector<float>> batch;
                        {
                            std::unique_lock<std::mutex> qlock(q_mutex);
                            q_cv.wait(qlock, [&]() {
                                return !queue.empty() || producer_done;
                            });
                            if (queue.empty()) {
                                break;
                            }
                            batch = std::move(queue.front());
                            queue.pop_front();
                        }
                        q_cv.notify_one();

                        const auto mimi_started = std::chrono::steady_clock::now();
                        std::vector<float> audio = impl.mimi_decode_batch(
                            rt, batch, &mimi_telemetry);
                        mimi_telemetry.mimi_seconds += std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - mimi_started).count();

                        if (worker_fade_in) {
                            apply_chunk_fade_in(audio, impl.config.sample_rate);
                            worker_fade_in = false;
                        }
                        if (!worker_first_audio_recorded) {
                            worker_first_audio_recorded = true;
                            worker_first_audio_latency = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - total_started).count();
                        }
                        chunk_pcm.insert(chunk_pcm.end(), audio.begin(), audio.end());
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> qlock(q_mutex);
                    worker_error = std::current_exception();
                    producer_done = true;
                    q_cv.notify_all();
                }
            });

            auto push_batch = [&](std::vector<std::vector<float>>& batch) {
                if (batch.empty()) {
                    return;
                }
                std::unique_lock<std::mutex> qlock(q_mutex);
                q_cv.wait(qlock, [&]() {
                    return queue.size() < kMaxQueuedBatches || worker_error != nullptr;
                });
                if (worker_error != nullptr) {
                    std::rethrow_exception(worker_error);
                }
                queue.push_back(std::move(batch));
                batch.clear();
                batch.reserve(options.decoder_batch_frames);
                qlock.unlock();
                q_cv.notify_one();
            };

            auto finish_worker = [&]() {
                {
                    std::lock_guard<std::mutex> qlock(q_mutex);
                    producer_done = true;
                }
                q_cv.notify_all();
                if (mimi_worker.joinable()) {
                    mimi_worker.join();
                }
            };

            try {
                while (result.frames_generated < options.max_frames) {
                    const auto flow_started = std::chrono::steady_clock::now();
                    const auto step = impl.generate_latent(
                        rt,
                        previous_latent,
                        options.temperature,
                        options.eos_threshold,
                        options.sampler_decode_steps,
                        options.noise_clamp,
                        &telemetry);
                    telemetry.flow_seconds += std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - flow_started).count();

                    if (step.eos && !eos_step.has_value() && chunk_frames >= kMinFramesBeforeEos) {
                        eos_step = chunk_frames;
                    }
                    if (eos_step.has_value() && chunk_frames >= *eos_step + frames_after_eos) {
                        break;
                    }
                    previous_latent = step.latent;
                    if (options.teacher_force_previous_chunk) {
                        current_chunk_latents.push_back(step.latent);
                    }

                    pending_decode_latents.push_back(step.latent);
                    if (pending_decode_latents.size() >= options.decoder_batch_frames) {
                        push_batch(pending_decode_latents);
                    }
                    ++chunk_frames;
                    ++result.frames_generated;
                }
                push_batch(pending_decode_latents);
                finish_worker();
            } catch (...) {
                finish_worker();
                throw;
            }

            if (worker_error != nullptr) {
                std::rethrow_exception(worker_error);
            }
            if (!first_audio_recorded && worker_first_audio_recorded) {
                first_audio_recorded = true;
                result.first_audio_latency_seconds = worker_first_audio_latency;
            }
            telemetry.mimi_seconds += mimi_telemetry.mimi_seconds;
            telemetry.mimi_embedding_seconds += mimi_telemetry.mimi_embedding_seconds;
            telemetry.mimi_decoder_seconds += mimi_telemetry.mimi_decoder_seconds;
            result.samples.insert(result.samples.end(), chunk_pcm.begin(), chunk_pcm.end());
        } else {
            auto flush_pending_latents = [&]() {
                if (pending_decode_latents.empty()) {
                    return;
                }
                const auto mimi_started = std::chrono::steady_clock::now();
                std::vector<float> audio = impl.mimi_decode_batch(
                    rt, pending_decode_latents, &telemetry);
                telemetry.mimi_seconds += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - mimi_started).count();

                if (chunk_needs_fade_in) {
                    apply_chunk_fade_in(audio, impl.config.sample_rate);
                    chunk_needs_fade_in = false;
                }
                if (!first_audio_recorded) {
                    first_audio_recorded = true;
                    result.first_audio_latency_seconds = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - total_started).count();
                }
                result.samples.insert(result.samples.end(), audio.begin(), audio.end());
                pending_decode_latents.clear();
            };

            while (result.frames_generated < options.max_frames) {
                const auto flow_started = std::chrono::steady_clock::now();
                const auto step = impl.generate_latent(
                    rt,
                    previous_latent,
                    options.temperature,
                    options.eos_threshold,
                    options.sampler_decode_steps,
                    options.noise_clamp,
                    &telemetry);
                telemetry.flow_seconds += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - flow_started).count();

                if (step.eos && !eos_step.has_value() && chunk_frames >= kMinFramesBeforeEos) {
                    eos_step = chunk_frames;
                }
                if (eos_step.has_value() && chunk_frames >= *eos_step + frames_after_eos) {
                    break;
                }
                previous_latent = step.latent;
                if (options.teacher_force_previous_chunk) {
                    current_chunk_latents.push_back(step.latent);
                }

                pending_decode_latents.push_back(step.latent);
                if (pending_decode_latents.size() >= options.decoder_batch_frames) {
                    flush_pending_latents();
                }
                ++chunk_frames;
                ++result.frames_generated;
            }
            flush_pending_latents();
        }

        if (options.teacher_force_previous_chunk) {
            prev_raw_chunk = raw_chunk;
            prev_chunk_latents = std::move(current_chunk_latents);
        }
    }

    result.prompt_seconds = telemetry.prompt_seconds;
    result.flow_seconds = telemetry.flow_seconds;
    result.mimi_seconds = telemetry.mimi_seconds;
    result.mimi_embedding_seconds = telemetry.mimi_embedding_seconds;
    result.mimi_transformer_seconds = telemetry.mimi_transformer_seconds;
    result.mimi_transformer_layer_seconds = telemetry.mimi_transformer_layer_seconds;
    result.mimi_transformer_ggml_projection_seconds =
        telemetry.mimi_transformer_ggml_projection_seconds;
    result.mimi_transformer_ggml_out_proj_seconds =
        telemetry.mimi_transformer_ggml_out_proj_seconds;
    result.mimi_transformer_ggml_linear1_seconds =
        telemetry.mimi_transformer_ggml_linear1_seconds;
    result.mimi_transformer_ggml_linear2_seconds =
        telemetry.mimi_transformer_ggml_linear2_seconds;
    result.mimi_decoder_seconds = telemetry.mimi_decoder_seconds;
    result.mimi_decoder_conv1d_seconds = telemetry.mimi_decoder_conv1d_seconds;
    result.mimi_decoder_convtranspose_seconds = telemetry.mimi_decoder_convtranspose_seconds;
    result.flow_backbone_layer_seconds = telemetry.flow_backbone_layer_seconds;
    result.flow_net_block_seconds = telemetry.flow_net_block_seconds;
    result.flow_prompt_layer_outputs = std::move(telemetry.flow_prompt_layer_outputs);
    result.flow_prompt_token_count = telemetry.flow_prompt_token_count;
    result.flow_prompt_hidden_size = telemetry.flow_prompt_hidden_size;
    result.flow_sampler_block_outputs = std::move(telemetry.flow_sampler_block_outputs);
    result.flow_sampler_hidden_size = telemetry.flow_sampler_hidden_size;
    result.mimi_transformer_layer_outputs = std::move(telemetry.mimi_transformer_layer_outputs);
    result.mimi_transformer_frames = telemetry.mimi_transformer_frames;
    result.mimi_transformer_second_call_layer_outputs =
        std::move(telemetry.mimi_transformer_second_call_layer_outputs);
    result.mimi_transformer_second_call_frames = telemetry.mimi_transformer_second_call_frames;
    result.mimi_transformer_capture_call_count =
        telemetry.mimi_transformer_capture_call_count;
    result.mimi_transformer_hidden_size = telemetry.mimi_transformer_hidden_size;
    result.total_generation_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - total_started).count();
    return result;
}

} // namespace pocket_tts
