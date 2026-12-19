#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace pocket_tts {

class Engine;
class GenerationSession;

enum class ComputeBackend {
    CPU,
    CUDA,
    Metal,
    Vulkan,
};

struct ModelInfo {
    std::string architecture;
    std::string name;
    std::string quantization;
    std::string language;
    std::string flow_type;
    std::string ggml_backend;
    std::uint32_t sample_rate = 24000;
    float frame_rate = 12.5F;
    std::uint32_t latent_dimension = 32;
    std::uint32_t flow_num_layers = 0;
    std::uint32_t flow_d_model = 0;
    std::uint32_t flow_attn_dim = 0;
    std::uint32_t flow_num_heads = 0;
    std::uint32_t flow_num_kv_heads = 0;
    std::uint32_t flow_ffn_dim = 0;
    std::uint32_t flow_depth = 0;
    std::uint32_t flow_dim = 0;
    std::uint32_t mimi_decoder_num_layers = 0;
    std::uint32_t mimi_decoder_d_model = 0;
    std::uint32_t mimi_decoder_context = 250;
    bool insert_bos_before_voice = false;
    bool has_voice_cloning = false;
    float default_temperature = 0.3F;
    float default_eos_threshold = -4.0F;
    bool default_remove_semicolons = false;
};

struct GenerationOptions {
    float temperature = 0.3F;
    float eos_threshold = -4.0F;
    std::uint32_t seed = 0;
    // Zero uses the runtime default; positive values limit GGML CPU workers.
    std::size_t threads = 0;
    std::size_t max_frames = 2048;
    std::size_t max_tokens = 50;
    std::size_t sampler_decode_steps = 1;
    std::optional<float> noise_clamp;
    std::optional<std::size_t> frames_after_eos;
    bool remove_semicolons = false;
    bool append_terminal_punctuation = true;
    bool capitalize_first_letter = true;
    bool pad_with_spaces_for_short_inputs = false;
    // When enabled, multi-chunk synthesis teacher-forces the previous chunk's
    // text and latents into Flow LM and warms up Mimi on the trailing 12 frames
    // for seamless cross-chunk prosody on arbitrarily long text.
    bool teacher_force_previous_chunk = false;
    // Number of latent frames decoded per Mimi decoder pass in Engine::generate()
    // (1..8). Default 1 keeps bit-exact parity with per-frame streaming; larger
    // values improve batch CPU throughput by amortizing SEANet GEMM overhead.
    std::size_t decoder_batch_frames = 1;
    // When enabled on multi-threaded CPU runs (threads >= 2), overlaps Flow LM
    // latent generation with Mimi audio decoding on a dedicated worker thread
    // for lower wall-clock latency while producing bit-exact PCM output.
    bool enable_pipeline = false;
    // Optional language profile override (e.g. "english", "german", "french",
    // "spanish", "italian", "portuguese", "dutch") for character replacement
    // normalization. Empty falls back to model GGUF metadata when present.
    std::string language;
    // Optional explicit UTF-8 character/string replacements applied before
    // whitespace normalization. When non-empty, overrides language defaults.
    std::vector<std::pair<std::string, std::string>> replace_characters;
    // Copies first-prompt Flow layer outputs into GenerationResult when enabled.
    bool capture_flow_prompt_activations = false;
    // Copies first-frame, first-decode-step Flow block outputs when enabled.
    bool capture_flow_sampler_activations = false;
    // Copies the first two Mimi decoder-transformer calls when enabled.
    bool capture_mimi_transformer_activations = false;
};

struct GenerationResult {
    std::string ggml_backend;
    std::uint32_t sample_rate = 24000;
    std::uint32_t channels = 1;
    // Interleaved, unencoded float32 PCM; sample amplitudes are not clipped here.
    // Pocket TTS emits mono 24 kHz audio.
    std::vector<float> samples;
    // Number of generated model frames, not the number of PCM samples.
    std::size_t frames_generated = 0;
    std::size_t text_chunks = 0;
    double model_load_seconds = 0.0;
    double voice_load_seconds = 0.0;
    double text_preparation_seconds = 0.0;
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
    // These are sub-timings included in mimi_decoder_seconds.
    double mimi_decoder_conv1d_seconds = 0.0;
    double mimi_decoder_convtranspose_seconds = 0.0;
    // Per-layer totals include both prompt processing and autoregressive steps.
    std::array<double, 6> flow_backbone_layer_seconds{};
    // Per-block totals include all generated frames and sampler decode steps.
    std::array<double, 6> flow_net_block_seconds{};
    // Optional flattened [prompt token, hidden dimension] output for each layer.
    std::array<std::vector<float>, 6> flow_prompt_layer_outputs{};
    std::size_t flow_prompt_token_count = 0;
    std::size_t flow_prompt_hidden_size = 0;
    std::array<std::vector<float>, 6> flow_sampler_block_outputs{};
    std::size_t flow_sampler_hidden_size = 0;
    // Optional flattened [decoder frame, hidden dimension] first-call outputs.
    std::array<std::vector<float>, 2> mimi_transformer_layer_outputs{};
    std::size_t mimi_transformer_frames = 0;
    std::array<std::vector<float>, 2> mimi_transformer_second_call_layer_outputs{};
    std::size_t mimi_transformer_second_call_frames = 0;
    std::size_t mimi_transformer_capture_call_count = 0;
    std::size_t mimi_transformer_hidden_size = 0;
    double first_audio_latency_seconds = 0.0;
    double total_generation_seconds = 0.0;
};

struct GenerationChunk {
    std::uint32_t sample_rate = 24000;
    std::uint32_t channels = 1;
    std::vector<float> samples;
    std::size_t frames_generated = 0;
    bool final = false;
};

class VoiceState {
public:
    VoiceState();
    ~VoiceState();
    VoiceState(const VoiceState&);
    VoiceState& operator=(const VoiceState&);
    VoiceState(VoiceState&&) noexcept;
    VoiceState& operator=(VoiceState&&) noexcept;

    std::string fingerprint() const;

private:
    friend class Engine;
    friend class GenerationSession;
    struct implementation;
    std::unique_ptr<implementation> implementation_;
};

// Diagnostic summary of a mono voice-cloning reference prompt.
struct VoicePromptAnalysis {
    std::uint32_t sample_rate = 0;
    std::size_t sample_count = 0;
    double duration_seconds = 0.0;
    float peak_dbfs = -120.0F;
    float rms_dbfs = -120.0F;
    float noise_floor_dbfs = -120.0F;
    float dynamic_range_db = 0.0F;
    float dc_offset = 0.0F;
    float clipping_ratio = 0.0F;
    float speech_frame_ratio = 0.0F;
    // Fraction of spectral energy above 4 kHz (relative to 0..12 kHz band).
    float high_frequency_ratio = 0.0F;
    std::vector<std::string> warnings;
};

// Opt-in preprocessing options for Engine::clone_voice().
// The default configuration (exact_upstream()) preserves exact upstream Pocket TTS
// behavior: requires the model sample rate (24 kHz) and applies only pause-tail
// trimming + fade + 80 ms silence pad.
struct VoiceCloneOptions {
    // When true, anti-aliased windowed-sinc resampling converts any input sample
    // rate to the loaded model's sample rate (24 kHz).
    bool resample_to_model_rate = false;
    // Subtract mean DC offset before filtering.
    bool remove_dc_offset = false;
    // Optional 2nd-order Butterworth high-pass filter cutoff in Hz (0 disables).
    float high_pass_hz = 0.0F;
    // Trim leading low-energy silence before active speech.
    bool trim_leading_silence = false;
    // Optional maximum active prompt duration in seconds (0 disables).
    // When longer than this limit, selects the cleanest high-SNR speech window.
    float max_duration_seconds = 0.0F;
    // Smooth RMS downward-expander noise gate strength in [0, 1] (0 disables).
    // Attenuates stationary background noise floors between syllables without
    // hard-chopping vocal formants.
    float noise_gate_strength = 0.0F;
    // Normalize active speech RMS to target_rms_dbfs with soft peak limiting.
    bool normalize_rms = false;
    float target_rms_dbfs = -20.0F;
    // Upstream Pocket TTS pause-end truncation + 20 ms fade-out + 80 ms silence.
    bool end_on_pause = true;

    static VoiceCloneOptions exact_upstream() noexcept {
        return VoiceCloneOptions{};
    }

    // Recommended conditioning preset for real-world recordings (mixed sample
    // rates, long clips, room rumble, or elevated background noise).
    static VoiceCloneOptions enhanced() noexcept {
        VoiceCloneOptions opts;
        opts.resample_to_model_rate = true;
        opts.remove_dc_offset = true;
        opts.high_pass_hz = 70.0F;
        opts.trim_leading_silence = true;
        opts.max_duration_seconds = 12.0F;
        opts.noise_gate_strength = 0.65F;
        opts.normalize_rms = true;
        opts.target_rms_dbfs = -18.0F;
        opts.end_on_pause = true;
        return opts;
    }
};

// Inspects a mono PCM voice prompt for clipping, noise floor, dynamic range,
// duration, and spectral tilt without requiring a loaded model.
VoicePromptAnalysis analyze_voice_prompt(
    std::span<const float> mono_pcm,
    std::uint32_t sample_rate);

// Incremental text-to-PCM streaming session.
// Callers may interleave append_text() and next_chunk() to synthesize completed
// sentences/clauses incrementally before calling flush(). Call flush() once all
// input text has been appended to drain any remaining buffered text and emit
// the final chunk (GenerationChunk::final == true).
// Not safe for concurrent calls on the same session; a session must not outlive
// its owning Engine.
class GenerationSession {
public:
    ~GenerationSession();
    GenerationSession(const GenerationSession&) = delete;
    GenerationSession& operator=(const GenerationSession&) = delete;
    GenerationSession(GenerationSession&&) noexcept;
    GenerationSession& operator=(GenerationSession&&) noexcept;

    void append_text(std::string_view text);
    void flush();
    void cancel();
    void reset();
    std::optional<GenerationChunk> next_chunk();

    bool is_flushed() const noexcept;
    bool is_cancelled() const noexcept;
    bool is_finished() const noexcept;
    double first_audio_latency_seconds() const noexcept;

private:
    friend class Engine;
    struct implementation;
    explicit GenerationSession(
        Engine& engine,
        const VoiceState& voice_state,
        const GenerationOptions& options);
    std::unique_ptr<implementation> implementation_;
};

// Engines hold immutable loaded model weights and active voice state.
// Multiple GenerationSession instances created from the same loaded Engine may
// run concurrently on separate threads (each session owns isolated runtime
// state and CPU execution resources). Do not call Engine::load() concurrently
// with active sessions.
class Engine {
public:
    Engine();
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // Loads a GGUF model and either a SentencePiece tokenizer.model or a
    // HuggingFace tokenizer.json file.
    void load(
        const std::filesystem::path& gguf_path,
        const std::filesystem::path& tokenizer_path,
        ComputeBackend backend = ComputeBackend::CPU);

    // Loads a GGUF model and tokenizer directly from caller-owned memory
    // buffers (zero temporary files). Buffers only need to remain valid during
    // this call.
    void load_from_memory(
        std::span<const std::uint8_t> gguf_bytes,
        std::span<const std::uint8_t> tokenizer_bytes,
        ComputeBackend backend = ComputeBackend::CPU);

    ModelInfo model_info() const;

    void load_voice(
        const std::filesystem::path& voice_state_path);

    void load_voice_from_memory(
        std::span<const std::uint8_t> voice_state_bytes);

    void load_voice(const VoiceState& voice_state);

    VoiceState clone_voice(
        std::span<const float> mono_pcm,
        std::uint32_t sample_rate);

    VoiceState clone_voice(
        std::span<const float> mono_pcm,
        std::uint32_t sample_rate,
        const VoiceCloneOptions& options);

    void save_voice(
        const VoiceState& voice_state,
        const std::filesystem::path& voice_state_path) const;

    GenerationSession create_session(
        const VoiceState& voice_state,
        const GenerationOptions& options = {});

    GenerationSession create_session(
        const GenerationOptions& options = {});

    // Returns PCM samples; file encoding and playback are the caller's choice.
    GenerationResult generate(
        const std::string& text,
        const GenerationOptions& options = {});

private:
    friend class GenerationSession;
    struct implementation;
    std::unique_ptr<implementation> implementation_;
};

} // namespace pocket_tts
