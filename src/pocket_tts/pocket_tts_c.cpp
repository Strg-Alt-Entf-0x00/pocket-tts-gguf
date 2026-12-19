#include "pocket_tts/pocket_tts_c.h"

#include "pocket_tts/engine.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

struct pocket_tts_engine {
    pocket_tts::Engine engine;
};

struct pocket_tts_voice {
    pocket_tts::VoiceState voice;
};

struct pocket_tts_session {
    pocket_tts::GenerationSession session;

    pocket_tts_session(
        pocket_tts::Engine& eng,
        const pocket_tts::VoiceState& voice,
        const pocket_tts::GenerationOptions& opts)
        : session(eng.create_session(voice, opts)) {}

    pocket_tts_session(
        pocket_tts::Engine& eng,
        const pocket_tts::GenerationOptions& opts)
        : session(eng.create_session(opts)) {}
};

namespace {

thread_local std::string g_last_error;

void clear_error() noexcept {
    g_last_error.clear();
}

pocket_tts_status set_error(pocket_tts_status status, const char* message) noexcept {
    try {
        g_last_error = (message != nullptr) ? message : "";
    } catch (...) {
    }
    return status;
}

template <typename Fn>
pocket_tts_status run_guarded(Fn&& fn) noexcept {
    clear_error();
    try {
        return fn();
    } catch (const std::invalid_argument& err) {
        return set_error(POCKET_TTS_ERROR_INVALID_ARGUMENT, err.what());
    } catch (const std::logic_error& err) {
        return set_error(POCKET_TTS_ERROR_LOGIC, err.what());
    } catch (const std::bad_alloc&) {
        return set_error(POCKET_TTS_ERROR_OUT_OF_MEMORY, "Out of memory.");
    } catch (const std::exception& err) {
        return set_error(POCKET_TTS_ERROR_RUNTIME, err.what());
    } catch (...) {
        return set_error(POCKET_TTS_ERROR_RUNTIME, "Unknown internal error.");
    }
}

void copy_cstr(char* dst, size_t dst_size, const std::string& src) noexcept {
    if (dst == nullptr || dst_size == 0) {
        return;
    }
    const size_t n = std::min(src.size(), dst_size - 1U);
    if (n > 0) {
        std::memcpy(dst, src.data(), n);
    }
    dst[n] = '\0';
}

pocket_tts::ComputeBackend to_cpp_backend(pocket_tts_backend backend) {
    switch (backend) {
    case POCKET_TTS_BACKEND_CPU:
        return pocket_tts::ComputeBackend::CPU;
    case POCKET_TTS_BACKEND_CUDA:
        return pocket_tts::ComputeBackend::CUDA;
    case POCKET_TTS_BACKEND_METAL:
        return pocket_tts::ComputeBackend::Metal;
    case POCKET_TTS_BACKEND_VULKAN:
        return pocket_tts::ComputeBackend::Vulkan;
    default:
        throw std::invalid_argument("Invalid pocket_tts_backend enum value.");
    }
}

pocket_tts::GenerationOptions to_cpp_generation_options(
    const pocket_tts_generation_options* options) {
    pocket_tts::GenerationOptions out;
    if (options == nullptr) {
        return out;
    }
    out.temperature = options->temperature;
    out.eos_threshold = options->eos_threshold;
    out.max_frames = options->max_frames;
    out.max_tokens = options->max_tokens;
    out.threads = options->threads;
    out.seed = options->seed;
    out.sampler_decode_steps = options->sampler_decode_steps;
    if (options->has_noise_clamp != 0) {
        out.noise_clamp = options->noise_clamp;
    }
    if (options->has_frames_after_eos != 0) {
        out.frames_after_eos = options->frames_after_eos;
    }
    out.decoder_batch_frames = options->decoder_batch_frames;
    out.teacher_force_previous_chunk = options->teacher_force_previous_chunk != 0;
    out.append_terminal_punctuation = options->append_terminal_punctuation != 0;
    out.capitalize_first_letter = options->capitalize_first_letter != 0;
    out.pad_with_spaces_for_short_inputs =
        options->pad_with_spaces_for_short_inputs != 0;
    out.remove_semicolons = options->remove_semicolons != 0;
    out.enable_pipeline = options->enable_pipeline != 0;
    if (options->language != nullptr) {
        out.language = options->language;
    }
    return out;
}

pocket_tts::VoiceCloneOptions to_cpp_voice_clone_options(
    const pocket_tts_voice_clone_options* options) {
    if (options == nullptr) {
        return pocket_tts::VoiceCloneOptions::exact_upstream();
    }
    pocket_tts::VoiceCloneOptions out;
    out.resample_to_model_rate = options->resample_to_model_rate != 0;
    out.remove_dc_offset = options->remove_dc_offset != 0;
    out.high_pass_hz = options->high_pass_hz;
    out.trim_leading_silence = options->trim_leading_silence != 0;
    out.max_duration_seconds = options->max_duration_seconds;
    out.noise_gate_strength = options->noise_gate_strength;
    out.normalize_rms = options->normalize_rms != 0;
    out.target_rms_dbfs = options->target_rms_dbfs;
    out.end_on_pause = options->end_on_pause != 0;
    return out;
}

pocket_tts_status copy_samples_to_c_audio(
    const std::vector<float>& src,
    pocket_tts_audio* dst) {
    dst->samples = nullptr;
    dst->sample_count = 0;
    if (src.empty()) {
        return POCKET_TTS_OK;
    }
    const size_t bytes = src.size() * sizeof(float);
    auto* buffer = static_cast<float*>(std::malloc(bytes));
    if (buffer == nullptr) {
        return set_error(POCKET_TTS_ERROR_OUT_OF_MEMORY, "Could not allocate audio buffer.");
    }
    std::memcpy(buffer, src.data(), bytes);
    dst->samples = buffer;
    dst->sample_count = src.size();
    return POCKET_TTS_OK;
}

} // namespace

extern "C" {

const char* pocket_tts_version_string(void) {
    return "0.1.0";
}

const char* pocket_tts_last_error(void) {
    return g_last_error.c_str();
}

pocket_tts_generation_options pocket_tts_generation_options_default(void) {
    const pocket_tts::GenerationOptions def;
    pocket_tts_generation_options out{};
    out.temperature = def.temperature;
    out.eos_threshold = def.eos_threshold;
    out.max_frames = def.max_frames;
    out.max_tokens = def.max_tokens;
    out.threads = def.threads;
    out.seed = def.seed;
    out.sampler_decode_steps = def.sampler_decode_steps;
    out.has_noise_clamp = def.noise_clamp.has_value() ? 1 : 0;
    out.noise_clamp = def.noise_clamp.value_or(0.0F);
    out.has_frames_after_eos = def.frames_after_eos.has_value() ? 1 : 0;
    out.frames_after_eos = def.frames_after_eos.value_or(0U);
    out.decoder_batch_frames = def.decoder_batch_frames;
    out.teacher_force_previous_chunk = def.teacher_force_previous_chunk ? 1 : 0;
    out.append_terminal_punctuation = def.append_terminal_punctuation ? 1 : 0;
    out.capitalize_first_letter = def.capitalize_first_letter ? 1 : 0;
    out.pad_with_spaces_for_short_inputs = def.pad_with_spaces_for_short_inputs ? 1 : 0;
    out.remove_semicolons = def.remove_semicolons ? 1 : 0;
    out.enable_pipeline = def.enable_pipeline ? 1 : 0;
    out.language = nullptr;
    return out;
}

pocket_tts_voice_clone_options pocket_tts_voice_clone_options_exact(void) {
    const pocket_tts::VoiceCloneOptions opt =
        pocket_tts::VoiceCloneOptions::exact_upstream();
    pocket_tts_voice_clone_options out{};
    out.resample_to_model_rate = opt.resample_to_model_rate ? 1 : 0;
    out.remove_dc_offset = opt.remove_dc_offset ? 1 : 0;
    out.high_pass_hz = opt.high_pass_hz;
    out.trim_leading_silence = opt.trim_leading_silence ? 1 : 0;
    out.max_duration_seconds = opt.max_duration_seconds;
    out.noise_gate_strength = opt.noise_gate_strength;
    out.normalize_rms = opt.normalize_rms ? 1 : 0;
    out.target_rms_dbfs = opt.target_rms_dbfs;
    out.end_on_pause = opt.end_on_pause ? 1 : 0;
    return out;
}

pocket_tts_voice_clone_options pocket_tts_voice_clone_options_enhanced(void) {
    const pocket_tts::VoiceCloneOptions opt =
        pocket_tts::VoiceCloneOptions::enhanced();
    pocket_tts_voice_clone_options out{};
    out.resample_to_model_rate = opt.resample_to_model_rate ? 1 : 0;
    out.remove_dc_offset = opt.remove_dc_offset ? 1 : 0;
    out.high_pass_hz = opt.high_pass_hz;
    out.trim_leading_silence = opt.trim_leading_silence ? 1 : 0;
    out.max_duration_seconds = opt.max_duration_seconds;
    out.noise_gate_strength = opt.noise_gate_strength;
    out.normalize_rms = opt.normalize_rms ? 1 : 0;
    out.target_rms_dbfs = opt.target_rms_dbfs;
    out.end_on_pause = opt.end_on_pause ? 1 : 0;
    return out;
}

pocket_tts_engine* pocket_tts_engine_create(void) {
    clear_error();
    try {
        return new pocket_tts_engine();
    } catch (const std::bad_alloc&) {
        set_error(POCKET_TTS_ERROR_OUT_OF_MEMORY, "Could not allocate pocket_tts_engine.");
        return nullptr;
    } catch (const std::exception& err) {
        set_error(POCKET_TTS_ERROR_RUNTIME, err.what());
        return nullptr;
    } catch (...) {
        set_error(POCKET_TTS_ERROR_RUNTIME, "Unknown error creating engine.");
        return nullptr;
    }
}

void pocket_tts_engine_destroy(pocket_tts_engine* engine) {
    delete engine;
}

pocket_tts_status pocket_tts_engine_load(
    pocket_tts_engine* engine,
    const char* gguf_path,
    const char* tokenizer_path,
    pocket_tts_backend backend) {
    return run_guarded([&]() -> pocket_tts_status {
        if (engine == nullptr || gguf_path == nullptr || tokenizer_path == nullptr) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Engine, gguf_path, and tokenizer_path must not be null.");
        }
        engine->engine.load(
            std::filesystem::path(gguf_path),
            std::filesystem::path(tokenizer_path),
            to_cpp_backend(backend));
        return POCKET_TTS_OK;
    });
}

pocket_tts_status pocket_tts_engine_load_from_memory(
    pocket_tts_engine* engine,
    const uint8_t* gguf_bytes,
    size_t gguf_size,
    const uint8_t* tokenizer_bytes,
    size_t tokenizer_size,
    pocket_tts_backend backend) {
    return run_guarded([&]() -> pocket_tts_status {
        if (engine == nullptr || gguf_bytes == nullptr || tokenizer_bytes == nullptr) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Engine, gguf_bytes, and tokenizer_bytes must not be null.");
        }
        engine->engine.load_from_memory(
            std::span<const std::uint8_t>(gguf_bytes, gguf_size),
            std::span<const std::uint8_t>(tokenizer_bytes, tokenizer_size),
            to_cpp_backend(backend));
        return POCKET_TTS_OK;
    });
}

pocket_tts_status pocket_tts_engine_model_info(
    const pocket_tts_engine* engine,
    pocket_tts_model_info* out_info) {
    return run_guarded([&]() -> pocket_tts_status {
        if (engine == nullptr || out_info == nullptr) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Engine and out_info must not be null.");
        }
        const pocket_tts::ModelInfo info = engine->engine.model_info();
        std::memset(out_info, 0, sizeof(*out_info));
        copy_cstr(out_info->architecture, sizeof(out_info->architecture), info.architecture);
        copy_cstr(out_info->name, sizeof(out_info->name), info.name);
        copy_cstr(out_info->quantization, sizeof(out_info->quantization), info.quantization);
        copy_cstr(out_info->language, sizeof(out_info->language), info.language);
        copy_cstr(out_info->flow_type, sizeof(out_info->flow_type), info.flow_type);
        copy_cstr(out_info->ggml_backend, sizeof(out_info->ggml_backend), info.ggml_backend);
        out_info->sample_rate = info.sample_rate;
        out_info->frame_rate = info.frame_rate;
        out_info->latent_dimension = info.latent_dimension;
        out_info->flow_num_layers = info.flow_num_layers;
        out_info->flow_d_model = info.flow_d_model;
        out_info->flow_num_heads = info.flow_num_heads;
        out_info->flow_num_kv_heads = info.flow_num_kv_heads;
        out_info->mimi_decoder_num_layers = info.mimi_decoder_num_layers;
        out_info->mimi_decoder_d_model = info.mimi_decoder_d_model;
        out_info->has_voice_cloning = info.has_voice_cloning ? 1 : 0;
        out_info->default_temperature = info.default_temperature;
        out_info->default_eos_threshold = info.default_eos_threshold;
        return POCKET_TTS_OK;
    });
}

pocket_tts_status pocket_tts_engine_load_voice(
    pocket_tts_engine* engine,
    const char* voice_state_path) {
    return run_guarded([&]() -> pocket_tts_status {
        if (engine == nullptr || voice_state_path == nullptr) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Engine and voice_state_path must not be null.");
        }
        engine->engine.load_voice(std::filesystem::path(voice_state_path));
        return POCKET_TTS_OK;
    });
}

pocket_tts_status pocket_tts_engine_load_voice_from_memory(
    pocket_tts_engine* engine,
    const uint8_t* voice_state_bytes,
    size_t voice_state_size) {
    return run_guarded([&]() -> pocket_tts_status {
        if (engine == nullptr || voice_state_bytes == nullptr) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Engine and voice_state_bytes must not be null.");
        }
        engine->engine.load_voice_from_memory(
            std::span<const std::uint8_t>(voice_state_bytes, voice_state_size));
        return POCKET_TTS_OK;
    });
}

pocket_tts_status pocket_tts_engine_set_voice(
    pocket_tts_engine* engine,
    const pocket_tts_voice* voice) {
    return run_guarded([&]() -> pocket_tts_status {
        if (engine == nullptr || voice == nullptr) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Engine and voice must not be null.");
        }
        engine->engine.load_voice(voice->voice);
        return POCKET_TTS_OK;
    });
}

pocket_tts_status pocket_tts_engine_clone_voice(
    pocket_tts_engine* engine,
    const float* mono_pcm,
    size_t sample_count,
    uint32_t sample_rate,
    const pocket_tts_voice_clone_options* options,
    pocket_tts_voice** out_voice) {
    return run_guarded([&]() -> pocket_tts_status {
        if (engine == nullptr || out_voice == nullptr) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Engine and out_voice must not be null.");
        }
        *out_voice = nullptr;
        if (mono_pcm == nullptr && sample_count > 0) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "mono_pcm must not be null when sample_count > 0.");
        }
        const pocket_tts::VoiceCloneOptions cpp_opts =
            to_cpp_voice_clone_options(options);
        auto cloned = std::make_unique<pocket_tts_voice>();
        cloned->voice = engine->engine.clone_voice(
            std::span<const float>(mono_pcm, sample_count),
            sample_rate,
            cpp_opts);
        *out_voice = cloned.release();
        return POCKET_TTS_OK;
    });
}

pocket_tts_status pocket_tts_engine_save_voice(
    const pocket_tts_engine* engine,
    const pocket_tts_voice* voice,
    const char* voice_state_path) {
    return run_guarded([&]() -> pocket_tts_status {
        if (engine == nullptr || voice == nullptr || voice_state_path == nullptr) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Engine, voice, and voice_state_path must not be null.");
        }
        engine->engine.save_voice(voice->voice, std::filesystem::path(voice_state_path));
        return POCKET_TTS_OK;
    });
}

void pocket_tts_voice_destroy(pocket_tts_voice* voice) {
    delete voice;
}

pocket_tts_status pocket_tts_voice_fingerprint(
    const pocket_tts_voice* voice,
    char* buffer,
    size_t buffer_size) {
    return run_guarded([&]() -> pocket_tts_status {
        if (voice == nullptr || buffer == nullptr || buffer_size == 0) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Voice and non-empty output buffer are required.");
        }
        const std::string fp = voice->voice.fingerprint();
        copy_cstr(buffer, buffer_size, fp);
        return POCKET_TTS_OK;
    });
}

pocket_tts_status pocket_tts_engine_generate(
    pocket_tts_engine* engine,
    const char* text,
    const pocket_tts_generation_options* options,
    pocket_tts_audio* out_audio) {
    return run_guarded([&]() -> pocket_tts_status {
        if (engine == nullptr || text == nullptr || out_audio == nullptr) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Engine, text, and out_audio must not be null.");
        }
        std::memset(out_audio, 0, sizeof(*out_audio));
        const pocket_tts::GenerationOptions cpp_opts =
            to_cpp_generation_options(options);
        const pocket_tts::GenerationResult result =
            engine->engine.generate(std::string(text), cpp_opts);

        const pocket_tts_status copy_status =
            copy_samples_to_c_audio(result.samples, out_audio);
        if (copy_status != POCKET_TTS_OK) {
            return copy_status;
        }
        out_audio->sample_rate = result.sample_rate;
        out_audio->channels = result.channels;
        out_audio->frames_generated = result.frames_generated;
        out_audio->first_audio_latency_seconds = result.first_audio_latency_seconds;
        out_audio->total_generation_seconds = result.total_generation_seconds;
        out_audio->is_final = 1;
        return POCKET_TTS_OK;
    });
}

void pocket_tts_audio_free(pocket_tts_audio* audio) {
    if (audio == nullptr) {
        return;
    }
    std::free(audio->samples);
    std::memset(audio, 0, sizeof(*audio));
}

pocket_tts_status pocket_tts_session_create(
    pocket_tts_engine* engine,
    const pocket_tts_voice* voice,
    const pocket_tts_generation_options* options,
    pocket_tts_session** out_session) {
    return run_guarded([&]() -> pocket_tts_status {
        if (engine == nullptr || voice == nullptr || out_session == nullptr) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Engine, voice, and out_session must not be null.");
        }
        *out_session = nullptr;
        const pocket_tts::GenerationOptions cpp_opts =
            to_cpp_generation_options(options);
        auto sess = std::make_unique<pocket_tts_session>(
            engine->engine, voice->voice, cpp_opts);
        *out_session = sess.release();
        return POCKET_TTS_OK;
    });
}

pocket_tts_status pocket_tts_session_create_active(
    pocket_tts_engine* engine,
    const pocket_tts_generation_options* options,
    pocket_tts_session** out_session) {
    return run_guarded([&]() -> pocket_tts_status {
        if (engine == nullptr || out_session == nullptr) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Engine and out_session must not be null.");
        }
        *out_session = nullptr;
        const pocket_tts::GenerationOptions cpp_opts =
            to_cpp_generation_options(options);
        auto sess = std::make_unique<pocket_tts_session>(
            engine->engine, cpp_opts);
        *out_session = sess.release();
        return POCKET_TTS_OK;
    });
}

void pocket_tts_session_destroy(pocket_tts_session* session) {
    delete session;
}

pocket_tts_status pocket_tts_session_append_text(
    pocket_tts_session* session,
    const char* text,
    size_t length) {
    return run_guarded([&]() -> pocket_tts_status {
        if (session == nullptr || (text == nullptr && length > 0)) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Session must not be null and text must not be null when length > 0.");
        }
        const std::string_view sv =
            (text == nullptr) ? std::string_view() : std::string_view(text, length);
        session->session.append_text(sv);
        return POCKET_TTS_OK;
    });
}

pocket_tts_status pocket_tts_session_flush(pocket_tts_session* session) {
    return run_guarded([&]() -> pocket_tts_status {
        if (session == nullptr) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Session must not be null.");
        }
        session->session.flush();
        return POCKET_TTS_OK;
    });
}

pocket_tts_status pocket_tts_session_cancel(pocket_tts_session* session) {
    return run_guarded([&]() -> pocket_tts_status {
        if (session == nullptr) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Session must not be null.");
        }
        session->session.cancel();
        return POCKET_TTS_OK;
    });
}

pocket_tts_status pocket_tts_session_reset(pocket_tts_session* session) {
    return run_guarded([&]() -> pocket_tts_status {
        if (session == nullptr) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Session must not be null.");
        }
        session->session.reset();
        return POCKET_TTS_OK;
    });
}

pocket_tts_status pocket_tts_session_next_chunk(
    pocket_tts_session* session,
    pocket_tts_audio* out_chunk,
    int* out_has_chunk) {
    return run_guarded([&]() -> pocket_tts_status {
        if (session == nullptr || out_chunk == nullptr || out_has_chunk == nullptr) {
            return set_error(
                POCKET_TTS_ERROR_INVALID_ARGUMENT,
                "Session, out_chunk, and out_has_chunk must not be null.");
        }
        std::memset(out_chunk, 0, sizeof(*out_chunk));
        *out_has_chunk = 0;
        const std::optional<pocket_tts::GenerationChunk> chunk =
            session->session.next_chunk();
        if (!chunk.has_value()) {
            return POCKET_TTS_OK;
        }
        const pocket_tts_status copy_status =
            copy_samples_to_c_audio(chunk->samples, out_chunk);
        if (copy_status != POCKET_TTS_OK) {
            return copy_status;
        }
        out_chunk->sample_rate = chunk->sample_rate;
        out_chunk->channels = chunk->channels;
        out_chunk->frames_generated = chunk->frames_generated;
        out_chunk->first_audio_latency_seconds =
            session->session.first_audio_latency_seconds();
        out_chunk->total_generation_seconds = 0.0;
        out_chunk->is_final = chunk->final ? 1 : 0;
        *out_has_chunk = 1;
        return POCKET_TTS_OK;
    });
}

int pocket_tts_session_is_finished(const pocket_tts_session* session) {
    if (session == nullptr) {
        return 1;
    }
    return session->session.is_finished() ? 1 : 0;
}

double pocket_tts_session_first_audio_latency_seconds(
    const pocket_tts_session* session) {
    if (session == nullptr) {
        return 0.0;
    }
    return session->session.first_audio_latency_seconds();
}

} // extern "C"
