#ifndef POCKET_TTS_C_H
#define POCKET_TTS_C_H

#include <stddef.h>
#include <stdint.h>

#if defined(POCKET_TTS_SHARED)
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(POCKET_TTS_BUILDING_DLL)
#      define POCKET_TTS_API __declspec(dllexport)
#    else
#      define POCKET_TTS_API __declspec(dllimport)
#    endif
#  elif defined(__GNUC__) && __GNUC__ >= 4
#    define POCKET_TTS_API __attribute__((visibility("default")))
#  else
#    define POCKET_TTS_API
#  endif
#else
#  define POCKET_TTS_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define POCKET_TTS_C_API_VERSION_MAJOR 1
#define POCKET_TTS_C_API_VERSION_MINOR 0

#ifdef __cplusplus
typedef enum pocket_tts_status : int {
#else
typedef enum pocket_tts_status {
#endif
    POCKET_TTS_OK = 0,
    POCKET_TTS_ERROR_INVALID_ARGUMENT = 1,
    POCKET_TTS_ERROR_LOGIC = 2,
    POCKET_TTS_ERROR_RUNTIME = 3,
    POCKET_TTS_ERROR_OUT_OF_MEMORY = 4
} pocket_tts_status;

#ifdef __cplusplus
typedef enum pocket_tts_backend : int {
#else
typedef enum pocket_tts_backend {
#endif
    POCKET_TTS_BACKEND_CPU = 0,
    POCKET_TTS_BACKEND_CUDA = 1,
    POCKET_TTS_BACKEND_METAL = 2,
    POCKET_TTS_BACKEND_VULKAN = 3
} pocket_tts_backend;

typedef struct pocket_tts_engine pocket_tts_engine;
typedef struct pocket_tts_voice pocket_tts_voice;
typedef struct pocket_tts_session pocket_tts_session;

typedef struct pocket_tts_generation_options {
    float temperature;
    float eos_threshold;
    size_t max_frames;
    size_t max_tokens;
    size_t threads;
    uint32_t seed;
    size_t sampler_decode_steps;
    int has_noise_clamp;
    float noise_clamp;
    int has_frames_after_eos;
    size_t frames_after_eos;
    size_t decoder_batch_frames;
    int teacher_force_previous_chunk;
    int append_terminal_punctuation;
    int capitalize_first_letter;
    int pad_with_spaces_for_short_inputs;
    int remove_semicolons;
    int enable_pipeline;
    const char* language;
} pocket_tts_generation_options;

typedef struct pocket_tts_voice_clone_options {
    int resample_to_model_rate;
    int remove_dc_offset;
    float high_pass_hz;
    int trim_leading_silence;
    float max_duration_seconds;
    float noise_gate_strength;
    int normalize_rms;
    float target_rms_dbfs;
    int end_on_pause;
} pocket_tts_voice_clone_options;

typedef struct pocket_tts_model_info {
    char architecture[64];
    char name[128];
    char quantization[64];
    char language[64];
    char flow_type[64];
    char ggml_backend[64];
    uint32_t sample_rate;
    float frame_rate;
    uint32_t latent_dimension;
    uint32_t flow_num_layers;
    uint32_t flow_d_model;
    uint32_t flow_num_heads;
    uint32_t flow_num_kv_heads;
    uint32_t mimi_decoder_num_layers;
    uint32_t mimi_decoder_d_model;
    int has_voice_cloning;
    float default_temperature;
    float default_eos_threshold;
} pocket_tts_model_info;

typedef struct pocket_tts_audio {
    float* samples;
    size_t sample_count;
    uint32_t sample_rate;
    uint32_t channels;
    size_t frames_generated;
    double first_audio_latency_seconds;
    double total_generation_seconds;
    int is_final;
} pocket_tts_audio;

POCKET_TTS_API const char* pocket_tts_version_string(void);
POCKET_TTS_API const char* pocket_tts_last_error(void);

POCKET_TTS_API pocket_tts_generation_options pocket_tts_generation_options_default(void);
POCKET_TTS_API pocket_tts_voice_clone_options pocket_tts_voice_clone_options_exact(void);
POCKET_TTS_API pocket_tts_voice_clone_options pocket_tts_voice_clone_options_enhanced(void);

POCKET_TTS_API pocket_tts_engine* pocket_tts_engine_create(void);
POCKET_TTS_API void pocket_tts_engine_destroy(pocket_tts_engine* engine);

POCKET_TTS_API pocket_tts_status pocket_tts_engine_load(
    pocket_tts_engine* engine,
    const char* gguf_path,
    const char* tokenizer_path,
    pocket_tts_backend backend);

POCKET_TTS_API pocket_tts_status pocket_tts_engine_load_from_memory(
    pocket_tts_engine* engine,
    const uint8_t* gguf_bytes,
    size_t gguf_size,
    const uint8_t* tokenizer_bytes,
    size_t tokenizer_size,
    pocket_tts_backend backend);

POCKET_TTS_API pocket_tts_status pocket_tts_engine_model_info(
    const pocket_tts_engine* engine,
    pocket_tts_model_info* out_info);

POCKET_TTS_API pocket_tts_status pocket_tts_engine_load_voice(
    pocket_tts_engine* engine,
    const char* voice_state_path);

POCKET_TTS_API pocket_tts_status pocket_tts_engine_load_voice_from_memory(
    pocket_tts_engine* engine,
    const uint8_t* voice_state_bytes,
    size_t voice_state_size);

POCKET_TTS_API pocket_tts_status pocket_tts_engine_set_voice(
    pocket_tts_engine* engine,
    const pocket_tts_voice* voice);

POCKET_TTS_API pocket_tts_status pocket_tts_engine_clone_voice(
    pocket_tts_engine* engine,
    const float* mono_pcm,
    size_t sample_count,
    uint32_t sample_rate,
    const pocket_tts_voice_clone_options* options,
    pocket_tts_voice** out_voice);

POCKET_TTS_API pocket_tts_status pocket_tts_engine_save_voice(
    const pocket_tts_engine* engine,
    const pocket_tts_voice* voice,
    const char* voice_state_path);

POCKET_TTS_API void pocket_tts_voice_destroy(pocket_tts_voice* voice);
POCKET_TTS_API pocket_tts_status pocket_tts_voice_fingerprint(
    const pocket_tts_voice* voice,
    char* buffer,
    size_t buffer_size);

POCKET_TTS_API pocket_tts_status pocket_tts_engine_generate(
    pocket_tts_engine* engine,
    const char* text,
    const pocket_tts_generation_options* options,
    pocket_tts_audio* out_audio);

POCKET_TTS_API void pocket_tts_audio_free(pocket_tts_audio* audio);

POCKET_TTS_API pocket_tts_status pocket_tts_session_create(
    pocket_tts_engine* engine,
    const pocket_tts_voice* voice,
    const pocket_tts_generation_options* options,
    pocket_tts_session** out_session);

POCKET_TTS_API pocket_tts_status pocket_tts_session_create_active(
    pocket_tts_engine* engine,
    const pocket_tts_generation_options* options,
    pocket_tts_session** out_session);

POCKET_TTS_API void pocket_tts_session_destroy(pocket_tts_session* session);

POCKET_TTS_API pocket_tts_status pocket_tts_session_append_text(
    pocket_tts_session* session,
    const char* text,
    size_t length);

POCKET_TTS_API pocket_tts_status pocket_tts_session_flush(
    pocket_tts_session* session);

POCKET_TTS_API pocket_tts_status pocket_tts_session_cancel(
    pocket_tts_session* session);

POCKET_TTS_API pocket_tts_status pocket_tts_session_reset(
    pocket_tts_session* session);

POCKET_TTS_API pocket_tts_status pocket_tts_session_next_chunk(
    pocket_tts_session* session,
    pocket_tts_audio* out_chunk,
    int* out_has_chunk);

POCKET_TTS_API int pocket_tts_session_is_finished(
    const pocket_tts_session* session);

POCKET_TTS_API double pocket_tts_session_first_audio_latency_seconds(
    const pocket_tts_session* session);

#ifdef __cplusplus
}
#endif

#endif /* POCKET_TTS_C_H */
