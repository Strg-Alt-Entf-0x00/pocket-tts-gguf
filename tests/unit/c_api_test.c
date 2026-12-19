#include "pocket_tts/pocket_tts_c.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void require(int condition, const char* message) {
    if (!condition) {
        fprintf(stderr, "c_api_test failed: %s\n", message);
        exit(1);
    }
}

int main(void) {
    const char* version = pocket_tts_version_string();
    require(version != NULL && strlen(version) > 0, "version string must be non-empty");

    pocket_tts_generation_options gen_opts = pocket_tts_generation_options_default();
    require(gen_opts.temperature > 0.0f, "default temperature should be positive");
    require(gen_opts.max_frames > 0, "default max_frames should be positive");
    require(gen_opts.decoder_batch_frames == 1, "default decoder_batch_frames should be 1");
    require(gen_opts.enable_pipeline == 0, "default enable_pipeline should be 0");

    pocket_tts_voice_clone_options exact_opts = pocket_tts_voice_clone_options_exact();
    require(exact_opts.resample_to_model_rate == 0, "exact clone should not resample");
    require(exact_opts.remove_dc_offset == 0, "exact clone should not remove DC");
    require(exact_opts.high_pass_hz == 0.0f, "exact clone should disable high-pass");
    require(exact_opts.trim_leading_silence == 0, "exact clone should not trim leading silence");
    require(exact_opts.max_duration_seconds == 0.0f, "exact clone should not cap duration");
    require(exact_opts.noise_gate_strength == 0.0f, "exact clone should disable noise gate");
    require(exact_opts.normalize_rms == 0, "exact clone should not normalize RMS");
    require(exact_opts.end_on_pause == 1, "exact clone should keep upstream end_on_pause");

    pocket_tts_voice_clone_options enh_opts = pocket_tts_voice_clone_options_enhanced();
    require(enh_opts.resample_to_model_rate == 1, "enhanced clone should resample");
    require(enh_opts.remove_dc_offset == 1, "enhanced clone should remove DC");
    require(enh_opts.high_pass_hz > 0.0f, "enhanced clone should enable high-pass");
    require(enh_opts.trim_leading_silence == 1, "enhanced clone should trim leading silence");
    require(enh_opts.max_duration_seconds > 0.0f, "enhanced clone should cap duration");
    require(enh_opts.noise_gate_strength > 0.0f, "enhanced clone should enable noise gate");
    require(enh_opts.normalize_rms == 1, "enhanced clone should normalize RMS");
    require(enh_opts.end_on_pause == 1, "enhanced clone should end on pause");

    /* Safe no-op destroys on NULL */
    pocket_tts_engine_destroy(NULL);
    pocket_tts_voice_destroy(NULL);
    pocket_tts_session_destroy(NULL);
    pocket_tts_audio_free(NULL);
    require(pocket_tts_session_is_finished(NULL) == 1, "NULL session should report finished");

    pocket_tts_engine* engine = pocket_tts_engine_create();
    require(engine != NULL, "pocket_tts_engine_create must succeed");

    /* Null argument validation */
    require(
        pocket_tts_engine_load(NULL, "a", "b", POCKET_TTS_BACKEND_CPU) ==
            POCKET_TTS_ERROR_INVALID_ARGUMENT,
        "load(NULL) must return INVALID_ARGUMENT");
    require(strlen(pocket_tts_last_error()) > 0, "last_error must be populated on error");

    /* Logic errors before model load */
    pocket_tts_model_info info;
    require(
        pocket_tts_engine_model_info(engine, &info) == POCKET_TTS_ERROR_LOGIC,
        "model_info before load must return LOGIC");

    pocket_tts_audio audio;
    memset(&audio, 0, sizeof(audio));
    require(
        pocket_tts_engine_generate(engine, "hello", &gen_opts, &audio) ==
            POCKET_TTS_ERROR_LOGIC,
        "generate before load must return LOGIC");

    pocket_tts_session* session = NULL;
    require(
        pocket_tts_session_create_active(engine, &gen_opts, &session) ==
            POCKET_TTS_ERROR_LOGIC,
        "session_create_active before load must return LOGIC");
    require(session == NULL, "out_session must stay NULL on failure");

    /* Invalid backend enum */
    require(
        pocket_tts_engine_load(
            engine, "nonexistent.gguf", "nonexistent.json", (pocket_tts_backend)99) ==
            POCKET_TTS_ERROR_INVALID_ARGUMENT,
        "invalid backend enum must return INVALID_ARGUMENT");

    /* Truncated memory buffer load */
    const uint8_t tiny[4] = {0x47, 0x47, 0x55, 0x46};
    require(
        pocket_tts_engine_load_from_memory(
            engine, tiny, sizeof(tiny), tiny, sizeof(tiny), POCKET_TTS_BACKEND_CPU) ==
            POCKET_TTS_ERROR_RUNTIME,
        "truncated memory GGUF must return RUNTIME error");
    require(strlen(pocket_tts_last_error()) > 0, "last_error must describe truncated GGUF");

    pocket_tts_engine_destroy(engine);
    printf("pocket-tts C API test passed.\n");
    return 0;
}
