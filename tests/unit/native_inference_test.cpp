#include "pocket_tts/engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5 && argc != 6) {
        std::cerr << "Expected model, tokenizer, voice, optional backend, "
                     "and optional cloned voice output.\n";
        return 2;
    }

    pocket_tts::ComputeBackend backend = pocket_tts::ComputeBackend::CPU;
    if (argc >= 5) {
        const std::string backend_arg = argv[4];
        if (backend_arg == "cuda") {
            backend = pocket_tts::ComputeBackend::CUDA;
        } else if (backend_arg == "cpu") {
            backend = pocket_tts::ComputeBackend::CPU;
        } else {
            std::cerr << "Optional backend must be 'cpu' or 'cuda'.\n";
            return 2;
        }
    }

    try {
        pocket_tts::Engine engine;
        bool rejected_missing_model = false;
        try {
            engine.load("missing.gguf", argv[2], backend);
        } catch (const std::exception&) {
            rejected_missing_model = true;
        }
        if (!rejected_missing_model) {
            std::cerr << "Engine accepted a missing model.\n";
            return 1;
        }
        engine.load(argv[1], argv[2], backend);
        bool rejected_missing_voice = false;
        try {
            engine.load_voice("missing.safetensors");
        } catch (const std::exception&) {
            rejected_missing_voice = true;
        }
        if (!rejected_missing_voice) {
            std::cerr << "Engine accepted a missing voice state.\n";
            return 1;
        }
        engine.load_voice(argv[3]);

        std::vector<float> reference_pcm(24000);
        for (std::size_t index = 0; index < reference_pcm.size(); ++index) {
            reference_pcm[index] =
                0.2F * std::sin(
                    2.0F * 3.14159265358979323846F *
                    220.0F * static_cast<float>(index) / 24000.0F);
        }
        bool rejected_sample_rate = false;
        try {
            (void)engine.clone_voice(reference_pcm, 22050);
        } catch (const std::invalid_argument&) {
            rejected_sample_rate = true;
        }
        if (!rejected_sample_rate) {
            std::cerr << "Engine accepted unsupported cloning PCM sample rate.\n";
            return 1;
        }
        std::vector<float> invalid_pcm{std::numeric_limits<float>::quiet_NaN()};
        bool rejected_nonfinite_pcm = false;
        try {
            (void)engine.clone_voice(invalid_pcm, 24000);
        } catch (const std::invalid_argument&) {
            rejected_nonfinite_pcm = true;
        }
        if (!rejected_nonfinite_pcm) {
            std::cerr << "Engine accepted non-finite cloning PCM.\n";
            return 1;
        }
        std::vector<float> out_of_range_pcm{1.01F};
        bool rejected_out_of_range_pcm = false;
        try {
            (void)engine.clone_voice(out_of_range_pcm, 24000);
        } catch (const std::invalid_argument&) {
            rejected_out_of_range_pcm = true;
        }
        if (!rejected_out_of_range_pcm) {
            std::cerr << "Engine accepted out-of-range cloning PCM.\n";
            return 1;
        }
        bool rejected_empty_pcm = false;
        try {
            (void)engine.clone_voice(std::span<const float>{}, 24000);
        } catch (const std::invalid_argument&) {
            rejected_empty_pcm = true;
        }
        if (!rejected_empty_pcm) {
            std::cerr << "Engine accepted empty cloning PCM.\n";
            return 1;
        }

        const pocket_tts::VoiceState cloned_voice =
            engine.clone_voice(reference_pcm, 24000);
        if (cloned_voice.fingerprint().empty()) {
            std::cerr << "Cloned voice fingerprint is empty.\n";
            return 1;
        }
        const pocket_tts::VoiceState repeated_voice =
            engine.clone_voice(reference_pcm, 24000);
        if (repeated_voice.fingerprint() != cloned_voice.fingerprint()) {
            std::cerr << "Cloned voice fingerprint is not reproducible.\n";
            return 1;
        }
        std::vector<float> other_pcm(24000, 0.0F);
        const pocket_tts::VoiceState other_voice =
            engine.clone_voice(other_pcm, 24000);
        if (other_voice.fingerprint() == cloned_voice.fingerprint()) {
            std::cerr << "Different cloned voices have the same fingerprint.\n";
            return 1;
        }
        engine.load_voice(cloned_voice);

        pocket_tts::GenerationOptions options;
        options.temperature = 0.0F;
        options.eos_threshold = 1.0e6F;
        options.max_frames = 16;
#ifdef POCKET_TTS_TEST_WITH_OPENMP
        options.threads = 2;
#endif
        const auto first = engine.generate("This is a longer test.", options);
        options.threads = 0;
        const auto second = engine.generate("This is a longer test.", options);
        const bool backend_name_matches =
            backend == pocket_tts::ComputeBackend::CUDA
                ? first.ggml_backend.find("CUDA") != std::string::npos
                : first.ggml_backend == "CPU";
        const auto cloned = engine.generate("This is a longer test.", options);

        auto session = engine.create_session(cloned_voice, options);
        session.append_text("This is ");
        session.append_text("a longer test.");
        session.flush();
        std::vector<float> streamed_samples;
        std::size_t streamed_frames = 0;
        std::size_t final_chunk_count = 0;
        bool last_chunk_was_final = false;
        while (const auto chunk = session.next_chunk()) {
            streamed_samples.insert(
                streamed_samples.end(),
                chunk->samples.begin(),
                chunk->samples.end());
            streamed_frames += chunk->frames_generated;
            if (chunk->final) {
                ++final_chunk_count;
            }
            last_chunk_was_final = chunk->final;
        }
        if (streamed_samples != first.samples ||
            streamed_frames != first.frames_generated ||
            final_chunk_count != 1 || !last_chunk_was_final) {
            std::cerr << "Streamed generation differs from batch generation.\n";
            return 1;
        }
        session.cancel();
        if (session.next_chunk().has_value()) {
            std::cerr << "Cancelled generation session produced a chunk.\n";
            return 1;
        }
        session.reset();
        session.append_text("Hello world. ");
        const auto pre_flush_chunk = session.next_chunk();
        if (!pre_flush_chunk.has_value() || pre_flush_chunk->final) {
            std::cerr << "Incremental session failed to emit a non-final chunk before flush().\n";
            return 1;
        }
        session.append_text("Second sentence.");
        session.flush();
        bool saw_post_flush_final = false;
        while (const auto chunk = session.next_chunk()) {
            saw_post_flush_final = chunk->final;
        }
        if (!saw_post_flush_final) {
            std::cerr << "Incremental session did not mark the final chunk after flush().\n";
            return 1;
        }

        if (argc == 6) {
            const std::filesystem::path voice_output = argv[5];
            std::filesystem::remove(voice_output);
            engine.save_voice(cloned_voice, voice_output);
            pocket_tts::Engine reloaded_engine;
            reloaded_engine.load(argv[1], argv[2], backend);
            reloaded_engine.load_voice(voice_output);
            const auto reloaded =
                reloaded_engine.generate("This is a longer test.", options);
            if (reloaded.samples != first.samples) {
                std::cerr << "Reloaded cloned voice changed generation.\n";
                return 1;
            }
        }
#ifdef POCKET_TTS_TEST_WITH_OPENMP
        bool thread_outputs_match = true;
        for (const std::size_t thread_count : std::array<std::size_t, 4>{1, 2, 4, 8}) {
            options.threads = thread_count;
            const auto threaded = engine.generate("This is a longer test.", options);
            thread_outputs_match =
                thread_outputs_match && threaded.samples == second.samples;
        }
#else
        const bool thread_outputs_match = true;
#endif
        const std::array<double, 12> timings = {
            first.model_load_seconds,
            first.voice_load_seconds,
            first.text_preparation_seconds,
            first.prompt_seconds,
            first.flow_seconds,
            first.mimi_seconds,
            first.mimi_embedding_seconds,
            first.mimi_transformer_seconds,
            first.mimi_decoder_seconds,
            first.mimi_decoder_conv1d_seconds,
            first.mimi_decoder_convtranspose_seconds,
            first.total_generation_seconds};
        const auto valid_layer_timings = [](const auto& layer_timings) {
            return std::all_of(
                layer_timings.begin(),
                layer_timings.end(),
                [](double seconds) {
                    return std::isfinite(seconds) && seconds > 0.0;
                });
        };

        if (first.sample_rate != 24000 || second.sample_rate != first.sample_rate ||
            first.channels != 1 || second.channels != first.channels ||
            first.samples.size() != 16U * 1920U ||
            first.frames_generated != 16 || first.text_chunks != 1 ||
            !backend_name_matches ||
            second.samples.size() != first.samples.size() ||
            first.samples != second.samples ||
            first.samples != cloned.samples ||
            first.mimi_decoder_seconds <= 0.0 ||
            first.flow_prompt_token_count != 0 ||
            first.flow_prompt_hidden_size != 0 ||
            !std::all_of(
                first.flow_prompt_layer_outputs.begin(),
                first.flow_prompt_layer_outputs.end(),
                [](const std::vector<float>& layer_output) {
                    return layer_output.empty();
                }) ||
            first.flow_sampler_hidden_size != 0 ||
            !std::all_of(
                first.flow_sampler_block_outputs.begin(),
                first.flow_sampler_block_outputs.end(),
                [](const std::vector<float>& block_output) {
                    return block_output.empty();
                }) ||
            first.mimi_transformer_frames != 0 ||
            first.mimi_transformer_second_call_frames != 0 ||
            first.mimi_transformer_capture_call_count != 0 ||
            first.mimi_transformer_hidden_size != 0 ||
            !std::all_of(
                first.mimi_transformer_layer_outputs.begin(),
                first.mimi_transformer_layer_outputs.end(),
                [](const std::vector<float>& layer_output) {
                    return layer_output.empty();
                }) ||
            !std::all_of(
                first.mimi_transformer_second_call_layer_outputs.begin(),
                first.mimi_transformer_second_call_layer_outputs.end(),
                [](const std::vector<float>& layer_output) {
                    return layer_output.empty();
                }) ||
            !valid_layer_timings(first.flow_backbone_layer_seconds) ||
            !valid_layer_timings(first.flow_net_block_seconds) ||
            !thread_outputs_match ||
            !std::all_of(first.samples.begin(), first.samples.end(), [](float sample) {
                return std::isfinite(sample);
            }) ||
            !std::all_of(
                timings.begin(),
                timings.end(),
                [](double seconds) {
                    return std::isfinite(seconds) && seconds >= 0.0;
                })) {
            std::cerr
                << "Native inference output or repeated-generation state is invalid "
                   "(frames="
                << first.frames_generated
                << ", samples=" << first.samples.size()
                << ", Mimi decoder graph seconds=" << first.mimi_decoder_seconds
                << ").\n";
            return 1;
        }
    } catch (const std::exception& error) {
        if (backend == pocket_tts::ComputeBackend::CUDA &&
            std::string(error.what()) ==
                "GGML CUDA backend has no available device.") {
            std::cout << "SKIP: GGML CUDA backend has no available device.\n";
            return 77;
        }
        std::cerr << "Native inference test failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
