#include "pocket_tts/engine.hpp"
#include "pocket_tts_wav.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>

namespace {

std::size_t parse_size_argument(const std::string& value, const char* name) {
    if (value.empty() ||
        value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument(std::string(name) + " must be a non-negative integer.");
    }
    const unsigned long long parsed = std::stoull(value);
    if (parsed > std::numeric_limits<std::size_t>::max()) {
        throw std::out_of_range(std::string(name) + " is too large.");
    }
    return static_cast<std::size_t>(parsed);
}

float parse_float_argument(const std::string& value, const char* name) {
    std::size_t consumed = 0;
    const float parsed = std::stof(value, &consumed);
    if (consumed != value.size()) {
        throw std::invalid_argument(std::string(name) + " must be a number.");
    }
    return parsed;
}

} // namespace

int main(int argc, char** argv) {
    std::filesystem::path model;
    std::filesystem::path tokenizer;
    std::filesystem::path voice;
    std::filesystem::path clone_voice_wav;
    std::filesystem::path save_voice_path;
    std::filesystem::path output;
    std::string text;
    std::string language;
    pocket_tts::ComputeBackend backend = pocket_tts::ComputeBackend::CPU;
    float temperature = 0.3F;
    float eos_threshold = -4.0F;
    bool eos_threshold_explicit = false;
    std::uint32_t seed = 0;
    std::size_t threads = 0;
    std::size_t max_frames = 2048;
    std::size_t max_tokens = 50;
    std::size_t sampler_decode_steps = 1;
    std::size_t decoder_batch_frames = 1;
    std::optional<float> noise_clamp;
    std::optional<std::size_t> frames_after_eos;
    bool clean_voice_prompt = false;
    bool resample_voice = false;
    std::optional<float> max_voice_seconds;
    bool remove_semicolons = false;
    bool append_terminal_punctuation = true;
    bool capitalize_first_letter = true;
    bool pad_with_spaces_for_short_inputs = false;
    bool teacher_force_previous_chunk = false;
    bool enable_pipeline = false;
    bool stream_mode = false;
    bool show_model_info = false;
    bool json_output = false;
    bool capture_flow_prompt_activations = false;
    bool capture_flow_sampler_activations = false;
    bool capture_mimi_transformer_activations = false;

    try {
        for (int i = 1; i < argc; ++i) {
            std::string argument = argv[i];
            auto next_value = [&]() -> std::string {
                if (++i >= argc) {
                    throw std::invalid_argument(
                        "Missing value for " + argument + ".");
                }
                return argv[i];
            };
            if (argument == "-m" || argument == "--model") {
                model = next_value();
            } else if (argument == "-t" || argument == "--text") {
                text = next_value();
            } else if (argument == "-v" || argument == "--voice") {
                voice = next_value();
            } else if (argument == "--clone-voice") {
                clone_voice_wav = next_value();
            } else if (argument == "--save-voice") {
                save_voice_path = next_value();
            } else if (argument == "-o" || argument == "--output") {
                output = next_value();
            } else if (argument == "--tokenizer") {
                tokenizer = next_value();
            } else if (argument == "--language") {
                language = next_value();
            } else if (argument == "--backend") {
                const std::string value = next_value();
                if (value == "cpu") {
                    backend = pocket_tts::ComputeBackend::CPU;
                } else if (value == "cuda") {
                    backend = pocket_tts::ComputeBackend::CUDA;
                } else if (value == "metal") {
                    backend = pocket_tts::ComputeBackend::Metal;
                } else if (value == "vulkan") {
                    backend = pocket_tts::ComputeBackend::Vulkan;
                } else {
                    throw std::invalid_argument(
                        "backend must be 'cpu', 'cuda', 'metal', or 'vulkan'.");
                }
            } else if (argument == "--temperature") {
                temperature = parse_float_argument(next_value(), "temperature");
            } else if (argument == "--eos-threshold") {
                eos_threshold = parse_float_argument(next_value(), "EOS threshold");
                eos_threshold_explicit = true;
            } else if (argument == "--seed") {
                const std::size_t parsed = parse_size_argument(next_value(), "seed");
                if (parsed > std::numeric_limits<std::uint32_t>::max()) {
                    throw std::out_of_range("Seed exceeds the supported range.");
                }
                seed = static_cast<std::uint32_t>(parsed);
            } else if (argument == "--threads") {
                threads = parse_size_argument(next_value(), "thread count");
                if (threads >
                    static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                    throw std::out_of_range("Thread count exceeds the supported range.");
                }
            } else if (argument == "--max-frames") {
                max_frames = parse_size_argument(next_value(), "maximum frames");
            } else if (argument == "--max-tokens") {
                max_tokens = parse_size_argument(next_value(), "maximum tokens");
            } else if (argument == "--sampler-decode-steps") {
                sampler_decode_steps =
                    parse_size_argument(next_value(), "sampler decode steps");
            } else if (argument == "--decoder-batch-frames") {
                decoder_batch_frames =
                    parse_size_argument(next_value(), "decoder batch frames");
            } else if (argument == "--clean-voice-prompt") {
                clean_voice_prompt = true;
            } else if (argument == "--resample-voice") {
                resample_voice = true;
            } else if (argument == "--max-voice-seconds") {
                max_voice_seconds =
                    parse_float_argument(next_value(), "max voice seconds");
            } else if (argument == "--noise-clamp") {
                noise_clamp = parse_float_argument(next_value(), "noise clamp");
            } else if (argument == "--frames-after-eos") {
                frames_after_eos =
                    parse_size_argument(next_value(), "frames after EOS");
            } else if (argument == "--remove-semicolons") {
                remove_semicolons = true;
            } else if (argument == "--no-terminal-punctuation") {
                append_terminal_punctuation = false;
            } else if (argument == "--no-capitalize-first-letter") {
                capitalize_first_letter = false;
            } else if (argument == "--pad-short-prompts") {
                pad_with_spaces_for_short_inputs = true;
            } else if (argument == "--teacher-force-previous-chunk") {
                teacher_force_previous_chunk = true;
            } else if (argument == "--pipeline") {
                enable_pipeline = true;
            } else if (argument == "--stream") {
                stream_mode = true;
            } else if (argument == "--model-info") {
                show_model_info = true;
            } else if (argument == "--json") {
                json_output = true;
            } else if (argument == "--capture-flow-prompt") {
                capture_flow_prompt_activations = true;
            } else if (argument == "--capture-flow-sampler") {
                capture_flow_sampler_activations = true;
            } else if (argument == "--capture-mimi-transformer") {
                capture_mimi_transformer_activations = true;
            } else if (argument == "-h" || argument == "--help") {
                std::cout
                    << "Usage: pocket-tts-generate -m model.gguf --tokenizer tokenizer.model|tokenizer.json "
                       "(-v voice.safetensors | --clone-voice reference.wav) -t text -o output.wav "
                       "[--save-voice cloned.safetensors] [--clean-voice-prompt] [--resample-voice] "
                       "[--max-voice-seconds sec] [--language lang] [--stream] [--pipeline] [--model-info] "
                       "[--temperature value] [--eos-threshold value] [--seed value] "
                       "[--threads value] [--backend cpu|cuda|metal|vulkan] [--decoder-batch-frames 1..8] "
                       "[--max-frames value] [--sampler-decode-steps value] "
                       "[--max-tokens value] [--noise-clamp value] "
                       "[--frames-after-eos value] [--teacher-force-previous-chunk] "
                       "[--remove-semicolons] [--no-terminal-punctuation] "
                       "[--no-capitalize-first-letter] [--pad-short-prompts] [--json] "
                       "[--capture-flow-prompt] [--capture-flow-sampler] "
                       "[--capture-mimi-transformer]\n";
                return 0;
            } else {
                std::cerr << "Unknown argument: " << argument << '\n';
                return 2;
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "Invalid command-line argument: " << error.what() << '\n';
        return 2;
    }

    if (show_model_info) {
        if (model.empty() || tokenizer.empty()) {
            std::cerr << "--model-info requires -m and --tokenizer.\n";
            return 2;
        }
        try {
            pocket_tts::Engine engine;
            engine.load(model, tokenizer, backend);
            const auto info = engine.model_info();
            if (json_output) {
                std::cout << "{\"model_name\":\"" << info.name
                          << "\",\"architecture\":\"" << info.architecture
                          << "\",\"language\":\"" << info.language
                          << "\",\"flow_type\":\"" << info.flow_type
                          << "\",\"quantization\":\"" << info.quantization
                          << "\",\"ggml_backend\":\"" << info.ggml_backend
                          << "\",\"sample_rate\":" << info.sample_rate
                          << ",\"flow_num_layers\":" << info.flow_num_layers
                          << ",\"flow_d_model\":" << info.flow_d_model
                          << ",\"flow_attn_dim\":" << info.flow_attn_dim
                          << ",\"flow_num_heads\":" << info.flow_num_heads
                          << ",\"flow_num_kv_heads\":" << info.flow_num_kv_heads
                          << ",\"latent_dimension\":" << info.latent_dimension
                          << ",\"mimi_decoder_num_layers\":" << info.mimi_decoder_num_layers
                          << ",\"mimi_decoder_d_model\":" << info.mimi_decoder_d_model
                          << ",\"mimi_decoder_context\":" << info.mimi_decoder_context
                          << ",\"insert_bos_before_voice\":"
                          << (info.insert_bos_before_voice ? "true" : "false")
                          << ",\"has_voice_cloning\":"
                          << (info.has_voice_cloning ? "true" : "false")
                          << ",\"default_eos_threshold\":"
                          << info.default_eos_threshold << "}\n";
            } else {
                std::cout << "Model: " << info.name << " (" << info.architecture << ")\n"
                          << "Language: " << info.language << '\n'
                          << "Flow type: " << info.flow_type << '\n'
                          << "Quantization: " << info.quantization << '\n'
                          << "Backend: " << info.ggml_backend << '\n'
                          << "Flow LM: " << info.flow_num_layers << "L x "
                          << info.flow_d_model << "d (attn=" << info.flow_attn_dim
                          << ", " << info.flow_num_heads << "q/" << info.flow_num_kv_heads
                          << "kv heads, z_dim=" << info.latent_dimension << ")\n"
                          << "Mimi decoder: " << info.mimi_decoder_num_layers
                          << "L x " << info.mimi_decoder_d_model << "d (context="
                          << info.mimi_decoder_context << ")\n"
                          << "BOS before voice: "
                          << (info.insert_bos_before_voice ? "yes" : "no") << '\n'
                          << "Voice cloning: "
                          << (info.has_voice_cloning ? "yes" : "no") << '\n'
                          << "Default EOS threshold: " << info.default_eos_threshold
                          << '\n';
            }
            return 0;
        } catch (const std::exception& error) {
            std::cerr << "Model inspection failed: " << error.what() << '\n';
            return 1;
        }
    }

    if (!voice.empty() && !clone_voice_wav.empty()) {
        std::cerr << "Specify either -v/--voice or --clone-voice, not both.\n";
        return 2;
    }
    if (model.empty() || tokenizer.empty() ||
        (voice.empty() && clone_voice_wav.empty()) ||
        (save_voice_path.empty() && (text.empty() || output.empty()))) {
        std::cerr << "Required arguments: -m --tokenizer (-v | --clone-voice) -t -o\n";
        return 2;
    }
    if ((capture_flow_prompt_activations || capture_flow_sampler_activations ||
         capture_mimi_transformer_activations) &&
        !json_output) {
        std::cerr << "Activation capture requires --json.\n";
        return 2;
    }

    try {
        pocket_tts::Engine engine;
        engine.load(model, tokenizer, backend);
        const auto info = engine.model_info();
        if (!eos_threshold_explicit) {
            eos_threshold = info.default_eos_threshold;
        }
        pocket_tts::VoiceState active_voice;
        bool has_cloned_voice = false;
        if (!clone_voice_wav.empty()) {
            const auto wav = pocket_tts::detail::read_wav(clone_voice_wav);
            pocket_tts::VoiceCloneOptions voice_options =
                clean_voice_prompt ? pocket_tts::VoiceCloneOptions::enhanced()
                                   : pocket_tts::VoiceCloneOptions::exact_upstream();
            if (resample_voice) {
                voice_options.resample_to_model_rate = true;
            }
            if (max_voice_seconds.has_value()) {
                voice_options.max_duration_seconds = *max_voice_seconds;
            }
            const auto analysis =
                pocket_tts::analyze_voice_prompt(wav.samples, wav.sample_rate);
            for (const auto& warning : analysis.warnings) {
                std::cerr << "[voice-prompt] " << warning << '\n';
            }
            active_voice =
                engine.clone_voice(wav.samples, wav.sample_rate, voice_options);
            has_cloned_voice = true;
            if (!save_voice_path.empty()) {
                engine.save_voice(active_voice, save_voice_path);
            }
            engine.load_voice(active_voice);
        } else {
            engine.load_voice(voice);
        }
        if (text.empty() && !save_voice_path.empty()) {
            std::cout << "Saved cloned voice to " << save_voice_path << '\n';
            return 0;
        }

        pocket_tts::GenerationOptions options;
        options.temperature = temperature;
        options.eos_threshold = eos_threshold;
        options.seed = seed;
        options.threads = threads;
        options.max_frames = max_frames;
        options.max_tokens = max_tokens;
        options.sampler_decode_steps = sampler_decode_steps;
        options.decoder_batch_frames = decoder_batch_frames;
        options.noise_clamp = noise_clamp;
        options.frames_after_eos = frames_after_eos;
        options.language = language;
        options.remove_semicolons = remove_semicolons;
        options.append_terminal_punctuation = append_terminal_punctuation;
        options.capitalize_first_letter = capitalize_first_letter;
        options.pad_with_spaces_for_short_inputs = pad_with_spaces_for_short_inputs;
        options.teacher_force_previous_chunk = teacher_force_previous_chunk;
        options.enable_pipeline = enable_pipeline;
        options.capture_flow_prompt_activations = capture_flow_prompt_activations;
        options.capture_flow_sampler_activations = capture_flow_sampler_activations;
        options.capture_mimi_transformer_activations =
            capture_mimi_transformer_activations;

        pocket_tts::GenerationResult result;
        if (stream_mode) {
            const auto stream_started = std::chrono::steady_clock::now();
            auto session = has_cloned_voice
                               ? engine.create_session(active_voice, options)
                               : engine.create_session(options);
            session.append_text(text);
            session.flush();
            result.sample_rate = info.sample_rate;
            result.channels = 1;
            result.ggml_backend = info.ggml_backend;
            while (const auto chunk = session.next_chunk()) {
                result.samples.insert(
                    result.samples.end(),
                    chunk->samples.begin(),
                    chunk->samples.end());
                result.frames_generated += chunk->frames_generated;
            }
            result.text_chunks = result.frames_generated > 0 ? 1 : 0;
            result.first_audio_latency_seconds = session.first_audio_latency_seconds();
            result.total_generation_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - stream_started).count();
        } else {
            result = engine.generate(text, options);
        }

        pocket_tts::detail::write_wav(
            output,
            result.samples,
            result.sample_rate,
            result.channels);
        if (json_output) {
            std::cout << std::setprecision(9)
                      << "{\"ggml_backend\":\"" << result.ggml_backend
                      << "\",\"sample_rate\":" << result.sample_rate
                      << ",\"samples\":" << result.samples.size()
                      << ",\"frames_generated\":" << result.frames_generated
                      << ",\"text_chunks\":" << result.text_chunks
                      << ",\"model_load_seconds\":" << result.model_load_seconds
                      << ",\"voice_load_seconds\":" << result.voice_load_seconds
                      << ",\"text_preparation_seconds\":"
                      << result.text_preparation_seconds
                      << ",\"first_audio_latency_seconds\":"
                      << result.first_audio_latency_seconds
                      << ",\"prompt_seconds\":" << result.prompt_seconds
                      << ",\"flow_seconds\":" << result.flow_seconds
                      << ",\"mimi_seconds\":" << result.mimi_seconds
                      << ",\"mimi_embedding_seconds\":"
                      << result.mimi_embedding_seconds
                      << ",\"mimi_transformer_seconds\":"
                      << result.mimi_transformer_seconds
                      << ",\"mimi_transformer_layer_seconds\":[";
            for (std::size_t i = 0;
                 i < result.mimi_transformer_layer_seconds.size();
                 ++i) {
                if (i != 0) {
                    std::cout << ',';
                }
                std::cout << result.mimi_transformer_layer_seconds[i];
            }
            std::cout
                      << "],\"mimi_transformer_ggml_projection_seconds\":[";
            for (std::size_t i = 0;
                 i < result.mimi_transformer_ggml_projection_seconds.size();
                 ++i) {
                if (i != 0) {
                    std::cout << ',';
                }
                std::cout << result.mimi_transformer_ggml_projection_seconds[i];
            }
            std::cout
                      << "],\"mimi_transformer_ggml_out_proj_seconds\":[";
            for (std::size_t i = 0;
                 i < result.mimi_transformer_ggml_out_proj_seconds.size();
                 ++i) {
                if (i != 0) {
                    std::cout << ',';
                }
                std::cout << result.mimi_transformer_ggml_out_proj_seconds[i];
            }
            std::cout
                      << "],\"mimi_transformer_ggml_linear1_seconds\":[";
            for (std::size_t i = 0;
                 i < result.mimi_transformer_ggml_linear1_seconds.size();
                 ++i) {
                if (i != 0) {
                    std::cout << ',';
                }
                std::cout << result.mimi_transformer_ggml_linear1_seconds[i];
            }
            std::cout
                      << "],\"mimi_transformer_ggml_linear2_seconds\":[";
            for (std::size_t i = 0;
                 i < result.mimi_transformer_ggml_linear2_seconds.size();
                 ++i) {
                if (i != 0) {
                    std::cout << ',';
                }
                std::cout << result.mimi_transformer_ggml_linear2_seconds[i];
            }
            std::cout
                      << "],\"mimi_decoder_seconds\":"
                      << result.mimi_decoder_seconds
                      << ",\"mimi_decoder_conv1d_seconds\":"
                      << result.mimi_decoder_conv1d_seconds
                      << ",\"mimi_decoder_convtranspose_seconds\":"
                      << result.mimi_decoder_convtranspose_seconds
                      << ",\"flow_backbone_layer_seconds\":[";
            for (std::size_t i = 0; i < result.flow_backbone_layer_seconds.size(); ++i) {
                if (i != 0) {
                    std::cout << ',';
                }
                std::cout << result.flow_backbone_layer_seconds[i];
            }
            std::cout << "],\"flow_net_block_seconds\":[";
            for (std::size_t i = 0; i < result.flow_net_block_seconds.size(); ++i) {
                if (i != 0) {
                    std::cout << ',';
                }
                std::cout << result.flow_net_block_seconds[i];
            }
            std::cout << ']';
            if (capture_flow_prompt_activations) {
                std::cout << ",\"flow_prompt_token_count\":"
                          << result.flow_prompt_token_count
                          << ",\"flow_prompt_hidden_size\":"
                          << result.flow_prompt_hidden_size
                          << ",\"flow_prompt_layer_outputs\":[";
                for (std::size_t layer = 0;
                     layer < result.flow_prompt_layer_outputs.size();
                     ++layer) {
                    if (layer != 0) {
                        std::cout << ',';
                    }
                    std::cout << '[';
                    const auto& values = result.flow_prompt_layer_outputs[layer];
                    for (std::size_t i = 0; i < values.size(); ++i) {
                        if (i != 0) {
                            std::cout << ',';
                        }
                        std::cout << values[i];
                    }
                    std::cout << ']';
                }
                std::cout << ']';
            }
            if (capture_flow_sampler_activations) {
                std::cout << ",\"flow_sampler_hidden_size\":"
                          << result.flow_sampler_hidden_size
                          << ",\"flow_sampler_block_outputs\":[";
                for (std::size_t block = 0;
                     block < result.flow_sampler_block_outputs.size();
                     ++block) {
                    if (block != 0) {
                        std::cout << ',';
                    }
                    std::cout << '[';
                    const auto& values = result.flow_sampler_block_outputs[block];
                    for (std::size_t i = 0; i < values.size(); ++i) {
                        if (i != 0) {
                            std::cout << ',';
                        }
                        std::cout << values[i];
                    }
                    std::cout << ']';
                }
                std::cout << ']';
            }
            if (capture_mimi_transformer_activations) {
                std::cout << ",\"mimi_transformer_frames\":"
                          << result.mimi_transformer_frames
                          << ",\"mimi_transformer_second_call_frames\":"
                          << result.mimi_transformer_second_call_frames
                          << ",\"mimi_transformer_capture_call_count\":"
                          << result.mimi_transformer_capture_call_count
                          << ",\"mimi_transformer_hidden_size\":"
                          << result.mimi_transformer_hidden_size
                          << ",\"mimi_transformer_layer_outputs\":[";
                for (std::size_t layer = 0;
                     layer < result.mimi_transformer_layer_outputs.size();
                     ++layer) {
                    if (layer != 0) {
                        std::cout << ',';
                    }
                    std::cout << '[';
                    const auto& values =
                        result.mimi_transformer_layer_outputs[layer];
                    for (std::size_t i = 0; i < values.size(); ++i) {
                        if (i != 0) {
                            std::cout << ',';
                        }
                        std::cout << values[i];
                    }
                    std::cout << ']';
                }
                std::cout << "],\"mimi_transformer_second_call_layer_outputs\":[";
                for (std::size_t layer = 0;
                     layer <
                         result.mimi_transformer_second_call_layer_outputs.size();
                     ++layer) {
                    if (layer != 0) {
                        std::cout << ',';
                    }
                    std::cout << '[';
                    const auto& values =
                        result.mimi_transformer_second_call_layer_outputs[layer];
                    for (std::size_t i = 0; i < values.size(); ++i) {
                        if (i != 0) {
                            std::cout << ',';
                        }
                        std::cout << values[i];
                    }
                    std::cout << ']';
                }
                std::cout << ']';
            }
            std::cout << ",\"total_generation_seconds\":"
                      << result.total_generation_seconds << "}\n";
        } else {
            std::cout << "Wrote " << result.samples.size()
                      << " samples to " << output << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << "Generation failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
