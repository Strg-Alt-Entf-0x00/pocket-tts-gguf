#include "pocket_tts/engine.hpp"

#include <limits>
#include <stdexcept>

namespace {

template <typename Exception, typename Operation>
bool throws_as(Operation&& operation) {
    try {
        operation();
    } catch (const Exception&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

} // namespace

int main() {
    pocket_tts::Engine engine;
    pocket_tts::GenerationOptions options;

#ifndef POCKET_TTS_GGML_CUDA
    if (!throws_as<std::runtime_error>([&] {
            engine.load({}, {}, pocket_tts::ComputeBackend::CUDA);
        })) {
        return 1;
    }
#endif

    options.temperature = -1.0F;
    if (!throws_as<std::invalid_argument>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    options.temperature = std::numeric_limits<float>::quiet_NaN();
    if (!throws_as<std::invalid_argument>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    options.temperature = 0.0F;
    if (!throws_as<std::logic_error>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    options.eos_threshold = std::numeric_limits<float>::infinity();
    if (!throws_as<std::invalid_argument>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    options.eos_threshold = std::numeric_limits<float>::quiet_NaN();
    if (!throws_as<std::invalid_argument>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    options.max_frames = 0;
    if (!throws_as<std::invalid_argument>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    options.max_frames = std::numeric_limits<std::size_t>::max();
    if (!throws_as<std::invalid_argument>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    options.max_frames =
        static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1U;
    if (!throws_as<std::invalid_argument>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    options.max_tokens = 0;
    if (!throws_as<std::invalid_argument>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    options.threads =
        static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1U;
    if (!throws_as<std::invalid_argument>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    options.threads = 1;
    if (!throws_as<std::logic_error>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    options.sampler_decode_steps = 0;
    if (!throws_as<std::invalid_argument>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    options.sampler_decode_steps =
        static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1U;
    if (!throws_as<std::invalid_argument>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    options.noise_clamp = std::numeric_limits<float>::quiet_NaN();
    if (!throws_as<std::invalid_argument>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    options.noise_clamp = 0.0F;
    if (!throws_as<std::invalid_argument>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    options.noise_clamp = -1.0F;
    if (!throws_as<std::invalid_argument>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    options = {};
    if (!throws_as<std::invalid_argument>(
            [&] { engine.generate("   ", options); })) {
        return 1;
    }

    options = {};
    if (!throws_as<std::logic_error>(
            [&] { engine.generate("Hello.", options); })) {
        return 1;
    }

    if (!throws_as<std::logic_error>(
            [&] { engine.load_voice("unused.safetensors"); })) {
        return 1;
    }

    std::array<float, 1> pcm{0.0F};
    if (!throws_as<std::logic_error>(
            [&] { engine.clone_voice(pcm, 24000); })) {
        return 1;
    }
    if (!throws_as<std::logic_error>(
            [&] {
                engine.save_voice(
                    pocket_tts::VoiceState{},
                    "unused-voice.safetensors");
            })) {
        return 1;
    }

    return 0;
}
