#include "pocket_tts/converter.hpp"
#include "pocket_tts/engine.hpp"

#include <stdexcept>

int main() {
    pocket_tts::Engine engine;
    try {
        pocket_tts::convert_safetensors_to_gguf({}, {});
    } catch (const std::runtime_error&) {
        return 0;
    }
    return 1;
}
