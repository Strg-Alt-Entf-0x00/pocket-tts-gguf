#include "pocket_tts/converter.hpp"

#include <chrono>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

void print_usage(std::ostream& out) {
    out << "Usage: pocket-tts-convert [options] <input.safetensors> <output.gguf>\n"
        << "Options:\n"
        << "  --quantize <none|f16|q8_0|q6_k|q4_k>\n"
        << "      Selectively quantize Flow LM transformer attention+FFN weights\n"
        << "      while keeping flow_net, embeddings, norms, and Mimi high-precision\n"
        << "      (default: none).\n"
        << "  --language <english|german|german_24l|french|spanish|italian|portuguese|dutch|\n"
        << "              english_18m_2026-10|english_7m_2026-10|english_2m_2026-10>\n"
        << "      Embed canonical language normalization and sampling defaults.\n"
        << "  --name <model-name>   Set general.name metadata (default: Pocket TTS).\n"
        << "  --overwrite           Replace output file if it already exists.\n"
        << "  -h, --help            Show this help message.\n";
}

} // namespace

int main(int argc, char** argv) {
    pocket_tts::ConversionOptions options;
    std::vector<std::string> positional;

    try {
        for (int i = 1; i < argc; ++i) {
            if (argv[i] == nullptr) {
                continue;
            }
            const std::string_view arg(argv[i]);
            if (arg == "-h" || arg == "--help") {
                print_usage(std::cout);
                return 0;
            }
            if (arg == "--overwrite") {
                options.overwrite = true;
                continue;
            }
            if (arg == "--quantize" || arg == "-q") {
                if (i + 1 >= argc || argv[i + 1] == nullptr) {
                    std::cerr << "Missing value for " << arg << '\n';
                    return 2;
                }
                options.quantization = pocket_tts::parse_quantization_type(argv[++i]);
                continue;
            }
            if (arg == "--language") {
                if (i + 1 >= argc || argv[i + 1] == nullptr) {
                    std::cerr << "Missing value for --language\n";
                    return 2;
                }
                options.language = argv[++i];
                continue;
            }
            if (arg == "--name") {
                if (i + 1 >= argc || argv[i + 1] == nullptr) {
                    std::cerr << "Missing value for --name\n";
                    return 2;
                }
                options.model_name = argv[++i];
                continue;
            }
            if (arg.starts_with("-")) {
                std::cerr << "Unknown option: " << arg << '\n';
                print_usage(std::cerr);
                return 2;
            }
            positional.emplace_back(arg);
        }

        if (positional.size() != 2) {
            print_usage(std::cerr);
            return 2;
        }

        const auto stats = pocket_tts::convert_safetensors_to_gguf(
            positional[0], positional[1], options);
        const auto milliseconds = [](std::chrono::nanoseconds duration) {
            return std::chrono::duration<double, std::milli>(duration).count();
        };
        std::cout << std::fixed << std::setprecision(2)
                  << "Tensors: " << stats.tensor_count
                  << " (quantized: " << stats.quantized_tensor_count
                  << ", profile: " << pocket_tts::to_string(stats.quantization) << ")\n"
                  << "Architecture: flow_lm=" << stats.flow_num_layers << "L/"
                  << stats.flow_d_model << "d/" << stats.flow_num_heads << "h"
                  << " flow_type=" << stats.flow_type
                  << " bos_before_voice=" << (stats.insert_bos_before_voice ? "yes" : "no")
                  << " voice_cloning=" << (stats.has_voice_cloning ? "yes" : "no")
                  << " mimi_dec=" << stats.mimi_decoder_num_layers << "L\n"
                  << "Input bytes: " << stats.source_bytes << '\n'
                  << "Output bytes: " << stats.output_bytes << '\n'
                  << "Read/validate: " << milliseconds(stats.read_and_validate_time) << " ms\n"
                  << "GGUF preparation: " << milliseconds(stats.prepare_gguf_time) << " ms\n"
                  << "Write/finalize: " << milliseconds(stats.write_time) << " ms\n"
                  << "Total: " << milliseconds(stats.total_time) << " ms\n"
                  << "GGUF model written to " << positional[1] << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Conversion failed: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
