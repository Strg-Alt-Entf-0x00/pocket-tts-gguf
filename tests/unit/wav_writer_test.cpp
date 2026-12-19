#include "../../tools/pocket_tts_wav.hpp"

#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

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

std::uint16_t read_u16_le(const std::vector<unsigned char>& bytes, std::size_t offset) {
    return static_cast<std::uint16_t>(bytes[offset]) |
           (static_cast<std::uint16_t>(bytes[offset + 1]) << 8);
}

std::uint32_t read_u32_le(const std::vector<unsigned char>& bytes, std::size_t offset) {
    return static_cast<std::uint32_t>(bytes[offset]) |
           (static_cast<std::uint32_t>(bytes[offset + 1]) << 8) |
           (static_cast<std::uint32_t>(bytes[offset + 2]) << 16) |
           (static_cast<std::uint32_t>(bytes[offset + 3]) << 24);
}

struct temporary_directory {
    std::filesystem::path path;

    ~temporary_directory() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};

} // namespace

int main() {
    const auto unique_suffix =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("pocket-tts-wav-test-" + std::to_string(unique_suffix));
    std::filesystem::create_directory(directory);
    const temporary_directory cleanup{directory};
    const auto output = directory / "samples.wav";

    try {
        const std::vector<float> samples = {
            -2.0F, -1.0F, -0.5F, 0.0F, 0.5F, 1.0F, 2.0F};
        pocket_tts::detail::write_wav(output, samples, 24000, 1);

        std::ifstream input(output, std::ios::binary);
        const std::istreambuf_iterator<char> begin(input);
        const std::istreambuf_iterator<char> end;
        const std::vector<unsigned char> bytes(begin, end);
        if (bytes.size() != 58 ||
            std::string(bytes.begin(), bytes.begin() + 4) != "RIFF" ||
            read_u32_le(bytes, 4) != 50 ||
            std::string(bytes.begin() + 8, bytes.begin() + 12) != "WAVE" ||
            std::string(bytes.begin() + 12, bytes.begin() + 16) != "fmt " ||
            read_u32_le(bytes, 16) != 16 ||
            read_u16_le(bytes, 20) != 1 ||
            read_u16_le(bytes, 22) != 1 ||
            read_u32_le(bytes, 24) != 24000 ||
            read_u32_le(bytes, 28) != 48000 ||
            read_u16_le(bytes, 32) != 2 ||
            read_u16_le(bytes, 34) != 16 ||
            std::string(bytes.begin() + 36, bytes.begin() + 40) != "data" ||
            read_u32_le(bytes, 40) != 14) {
            return 1;
        }

        const std::array<std::int16_t, 7> expected_samples = {
            -32767, -32767, -16383, 0, 16383, 32767, 32767};
        for (std::size_t i = 0; i < expected_samples.size(); ++i) {
            if (static_cast<std::int16_t>(read_u16_le(bytes, 44 + i * 2)) !=
                expected_samples[i]) {
                return 1;
            }
        }

        const auto round_tripped = pocket_tts::detail::read_wav(output);
        if (round_tripped.sample_rate != 24000 ||
            round_tripped.channels != 1 ||
            round_tripped.samples.size() != expected_samples.size()) {
            return 1;
        }
        for (std::size_t i = 0; i < expected_samples.size(); ++i) {
            const float expected = static_cast<float>(expected_samples[i]) / 32768.0F;
            if (std::abs(round_tripped.samples[i] - expected) > 1.0e-4F) {
                return 1;
            }
        }

        if (!throws_as<std::invalid_argument>([&] {
                pocket_tts::detail::write_wav(output, samples, 0, 1);
            }) ||
            !throws_as<std::invalid_argument>([&] {
                pocket_tts::detail::write_wav(output, samples, 24000, 2);
            }) ||
            !throws_as<std::runtime_error>([&] {
                pocket_tts::detail::write_wav(
                    output,
                    {std::numeric_limits<float>::quiet_NaN()},
                    24000,
                    1);
            }) ||
            !throws_as<std::runtime_error>([&] {
                pocket_tts::detail::write_wav(directory, samples, 24000, 1);
            })) {
            return 1;
        }
    } catch (const std::exception& error) {
        std::cerr << "WAV writer test failed: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
