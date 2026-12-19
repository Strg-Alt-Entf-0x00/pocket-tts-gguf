#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace pocket_tts::detail {

inline void write_u32_le(std::ofstream& output, std::uint32_t value) {
    char bytes[4];
    bytes[0] = static_cast<char>(value & 0xff);
    bytes[1] = static_cast<char>((value >> 8) & 0xff);
    bytes[2] = static_cast<char>((value >> 16) & 0xff);
    bytes[3] = static_cast<char>((value >> 24) & 0xff);
    output.write(bytes, 4);
}

inline void write_u16_le(std::ofstream& output, std::uint16_t value) {
    char bytes[2];
    bytes[0] = static_cast<char>(value & 0xff);
    bytes[1] = static_cast<char>((value >> 8) & 0xff);
    output.write(bytes, 2);
}

inline void write_wav(
    const std::filesystem::path& path,
    const std::vector<float>& samples,
    std::uint32_t sample_rate,
    std::uint32_t channels) {
    if (sample_rate == 0 ||
        sample_rate > std::numeric_limits<std::uint32_t>::max() / 2) {
        throw std::invalid_argument("WAV sample rate is outside the supported range.");
    }
    if (channels != 1) {
        throw std::invalid_argument(
            "The native WAV writer currently supports mono audio only.");
    }
    const std::size_t max_data_size =
        (std::numeric_limits<std::uint32_t>::max() - 36U) / 2U;
    if (samples.size() > max_data_size) {
        throw std::length_error("Generated audio is too large for a standard WAV file.");
    }
    if (!std::all_of(
            samples.begin(),
            samples.end(),
            [](float sample) { return std::isfinite(sample); })) {
        throw std::runtime_error("Generated audio contains a non-finite sample.");
    }
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Could not open output WAV.");
    }
    const auto data_size = static_cast<std::uint32_t>(samples.size() * 2);
    output.write("RIFF", 4);
    write_u32_le(output, 36 + data_size);
    output.write("WAVE", 4);
    output.write("fmt ", 4);
    write_u32_le(output, 16);
    write_u16_le(output, 1);
    write_u16_le(output, 1);
    write_u32_le(output, sample_rate);
    write_u32_le(output, sample_rate * 2);
    write_u16_le(output, 2);
    write_u16_le(output, 16);
    output.write("data", 4);
    write_u32_le(output, data_size);
    for (float sample : samples) {
        sample = std::clamp(sample, -1.0F, 1.0F);
        const auto pcm = static_cast<std::int16_t>(sample * 32767.0F);
        write_u16_le(output, static_cast<std::uint16_t>(pcm));
    }
    output.flush();
    if (!output) {
        throw std::runtime_error("Could not finish writing output WAV.");
    }
}

inline std::uint32_t read_u32_le(std::ifstream& input) {
    char bytes[4];
    input.read(bytes, 4);
    if (!input) {
        throw std::runtime_error("Unexpected end of WAV file.");
    }
    return static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[0])) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[1])) << 8U) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[2])) << 16U) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[3])) << 24U);
}

inline std::uint16_t read_u16_le(std::ifstream& input) {
    char bytes[2];
    input.read(bytes, 2);
    if (!input) {
        throw std::runtime_error("Unexpected end of WAV file.");
    }
    return static_cast<std::uint16_t>(
        static_cast<unsigned char>(bytes[0]) |
        (static_cast<unsigned char>(bytes[1]) << 8U));
}

struct WavAudio {
    std::vector<float> samples;
    std::uint32_t sample_rate = 0;
    std::uint32_t channels = 0;
};

inline WavAudio read_wav(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Could not open input WAV file.");
    }
    char riff[4];
    input.read(riff, 4);
    if (!input || std::string(riff, 4) != "RIFF") {
        throw std::runtime_error("Input file is not a valid RIFF WAV file.");
    }
    (void)read_u32_le(input);
    char wave[4];
    input.read(wave, 4);
    if (!input || std::string(wave, 4) != "WAVE") {
        throw std::runtime_error("Input file is not a WAVE container.");
    }

    bool found_fmt = false;
    bool found_data = false;
    std::uint16_t audio_format = 0;
    std::uint16_t num_channels = 0;
    std::uint32_t sample_rate = 0;
    std::uint16_t bits_per_sample = 0;
    std::vector<char> raw_data;

    constexpr std::uint32_t kMaxWavChunkBytes = 512U * 1024U * 1024U;

    while (input.peek() != std::char_traits<char>::eof()) {
        char chunk_id[4];
        input.read(chunk_id, 4);
        if (!input) {
            break;
        }
        const std::uint32_t chunk_size = read_u32_le(input);
        const std::string id(chunk_id, 4);
        if (id == "fmt ") {
            if (chunk_size < 16 || chunk_size > 1024U * 1024U) {
                throw std::runtime_error("WAV fmt chunk size is invalid.");
            }
            audio_format = read_u16_le(input);
            num_channels = read_u16_le(input);
            sample_rate = read_u32_le(input);
            (void)read_u32_le(input); // byte rate
            (void)read_u16_le(input); // block align
            bits_per_sample = read_u16_le(input);
            if (chunk_size > 16) {
                input.seekg(static_cast<std::streamoff>(chunk_size - 16), std::ios::cur);
                if (!input) {
                    throw std::runtime_error("WAV fmt chunk extension is truncated.");
                }
            }
            found_fmt = true;
        } else if (id == "data") {
            if (chunk_size > kMaxWavChunkBytes) {
                throw std::runtime_error(
                    "WAV data chunk exceeds the 512 MiB safety limit.");
            }
            raw_data.resize(chunk_size);
            input.read(raw_data.data(), static_cast<std::streamsize>(chunk_size));
            if (!input || input.gcount() != static_cast<std::streamsize>(chunk_size)) {
                throw std::runtime_error("WAV data chunk is truncated.");
            }
            found_data = true;
        } else {
            input.seekg(static_cast<std::streamoff>(chunk_size), std::ios::cur);
            if (!input) {
                throw std::runtime_error("WAV chunk is truncated.");
            }
        }
        if ((chunk_size & 1U) != 0U) {
            input.seekg(1, std::ios::cur);
        }
    }

    if (!found_fmt || !found_data) {
        throw std::runtime_error("WAV file is missing fmt or data chunk.");
    }
    if (sample_rate == 0 || sample_rate > 384000U) {
        throw std::runtime_error("WAV sample rate is outside the supported range.");
    }
    if (num_channels == 0 || num_channels > 16U) {
        throw std::runtime_error("WAV channel count is outside the supported range.");
    }
    const bool is_pcm16 = (audio_format == 1 && bits_per_sample == 16);
    const bool is_f32 = (audio_format == 3 && bits_per_sample == 32);
    if (!is_pcm16 && !is_f32) {
        throw std::runtime_error(
            "Input WAV must be 16-bit PCM or 32-bit IEEE float.");
    }

    const std::size_t bytes_per_sample = bits_per_sample / 8U;
    const std::size_t frame_bytes = bytes_per_sample * num_channels;
    if (frame_bytes == 0 || raw_data.size() % frame_bytes != 0) {
        throw std::runtime_error("WAV data size is not aligned to sample frames.");
    }
    const std::size_t frames = raw_data.size() / frame_bytes;
    WavAudio result;
    result.sample_rate = sample_rate;
    result.channels = 1;
    result.samples.resize(frames, 0.0F);
    for (std::size_t frame = 0; frame < frames; ++frame) {
        double sum = 0.0;
        for (std::uint16_t ch = 0; ch < num_channels; ++ch) {
            const std::size_t offset = frame * frame_bytes + ch * bytes_per_sample;
            if (is_pcm16) {
                const auto lo = static_cast<std::uint16_t>(
                    static_cast<unsigned char>(raw_data[offset]));
                const auto hi = static_cast<std::uint16_t>(
                    static_cast<unsigned char>(raw_data[offset + 1]));
                const auto sample_i16 =
                    static_cast<std::int16_t>(lo | (hi << 8U));
                sum += static_cast<double>(sample_i16) / 32768.0;
            } else {
                std::uint32_t bits =
                    static_cast<std::uint32_t>(
                        static_cast<unsigned char>(raw_data[offset])) |
                    (static_cast<std::uint32_t>(
                         static_cast<unsigned char>(raw_data[offset + 1]))
                     << 8U) |
                    (static_cast<std::uint32_t>(
                         static_cast<unsigned char>(raw_data[offset + 2]))
                     << 16U) |
                    (static_cast<std::uint32_t>(
                         static_cast<unsigned char>(raw_data[offset + 3]))
                     << 24U);
                float sample_f32 = 0.0F;
                static_assert(sizeof(float) == sizeof(std::uint32_t));
                const auto* src = reinterpret_cast<const char*>(&bits);
                auto* dst = reinterpret_cast<char*>(&sample_f32);
                std::copy(src, src + sizeof(float), dst);
                sum += static_cast<double>(sample_f32);
            }
        }
        result.samples[frame] = std::clamp(
            static_cast<float>(sum / static_cast<double>(num_channels)),
            -1.0F,
            1.0F);
    }
    return result;
}

} // namespace pocket_tts::detail
