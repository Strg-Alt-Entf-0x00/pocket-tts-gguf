#include "engine_internal.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace pocket_tts::detail {

void apply_rope(
    float* q,
    float* k,
    int token_count,
    int heads,
    int kv_heads,
    int head_dim,
    int offset,
    float max_period) {
    if (token_count <= 0 || head_dim <= 0 || (head_dim % 2) != 0) {
        throw std::invalid_argument("Invalid RoPE dimensions.");
    }
    const int half_dim = head_dim / 2;
    const float inv_freq_scale =
        -std::log(max_period) * 2.0F / static_cast<float>(head_dim);

    // Precompute frequencies once per call instead of inside every head/token.
    std::vector<float> frequencies(static_cast<std::size_t>(half_dim));
    for (int pair = 0; pair < half_dim; ++pair) {
        frequencies[static_cast<std::size_t>(pair)] =
            std::exp(inv_freq_scale * static_cast<float>(pair));
    }

    std::vector<float> cosines(static_cast<std::size_t>(half_dim));
    std::vector<float> sines(static_cast<std::size_t>(half_dim));

    for (int token = 0; token < token_count; ++token) {
        const float position = static_cast<float>(offset + token);
        for (int pair = 0; pair < half_dim; ++pair) {
            const float angle =
                frequencies[static_cast<std::size_t>(pair)] * position;
            cosines[static_cast<std::size_t>(pair)] = std::cos(angle);
            sines[static_cast<std::size_t>(pair)] = std::sin(angle);
        }

        for (int head = 0; head < heads; ++head) {
            float* vec =
                q + (static_cast<std::size_t>(token) * heads + head) * head_dim;
            for (int pair = 0; pair < half_dim; ++pair) {
                const float cosine = cosines[static_cast<std::size_t>(pair)];
                const float sine = sines[static_cast<std::size_t>(pair)];
                const float real = vec[2 * pair];
                const float imaginary = vec[2 * pair + 1];
                vec[2 * pair] = real * cosine - imaginary * sine;
                vec[2 * pair + 1] = real * sine + imaginary * cosine;
            }
        }

        for (int head = 0; head < kv_heads; ++head) {
            float* vec =
                k + (static_cast<std::size_t>(token) * kv_heads + head) * head_dim;
            for (int pair = 0; pair < half_dim; ++pair) {
                const float cosine = cosines[static_cast<std::size_t>(pair)];
                const float sine = sines[static_cast<std::size_t>(pair)];
                const float real = vec[2 * pair];
                const float imaginary = vec[2 * pair + 1];
                vec[2 * pair] = real * cosine - imaginary * sine;
                vec[2 * pair + 1] = real * sine + imaginary * cosine;
            }
        }
    }
}

} // namespace pocket_tts::detail
