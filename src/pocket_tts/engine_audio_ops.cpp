#include "engine_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace pocket_tts::detail {

std::vector<float> end_voice_prompt_on_pause(
    std::span<const float> samples,
    int sample_rate) {
    const std::size_t frame_size =
        static_cast<std::size_t>(std::max(1, static_cast<int>(0.02 * sample_rate)));
    const std::size_t pause_size =
        static_cast<std::size_t>(std::max(0, static_cast<int>(0.08 * sample_rate)));
    const std::size_t fade_size =
        static_cast<std::size_t>(std::max(0, static_cast<int>(0.02 * sample_rate)));

    std::vector<float> result(samples.begin(), samples.end());
    const std::size_t full_frames = result.size() / frame_size;
    if (full_frames == 0) {
        return result;
    }

    // Match upstream audio_utils.py: compute RMS strictly over full 20 ms frames
    // (wav[..., : n * frame]) and drop any partial trailing frame < frame_size.
    std::vector<float> rms;
    rms.reserve(full_frames);

    float maximum_db = -std::numeric_limits<float>::infinity();
    for (std::size_t frame = 0; frame < full_frames; ++frame) {
        double sum = 0.0;
        const float* frame_ptr = result.data() + frame * frame_size;
        for (std::size_t index = 0; index < frame_size; ++index) {
            const double value = static_cast<double>(frame_ptr[index]);
            sum += value * value;
        }
        const float frame_rms = std::sqrt(static_cast<float>(sum / static_cast<double>(frame_size)));
        rms.push_back(frame_rms);
        maximum_db = std::max(maximum_db, 20.0F * std::log10(frame_rms + 1.0e-12F));
    }

    std::size_t last_loud_frame = 0;
    for (std::size_t frame = 0; frame < rms.size(); ++frame) {
        const float db = 20.0F * std::log10(rms[frame] + 1.0e-12F);
        if (db > maximum_db - 35.0F) {
            last_loud_frame = frame;
        }
    }

    const std::size_t end = (last_loud_frame + 1U) * frame_size;
    result.resize(end);

    const std::size_t fade = std::min(fade_size, result.size());
    for (std::size_t index = 0; index < fade; ++index) {
        const float factor =
            fade > 1
                ? 1.0F - static_cast<float>(index) / static_cast<float>(fade - 1)
                : 1.0F;
        result[result.size() - fade + index] *= factor;
    }

    result.resize(result.size() + pause_size, 0.0F);
    return result;
}

namespace {

constexpr double kPi = 3.14159265358979323846;

struct BiquadCoeffs {
    double b0 = 1.0;
    double b1 = 0.0;
    double b2 = 0.0;
    double a1 = 0.0;
    double a2 = 0.0;
};

BiquadCoeffs design_butterworth_highpass(double cutoff_hz, double sample_rate) {
    const double omega = 2.0 * kPi * cutoff_hz / sample_rate;
    const double cos_w = std::cos(omega);
    const double sin_w = std::sin(omega);
    const double alpha = sin_w / std::sqrt(2.0);
    const double a0 = 1.0 + alpha;
    BiquadCoeffs c;
    c.b0 = ((1.0 + cos_w) * 0.5) / a0;
    c.b1 = -(1.0 + cos_w) / a0;
    c.b2 = ((1.0 + cos_w) * 0.5) / a0;
    c.a1 = (-2.0 * cos_w) / a0;
    c.a2 = (1.0 - alpha) / a0;
    return c;
}

BiquadCoeffs design_butterworth_lowpass(double cutoff_hz, double sample_rate) {
    const double omega = 2.0 * kPi * cutoff_hz / sample_rate;
    const double cos_w = std::cos(omega);
    const double sin_w = std::sin(omega);
    const double alpha = sin_w / std::sqrt(2.0);
    const double a0 = 1.0 + alpha;
    BiquadCoeffs c;
    c.b0 = ((1.0 - cos_w) * 0.5) / a0;
    c.b1 = (1.0 - cos_w) / a0;
    c.b2 = ((1.0 - cos_w) * 0.5) / a0;
    c.a1 = (-2.0 * cos_w) / a0;
    c.a2 = (1.0 - alpha) / a0;
    return c;
}

void apply_biquad_forward(std::vector<float>& samples, const BiquadCoeffs& c) {
    double z1 = 0.0;
    double z2 = 0.0;
    for (float& s : samples) {
        const double x = static_cast<double>(s);
        const double y = c.b0 * x + z1;
        z1 = c.b1 * x - c.a1 * y + z2;
        z2 = c.b2 * x - c.a2 * y;
        s = static_cast<float>(y);
    }
}

void apply_biquad_zero_phase(std::vector<float>& samples, const BiquadCoeffs& c) {
    if (samples.size() < 4) {
        return;
    }
    apply_biquad_forward(samples, c);
    std::reverse(samples.begin(), samples.end());
    apply_biquad_forward(samples, c);
    std::reverse(samples.begin(), samples.end());
}

float linear_to_dbfs(double linear) {
    const double clamped = std::max(linear, 1.0e-6);
    return static_cast<float>(20.0 * std::log10(clamped));
}

float percentile_sorted(const std::vector<float>& sorted, double p) {
    if (sorted.empty()) {
        return -120.0F;
    }
    const double clamped = std::clamp(p, 0.0, 1.0);
    const double pos = clamped * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const auto hi = static_cast<std::size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return static_cast<float>(
        static_cast<double>(sorted[lo]) * (1.0 - frac) +
        static_cast<double>(sorted[hi]) * frac);
}

std::vector<float> compute_frame_db(
    std::span<const float> samples,
    std::size_t frame_size) {
    const std::size_t full_frames = samples.size() / frame_size;
    std::vector<float> frame_db;
    frame_db.reserve(full_frames);
    for (std::size_t frame = 0; frame < full_frames; ++frame) {
        double sum = 0.0;
        const float* ptr = samples.data() + frame * frame_size;
        for (std::size_t i = 0; i < frame_size; ++i) {
            const double v = static_cast<double>(ptr[i]);
            sum += v * v;
        }
        const double rms = std::sqrt(sum / static_cast<double>(frame_size));
        frame_db.push_back(linear_to_dbfs(rms));
    }
    return frame_db;
}

std::string format_fixed(double value, int precision) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << value;
    return oss.str();
}

} // namespace

std::vector<float> resample_mono_pcm(
    std::span<const float> samples,
    std::uint32_t src_rate,
    std::uint32_t dst_rate) {
    if (src_rate == 0 || dst_rate == 0) {
        throw std::invalid_argument("Resampler sample rates must be positive.");
    }
    if (samples.empty()) {
        return {};
    }
    if (src_rate == dst_rate) {
        return std::vector<float>(samples.begin(), samples.end());
    }

    const double ratio =
        static_cast<double>(dst_rate) / static_cast<double>(src_rate);
    const double down_scale = std::min(1.0, ratio);
    // Keep passband flat up to ~0.92 * Nyquist while strongly attenuating aliases
    // above Nyquist using a 4-term Blackman-Harris window (>80 dB stopband).
    const double cutoff = std::min(1.0, 0.92 * ratio);
    const int half_width = std::clamp(
        static_cast<int>(std::ceil(32.0 / down_scale)),
        32,
        128);
    const auto out_count = std::max<std::size_t>(
        1,
        static_cast<std::size_t>(
            std::llround(static_cast<double>(samples.size()) * ratio)));

    std::vector<float> output(out_count, 0.0F);
    const auto src_size = static_cast<std::ptrdiff_t>(samples.size());
    const double inv_half_width = 1.0 / static_cast<double>(half_width);

    for (std::size_t out_idx = 0; out_idx < out_count; ++out_idx) {
        const double center =
            (static_cast<double>(out_idx) + 0.5) / ratio - 0.5;
        const auto center_floor = static_cast<std::ptrdiff_t>(std::floor(center));
        const std::ptrdiff_t first =
            std::max<std::ptrdiff_t>(0, center_floor - half_width + 1);
        const std::ptrdiff_t last =
            std::min<std::ptrdiff_t>(src_size - 1, center_floor + half_width);

        double acc = 0.0;
        double weight_sum = 0.0;
        for (std::ptrdiff_t src_idx = first; src_idx <= last; ++src_idx) {
            const double delta = static_cast<double>(src_idx) - center;
            const double norm = delta * inv_half_width;
            if (std::abs(norm) >= 1.0) {
                continue;
            }
            const double arg = kPi * cutoff * delta;
            const double sinc =
                std::abs(arg) < 1.0e-12 ? 1.0 : std::sin(arg) / arg;
            const double phase = kPi * (norm + 1.0);
            const double window =
                0.35875 - 0.48829 * std::cos(phase) +
                0.14128 * std::cos(2.0 * phase) -
                0.01168 * std::cos(3.0 * phase);
            const double w = sinc * window * cutoff;
            acc += static_cast<double>(samples[static_cast<std::size_t>(src_idx)]) * w;
            weight_sum += w;
        }
        const double value = weight_sum > 1.0e-12 ? (acc / weight_sum) : 0.0;
        output[out_idx] = std::clamp(static_cast<float>(value), -1.0F, 1.0F);
    }
    return output;
}

std::vector<float> condition_voice_prompt(
    std::span<const float> mono_pcm,
    std::uint32_t sample_rate,
    std::uint32_t target_sample_rate,
    const VoiceCloneOptions& options) {
    if (mono_pcm.empty()) {
        throw std::invalid_argument("Voice cloning requires non-empty PCM audio.");
    }
    if (sample_rate == 0 || target_sample_rate == 0) {
        throw std::invalid_argument("Voice cloning sample rate must be positive.");
    }
    if (!std::all_of(
            mono_pcm.begin(),
            mono_pcm.end(),
            [](float s) { return std::isfinite(s); })) {
        throw std::invalid_argument(
            "Voice cloning audio contains non-finite samples.");
    }
    if (!std::isfinite(options.high_pass_hz) || options.high_pass_hz < 0.0F ||
        options.high_pass_hz >= 0.45F * static_cast<float>(target_sample_rate)) {
        throw std::invalid_argument(
            "VoiceCloneOptions::high_pass_hz is outside the valid range.");
    }
    if (!std::isfinite(options.max_duration_seconds) ||
        options.max_duration_seconds < 0.0F) {
        throw std::invalid_argument(
            "VoiceCloneOptions::max_duration_seconds must be non-negative.");
    }
    if (!std::isfinite(options.noise_gate_strength) ||
        options.noise_gate_strength < 0.0F ||
        options.noise_gate_strength > 1.0F) {
        throw std::invalid_argument(
            "VoiceCloneOptions::noise_gate_strength must be in [0, 1].");
    }
    if (!std::isfinite(options.target_rms_dbfs) ||
        options.target_rms_dbfs < -40.0F ||
        options.target_rms_dbfs > -3.0F) {
        throw std::invalid_argument(
            "VoiceCloneOptions::target_rms_dbfs must be in [-40, -3] dBFS.");
    }
    if (sample_rate != target_sample_rate && !options.resample_to_model_rate) {
        throw std::invalid_argument(
            "Voice cloning requires PCM audio at the loaded model's sample rate (" +
            std::to_string(target_sample_rate) +
            " Hz); enable VoiceCloneOptions::resample_to_model_rate to resample.");
    }

    const bool exact_fast_path =
        sample_rate == target_sample_rate &&
        !options.remove_dc_offset &&
        options.high_pass_hz == 0.0F &&
        !options.trim_leading_silence &&
        options.max_duration_seconds == 0.0F &&
        options.noise_gate_strength == 0.0F &&
        !options.normalize_rms;
    if (exact_fast_path) {
        if (options.end_on_pause) {
            return end_voice_prompt_on_pause(
                mono_pcm,
                static_cast<int>(target_sample_rate));
        }
        return std::vector<float>(mono_pcm.begin(), mono_pcm.end());
    }

    // 1. Optional anti-aliased resampling to model sample rate.
    std::vector<float> audio =
        sample_rate == target_sample_rate
            ? std::vector<float>(mono_pcm.begin(), mono_pcm.end())
            : resample_mono_pcm(mono_pcm, sample_rate, target_sample_rate);
    const std::size_t sr = static_cast<std::size_t>(target_sample_rate);
    const std::size_t frame_size = std::max<std::size_t>(1, sr / 50U); // 20 ms

    // 2. Optional DC offset removal.
    if (options.remove_dc_offset && !audio.empty()) {
        double mean = 0.0;
        for (float s : audio) {
            mean += static_cast<double>(s);
        }
        mean /= static_cast<double>(audio.size());
        const auto dc = static_cast<float>(mean);
        for (float& s : audio) {
            s -= dc;
        }
    }

    // 3. Optional zero-phase 2nd-order Butterworth high-pass filter (removes rumble/DC).
    if (options.high_pass_hz > 0.0F && audio.size() >= 8) {
        const auto hpf = design_butterworth_highpass(
            static_cast<double>(options.high_pass_hz),
            static_cast<double>(target_sample_rate));
        apply_biquad_zero_phase(audio, hpf);
    }

    // 4. Optional leading silence trimming with 40 ms pre-roll.
    if (options.trim_leading_silence && audio.size() >= frame_size * 2U) {
        const auto frame_db = compute_frame_db(audio, frame_size);
        if (!frame_db.empty()) {
            const float max_db =
                *std::max_element(frame_db.begin(), frame_db.end());
            std::size_t first_loud = 0;
            bool found = false;
            for (std::size_t i = 0; i < frame_db.size(); ++i) {
                if (frame_db[i] > max_db - 35.0F) {
                    first_loud = i;
                    found = true;
                    break;
                }
            }
            if (found && first_loud > 2U) {
                const std::size_t start_sample = (first_loud - 2U) * frame_size;
                audio.erase(
                    audio.begin(),
                    audio.begin() + static_cast<std::ptrdiff_t>(start_sample));
                const std::size_t fade_in =
                    std::min<std::size_t>(sr / 200U, audio.size()); // 5 ms
                for (std::size_t i = 0; i < fade_in; ++i) {
                    const float gain =
                        0.5F * (1.0F - std::cos(
                            static_cast<float>(kPi) *
                            static_cast<float>(i) /
                            static_cast<float>(std::max<std::size_t>(1, fade_in))));
                    audio[i] *= gain;
                }
            }
        }
    }

    // 5. Optional best high-SNR speech window selection when exceeding max duration.
    if (options.max_duration_seconds > 0.0F) {
        const auto max_samples = static_cast<std::size_t>(
            std::llround(static_cast<double>(options.max_duration_seconds) *
                         static_cast<double>(target_sample_rate)));
        if (max_samples >= frame_size && audio.size() > max_samples) {
            const auto frame_db = compute_frame_db(audio, frame_size);
            const std::size_t win_frames =
                std::max<std::size_t>(1, max_samples / frame_size);
            if (frame_db.size() > win_frames) {
                const float global_max_db =
                    *std::max_element(frame_db.begin(), frame_db.end());
                const std::size_t step_frames =
                    std::max<std::size_t>(1, 25U); // 0.5 s stride
                std::size_t best_start_frame = 0;
                double best_score = -std::numeric_limits<double>::infinity();
                std::vector<float> window_sorted;
                window_sorted.reserve(win_frames);

                auto evaluate_window = [&](std::size_t start_f) {
                    window_sorted.assign(
                        frame_db.begin() + static_cast<std::ptrdiff_t>(start_f),
                        frame_db.begin() +
                            static_cast<std::ptrdiff_t>(start_f + win_frames));
                    std::sort(window_sorted.begin(), window_sorted.end());
                    const float p10 = percentile_sorted(window_sorted, 0.10);
                    const float p95 = percentile_sorted(window_sorted, 0.95);
                    std::size_t active = 0;
                    for (std::size_t f = start_f; f < start_f + win_frames; ++f) {
                        if (frame_db[f] > global_max_db - 30.0F) {
                            ++active;
                        }
                    }
                    const double active_ratio =
                        static_cast<double>(active) / static_cast<double>(win_frames);
                    // Count clipping inside the candidate window.
                    const std::size_t s0 = start_f * frame_size;
                    const std::size_t s1 = std::min(audio.size(), s0 + max_samples);
                    std::size_t clipped = 0;
                    for (std::size_t idx = s0; idx < s1; ++idx) {
                        if (std::abs(audio[idx]) >= 0.999F) {
                            ++clipped;
                        }
                    }
                    const double clip_ratio =
                        static_cast<double>(clipped) /
                        static_cast<double>(std::max<std::size_t>(1, s1 - s0));
                    const double dyn_range = std::max(0.0, static_cast<double>(p95 - p10));
                    // Favor continuous speech (0.55..0.92 active), wide dynamic range,
                    // low noise floor, and zero clipping.
                    const double speech_bonus =
                        25.0 * std::min(active_ratio, 0.85) -
                        10.0 * std::max(0.0, active_ratio - 0.95);
                    const double score =
                        dyn_range + speech_bonus - 0.35 * static_cast<double>(p10) -
                        200.0 * clip_ratio;
                    if (score > best_score) {
                        best_score = score;
                        best_start_frame = start_f;
                    }
                };

                for (std::size_t start_f = 0;
                     start_f + win_frames <= frame_db.size();
                     start_f += step_frames) {
                    evaluate_window(start_f);
                }
                evaluate_window(frame_db.size() - win_frames);

                const std::size_t raw_start_f = best_start_frame;
                const std::size_t raw_end_f = raw_start_f + win_frames;
                window_sorted.assign(
                    frame_db.begin() + static_cast<std::ptrdiff_t>(raw_start_f),
                    frame_db.begin() + static_cast<std::ptrdiff_t>(raw_end_f));
                std::sort(window_sorted.begin(), window_sorted.end());
                const float win_min = window_sorted.front();
                const float win_p10 = percentile_sorted(window_sorted, 0.10);
                const float win_p95 = percentile_sorted(window_sorted, 0.95);
                const float pause_floor = std::min(win_p10, win_min + 6.0F);
                const float pause_thresh =
                    std::min(win_p95 - 12.0F, std::max(pause_floor + 10.0F, global_max_db - 30.0F));

                const std::size_t min_keep_frames = std::min(
                    win_frames,
                    std::max<std::size_t>(win_frames / 2U, 150U)); // >= 3.0 s when possible
                std::size_t snapped_start_f = raw_start_f;
                std::size_t snapped_end_f = raw_end_f;

                // Snap END backward to the latest quiet pause (>= 60 ms) within
                // the final 4 seconds so Pocket TTS never sees a mid-word cut.
                if (win_frames > min_keep_frames + 3U && win_p95 > win_min + 10.0F) {
                    const std::size_t end_search_lo = std::max(
                        raw_start_f + min_keep_frames,
                        raw_end_f > 200U ? raw_end_f - 200U : raw_start_f);
                    std::size_t run = 0;
                    bool found_end_pause = false;
                    for (std::size_t f = raw_end_f; f-- > end_search_lo;) {
                        if (frame_db[f] <= pause_thresh) {
                            ++run;
                            if (run >= 3U) {
                                snapped_end_f = f + run;
                                found_end_pause = true;
                                break;
                            }
                        } else {
                            run = 0;
                        }
                    }
                    if (!found_end_pause) {
                        // Fall back to the lowest 3-frame energy trough in the final 2.5 s.
                        const std::size_t fallback_lo = std::max(
                            end_search_lo,
                            raw_end_f > 125U ? raw_end_f - 125U : raw_start_f);
                        float best_avg = std::numeric_limits<float>::infinity();
                        std::size_t best_f = raw_end_f;
                        for (std::size_t f = fallback_lo; f + 3U <= raw_end_f; ++f) {
                            const float avg = (frame_db[f] + frame_db[f + 1U] + frame_db[f + 2U]) / 3.0F;
                            if (avg < best_avg) {
                                best_avg = avg;
                                best_f = f + 2U;
                            }
                        }
                        if (best_f > raw_start_f + min_keep_frames) {
                            snapped_end_f = best_f;
                        }
                    }
                }

                // Snap START forward past any cut-off leading syllable to the first
                // clean speech onset after a pause (only when starting mid-speech
                // inside the clip and keeping >= min_keep_frames).
                if (raw_start_f > 0U && snapped_end_f > raw_start_f + min_keep_frames + 4U &&
                    frame_db[raw_start_f] > pause_thresh && win_p95 > win_min + 10.0F) {
                    const std::size_t start_search_hi = std::min(
                        snapped_end_f - min_keep_frames,
                        raw_start_f + 100U); // up to 2.0 s
                    std::size_t run = 0;
                    for (std::size_t f = raw_start_f; f < start_search_hi; ++f) {
                        if (frame_db[f] <= pause_thresh) {
                            ++run;
                        } else if (run >= 3U) {
                            snapped_start_f = f > 1U ? f - 1U : f;
                            break;
                        } else {
                            run = 0;
                        }
                    }
                }

                const std::size_t start_sample = snapped_start_f * frame_size;
                const std::size_t end_sample =
                    std::min(audio.size(), std::min(snapped_end_f * frame_size, start_sample + max_samples));
                audio.assign(
                    audio.begin() + static_cast<std::ptrdiff_t>(start_sample),
                    audio.begin() + static_cast<std::ptrdiff_t>(end_sample));

                // 10 ms smooth raised-cosine fade-in/fade-out at window boundaries.
                const std::size_t fade =
                    std::min<std::size_t>(sr / 100U, audio.size() / 4U);
                for (std::size_t i = 0; i < fade; ++i) {
                    const float w = 0.5F * (1.0F - std::cos(
                        static_cast<float>(kPi) *
                        static_cast<float>(i) /
                        static_cast<float>(std::max<std::size_t>(1, fade))));
                    audio[i] *= w;
                    audio[audio.size() - 1U - i] *= w;
                }
            }
        }
    }

    // 6. Optional smooth RMS downward-expander noise gate for elevated noise floors.
    if (options.noise_gate_strength > 0.0F && audio.size() >= frame_size * 3U) {
        auto frame_db = compute_frame_db(audio, frame_size);
        std::sort(frame_db.begin(), frame_db.end());
        const float p10_db = percentile_sorted(frame_db, 0.10);
        const float p95_db = percentile_sorted(frame_db, 0.95);
        // Engage only when background noise is genuinely elevated (> -55 dBFS)
        // and speech rises measurably above it so clean studio audio is untouched.
        if (p10_db > -55.0F && p95_db > p10_db + 3.0F) {
            const float strength = options.noise_gate_strength;
            const float threshold_db =
                std::min(p10_db + 7.0F, p95_db - 4.0F);
            const float slope = 1.5F * strength;
            const float floor_db = -20.0F * strength;
            const double sr_d = static_cast<double>(target_sample_rate);
            const double env_attack = std::exp(-1.0 / (0.005 * sr_d));
            const double env_release = std::exp(-1.0 / (0.050 * sr_d));
            const double gain_attack = std::exp(-1.0 / (0.004 * sr_d));
            const double gain_release = std::exp(-1.0 / (0.060 * sr_d));

            double env_sq = 0.0;
            double smooth_gain = 1.0;
            for (float& s : audio) {
                const double p = static_cast<double>(s) * static_cast<double>(s);
                const double coeff = p > env_sq ? env_attack : env_release;
                env_sq = coeff * env_sq + (1.0 - coeff) * p;
                const float env_db = linear_to_dbfs(std::sqrt(env_sq));
                float target_gain_db = 0.0F;
                if (env_db < threshold_db) {
                    target_gain_db = std::max(
                        floor_db,
                        (env_db - threshold_db) * slope);
                }
                const double target_gain =
                    std::pow(10.0, static_cast<double>(target_gain_db) / 20.0);
                const double g_coeff =
                    target_gain > smooth_gain ? gain_attack : gain_release;
                smooth_gain = g_coeff * smooth_gain + (1.0 - g_coeff) * target_gain;
                s = static_cast<float>(static_cast<double>(s) * smooth_gain);
            }
        }
    }

    // 7. Optional active-speech RMS normalization + smooth soft-knee peak limiter.
    if (options.normalize_rms && !audio.empty()) {
        double active_sum = 0.0;
        std::size_t active_samples = 0;
        const auto frame_db = compute_frame_db(audio, frame_size);
        if (!frame_db.empty()) {
            const float max_db =
                *std::max_element(frame_db.begin(), frame_db.end());
            for (std::size_t f = 0; f < frame_db.size(); ++f) {
                if (frame_db[f] > max_db - 30.0F) {
                    const float* ptr = audio.data() + f * frame_size;
                    for (std::size_t i = 0; i < frame_size; ++i) {
                        const double v = static_cast<double>(ptr[i]);
                        active_sum += v * v;
                    }
                    active_samples += frame_size;
                }
            }
        }
        if (active_samples == 0) {
            for (float s : audio) {
                const double v = static_cast<double>(s);
                active_sum += v * v;
            }
            active_samples = audio.size();
        }
        const double active_rms =
            std::sqrt(active_sum / static_cast<double>(active_samples));
        if (active_rms > 1.0e-6) {
            const double target_rms =
                std::pow(10.0, static_cast<double>(options.target_rms_dbfs) / 20.0);
            const double gain = std::clamp(target_rms / active_rms, 0.0625, 16.0);
            constexpr double kKnee = 0.85;
            constexpr double kHeadroom = 0.10; // asymptotically limits at 0.95 (-0.45 dBFS)
            for (float& s : audio) {
                double v = static_cast<double>(s) * gain;
                const double mag = std::abs(v);
                if (mag > kKnee) {
                    const double limited =
                        kKnee + kHeadroom * std::tanh((mag - kKnee) / kHeadroom);
                    v = std::copysign(limited, v);
                }
                s = std::clamp(static_cast<float>(v), -1.0F, 1.0F);
            }
        }
    }

    // 8. Optional upstream pause-tail trimming + fade + 80 ms silence pad.
    if (options.end_on_pause) {
        return end_voice_prompt_on_pause(
            audio,
            static_cast<int>(target_sample_rate));
    }
    return audio;
}

void conv1d_forward(
    conv1d_state& state,
    const float* packed_weight,
    const float* bias,
    const float* input,
    int input_frames,
    std::vector<float>& output,
    std::vector<float>& padded_scratch) {
    if (packed_weight == nullptr) {
        throw std::runtime_error("Conv1d operation received a null weight buffer.");
    }
    if (input_frames <= 0 || input_frames % state.stride != 0) {
        throw std::runtime_error("Conv1d input length is not aligned to stride.");
    }
    const int previous_frames =
        checked_frame_count(state.previous.size(), state.in_channels);
    if (state.replicate_first && state.first && previous_frames > 0) {
        for (int frame = 0; frame < previous_frames; ++frame) {
            std::memcpy(
                state.previous.data() +
                    static_cast<std::size_t>(frame) * state.in_channels,
                input,
                static_cast<std::size_t>(state.in_channels) * sizeof(float));
        }
        state.first = false;
    }

    const int total_input_frames = previous_frames + input_frames;
    padded_scratch.resize(
        static_cast<std::size_t>(total_input_frames) * state.in_channels);
    if (previous_frames > 0) {
        std::memcpy(
            padded_scratch.data(),
            state.previous.data(),
            static_cast<std::size_t>(previous_frames) *
                state.in_channels * sizeof(float));
    }
    std::memcpy(
        padded_scratch.data() +
            static_cast<std::size_t>(previous_frames) * state.in_channels,
        input,
        static_cast<std::size_t>(input_frames) *
            state.in_channels * sizeof(float));

    if (previous_frames > 0) {
        std::memcpy(
            state.previous.data(),
            padded_scratch.data() +
                static_cast<std::size_t>(total_input_frames - previous_frames) *
                    state.in_channels,
            static_cast<std::size_t>(previous_frames) *
                state.in_channels * sizeof(float));
    }

    const int output_frames =
        (total_input_frames - state.kernel) / state.stride + 1;
    output.resize(
        static_cast<std::size_t>(std::max(0, output_frames)) * state.out_channels);
    if (output_frames <= 0) {
        return;
    }

    const int kernel_in = state.kernel * state.in_channels;
    const float* padded_ptr = padded_scratch.data();
    float* out_ptr = output.data();

    for (int frame = 0; frame < output_frames; ++frame) {
        const float* input_window =
            padded_ptr +
            static_cast<std::size_t>(frame * state.stride) * state.in_channels;
        float* frame_out =
            out_ptr + static_cast<std::size_t>(frame) * state.out_channels;
        for (int output_channel = 0;
             output_channel < state.out_channels;
             ++output_channel) {
            const float* w =
                packed_weight +
                static_cast<std::size_t>(output_channel) * kernel_in;
            float sum = bias != nullptr ? bias[output_channel] : 0.0F;
            for (int idx = 0; idx < kernel_in; ++idx) {
                sum += w[idx] * input_window[idx];
            }
            frame_out[output_channel] = sum;
        }
    }
}

void convtranspose_forward(
    convtranspose_state& state,
    const float* packed_weight,
    const float* bias,
    const float* input,
    int input_frames,
    std::vector<float>& output) {
    if (packed_weight == nullptr) {
        throw std::runtime_error(
            "ConvTranspose operation received a null weight buffer.");
    }
    if (input_frames <= 0) {
        output.clear();
        return;
    }
    const int partial_frames =
        checked_frame_count(state.partial.size(), state.out_channels);
    const int output_frames =
        (input_frames - 1) * state.stride + state.kernel;
    output.assign(
        static_cast<std::size_t>(output_frames) * state.out_channels,
        0.0F);

    float* out_ptr = output.data();
    for (int output_frame = 0; output_frame < output_frames; ++output_frame) {
        const int first_input_frame =
            output_frame >= state.kernel
                ? (output_frame - state.kernel) / state.stride + 1
                : 0;
        const int last_input_frame =
            std::min(input_frames - 1, output_frame / state.stride);
        float* output_frame_data =
            out_ptr + static_cast<std::size_t>(output_frame) * state.out_channels;
        if (bias != nullptr) {
            std::memcpy(
                output_frame_data,
                bias,
                static_cast<std::size_t>(state.out_channels) * sizeof(float));
        }
        for (int input_frame = first_input_frame;
             input_frame <= last_input_frame;
             ++input_frame) {
            const int kernel = output_frame - input_frame * state.stride;
            const float* input_frame_data =
                input + static_cast<std::size_t>(input_frame) * state.in_channels;
            const float* kernel_weights =
                packed_weight +
                static_cast<std::size_t>(kernel) * state.in_channels * state.out_channels;
            for (int input_channel = 0;
                 input_channel < state.in_channels;
                 ++input_channel) {
                const float input_value = input_frame_data[input_channel];
                const float* weight_row =
                    kernel_weights +
                    static_cast<std::size_t>(input_channel) * state.out_channels;
                for (int output_channel = 0;
                     output_channel < state.out_channels;
                     ++output_channel) {
                    output_frame_data[output_channel] +=
                        input_value * weight_row[output_channel];
                }
            }
        }
    }

    if (partial_frames > 0) {
        const std::size_t partial_elements =
            static_cast<std::size_t>(partial_frames) * state.out_channels;
        for (std::size_t index = 0; index < partial_elements; ++index) {
            output[index] += state.partial[index];
        }
        const std::size_t tail_offset =
            static_cast<std::size_t>(output_frames - partial_frames) *
            state.out_channels;
        for (int frame = 0; frame < partial_frames; ++frame) {
            for (int channel = 0; channel < state.out_channels; ++channel) {
                const std::size_t idx =
                    tail_offset +
                    static_cast<std::size_t>(frame) * state.out_channels +
                    channel;
                state.partial[
                    static_cast<std::size_t>(frame) * state.out_channels + channel] =
                    output[idx] - (bias != nullptr ? bias[channel] : 0.0F);
            }
        }
        output.resize(
            static_cast<std::size_t>(output_frames - partial_frames) *
            state.out_channels);
    }
}

void depthwise_convtranspose_forward(
    convtranspose_state& state,
    const float* packed_weight,
    const float* input,
    int input_frames,
    std::vector<float>& output) {
    if (packed_weight == nullptr || state.in_channels != state.out_channels) {
        throw std::runtime_error(
            "Depthwise ConvTranspose received invalid weight or channel dimensions.");
    }
    if (input_frames <= 0) {
        output.clear();
        return;
    }
    const int channels = state.out_channels;
    const int partial_frames =
        checked_frame_count(state.partial.size(), channels);
    const int output_frames =
        (input_frames - 1) * state.stride + state.kernel;
    output.assign(static_cast<std::size_t>(output_frames) * channels, 0.0F);

    for (int frame = 0; frame < input_frames; ++frame) {
        const float* in_frame =
            input + static_cast<std::size_t>(frame) * channels;
        for (int kernel = 0; kernel < state.kernel; ++kernel) {
            const int out_frame = frame * state.stride + kernel;
            float* out_row =
                output.data() + static_cast<std::size_t>(out_frame) * channels;
            const float* w_row =
                packed_weight + static_cast<std::size_t>(kernel) * channels;
            for (int ch = 0; ch < channels; ++ch) {
                out_row[ch] += in_frame[ch] * w_row[ch];
            }
        }
    }

    if (partial_frames > 0) {
        const std::size_t partial_elements =
            static_cast<std::size_t>(partial_frames) * channels;
        for (std::size_t index = 0; index < partial_elements; ++index) {
            output[index] += state.partial[index];
        }
        const std::size_t tail_offset =
            static_cast<std::size_t>(output_frames - partial_frames) * channels;
        std::memcpy(
            state.partial.data(),
            output.data() + tail_offset,
            partial_elements * sizeof(float));
        output.resize(
            static_cast<std::size_t>(output_frames - partial_frames) * channels);
    }
}

VoicePromptAnalysis analyze_voice_prompt_impl(
    std::span<const float> mono_pcm,
    std::uint32_t sample_rate) {
    if (sample_rate == 0) {
        throw std::invalid_argument("Voice prompt sample rate must be positive.");
    }
    if (mono_pcm.empty()) {
        throw std::invalid_argument("Voice prompt audio must not be empty.");
    }

    VoicePromptAnalysis analysis;
    analysis.sample_rate = sample_rate;
    analysis.sample_count = mono_pcm.size();
    analysis.duration_seconds =
        static_cast<double>(mono_pcm.size()) / static_cast<double>(sample_rate);

    double sum = 0.0;
    double sq_sum = 0.0;
    double max_abs = 0.0;
    std::size_t clipped = 0;
    for (float sample : mono_pcm) {
        if (!std::isfinite(sample)) {
            throw std::invalid_argument(
                "Voice prompt audio contains non-finite samples.");
        }
        const double v = static_cast<double>(sample);
        sum += v;
        sq_sum += v * v;
        const double mag = std::abs(v);
        max_abs = std::max(max_abs, mag);
        if (mag >= 0.999) {
            ++clipped;
        }
    }

    const auto count_d = static_cast<double>(mono_pcm.size());
    analysis.dc_offset = static_cast<float>(sum / count_d);
    analysis.peak_dbfs = linear_to_dbfs(max_abs);
    analysis.rms_dbfs = linear_to_dbfs(std::sqrt(sq_sum / count_d));
    analysis.clipping_ratio =
        static_cast<float>(static_cast<double>(clipped) / count_d);

    const std::size_t frame_size =
        std::max<std::size_t>(1, static_cast<std::size_t>(sample_rate) / 50U);
    auto frame_db = compute_frame_db(mono_pcm, frame_size);
    if (!frame_db.empty()) {
        const float max_frame_db =
            *std::max_element(frame_db.begin(), frame_db.end());
        std::size_t speech_frames = 0;
        for (float db : frame_db) {
            if (db > max_frame_db - 35.0F) {
                ++speech_frames;
            }
        }
        analysis.speech_frame_ratio = static_cast<float>(
            static_cast<double>(speech_frames) /
            static_cast<double>(frame_db.size()));
        std::sort(frame_db.begin(), frame_db.end());
        analysis.noise_floor_dbfs = percentile_sorted(frame_db, 0.10);
        const float p95_db = percentile_sorted(frame_db, 0.95);
        analysis.dynamic_range_db =
            std::max(0.0F, p95_db - analysis.noise_floor_dbfs);
    } else {
        analysis.noise_floor_dbfs = analysis.rms_dbfs;
        analysis.dynamic_range_db = 0.0F;
        analysis.speech_frame_ratio = max_abs > 1.0e-5 ? 1.0F : 0.0F;
    }

    // Measure spectral energy above 4 kHz relative to the 0..12 kHz Mimi band.
    if (sample_rate >= 10000U && mono_pcm.size() >= 16U) {
        std::vector<float> band(mono_pcm.size());
        const float dc = analysis.dc_offset;
        for (std::size_t i = 0; i < mono_pcm.size(); ++i) {
            band[i] = mono_pcm[i] - dc;
        }
        if (sample_rate > 25000U) {
            const auto lpf = design_butterworth_lowpass(
                11500.0,
                static_cast<double>(sample_rate));
            apply_biquad_zero_phase(band, lpf);
        }
        double band_energy = 0.0;
        for (float v : band) {
            const double d = static_cast<double>(v);
            band_energy += d * d;
        }
        if (band_energy > 1.0e-18) {
            std::vector<float> hf = band;
            const auto hpf = design_butterworth_highpass(
                4000.0,
                static_cast<double>(sample_rate));
            apply_biquad_zero_phase(hf, hpf);
            double hf_energy = 0.0;
            for (float v : hf) {
                const double d = static_cast<double>(v);
                hf_energy += d * d;
            }
            analysis.high_frequency_ratio = static_cast<float>(
                std::clamp(hf_energy / band_energy, 0.0, 1.0));
        }
    }

    // Populate actionable diagnostic warnings.
    if (sample_rate != 24000U) {
        analysis.warnings.push_back(
            "Input sample rate is " + std::to_string(sample_rate) +
            " Hz (Pocket TTS expects 24000 Hz; enable resampling).");
    }
    if (analysis.duration_seconds < 1.5) {
        analysis.warnings.push_back(
            "Prompt duration is " + format_fixed(analysis.duration_seconds, 2) +
            " s (< 1.5 s); voice timbre may be unstable.");
    } else if (analysis.duration_seconds > 15.0) {
        analysis.warnings.push_back(
            "Prompt duration is " + format_fixed(analysis.duration_seconds, 1) +
            " s (> 15 s); selecting a clean 6-12 s window reduces latency and KV bloat.");
    }
    if (std::abs(analysis.dc_offset) > 0.02F) {
        analysis.warnings.push_back(
            "Significant DC offset detected (" +
            format_fixed(analysis.dc_offset, 4) + ").");
    }
    if (analysis.clipping_ratio > 0.001F) {
        analysis.warnings.push_back(
            "Audio clipping detected (" +
            format_fixed(static_cast<double>(analysis.clipping_ratio) * 100.0, 2) +
            "% of samples near full scale).");
    }
    if (analysis.noise_floor_dbfs > -45.0F) {
        analysis.warnings.push_back(
            "Elevated background noise floor (" +
            format_fixed(analysis.noise_floor_dbfs, 1) +
            " dBFS); stationary noise can destabilize voice cloning.");
    }
    if (analysis.duration_seconds >= 1.5 && analysis.dynamic_range_db < 15.0F) {
        analysis.warnings.push_back(
            "Low dynamic range (" + format_fixed(analysis.dynamic_range_db, 1) +
            " dB); continuous noise or heavy compression detected.");
    }
    if (analysis.high_frequency_ratio > 0.08F) {
        analysis.warnings.push_back(
            "High energy above 4 kHz (" +
            format_fixed(static_cast<double>(analysis.high_frequency_ratio) * 100.0, 1) +
            "%); bright/filtered or metallic prompt may amplify artifacts.");
    }
    if (analysis.rms_dbfs < -32.0F) {
        analysis.warnings.push_back(
            "Prompt level is very quiet (" +
            format_fixed(analysis.rms_dbfs, 1) +
            " dBFS RMS); consider enabling RMS normalization.");
    }

    return analysis;
}

} // namespace pocket_tts::detail

namespace pocket_tts {

VoicePromptAnalysis analyze_voice_prompt(
    std::span<const float> mono_pcm,
    std::uint32_t sample_rate) {
    return detail::analyze_voice_prompt_impl(mono_pcm, sample_rate);
}

} // namespace pocket_tts
