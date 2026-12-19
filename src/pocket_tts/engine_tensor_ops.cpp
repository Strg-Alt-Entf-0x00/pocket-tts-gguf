#include "engine_internal.hpp"

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace pocket_tts::detail {
namespace {

constexpr int kCudaMmfMaxColumns = 16;
constexpr std::size_t kGraphMetaArenaBytes = 256U * 1024U;

void cpu_exact_gelu_tanh_op(
    ggml_tensor* dst,
    const ggml_tensor* a,
    int ith,
    int nth,
    void* /*userdata*/) {
    constexpr float kCoeff = 0.044715F;
    constexpr float kScale = 0.7978845608028654F;

    const int64_t total = ggml_nelements(dst);
    const int64_t chunk = (total + nth - 1) / nth;
    const int64_t start = static_cast<int64_t>(ith) * chunk;
    const int64_t end = std::min(total, start + chunk);
    if (start >= end) {
        return;
    }

    if (ggml_is_contiguous(a) && ggml_is_contiguous(dst)) {
        const auto* src_ptr = static_cast<const float*>(a->data);
        auto* dst_ptr = static_cast<float*>(dst->data);
        for (int64_t i = start; i < end; ++i) {
            const float x = src_ptr[i];
            const float x3 = x * x * x;
            dst_ptr[i] = 0.5F * x * (1.0F + std::tanh(kScale * (x + kCoeff * x3)));
        }
        return;
    }

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const auto* a_bytes = static_cast<const char*>(a->data);
    auto* d_bytes = static_cast<char*>(dst->data);
    for (int64_t idx = start; idx < end; ++idx) {
        const int64_t i0 = idx % ne0;
        const int64_t t1 = idx / ne0;
        const int64_t i1 = t1 % ne1;
        const int64_t t2 = t1 / ne1;
        const int64_t i2 = t2 % ne2;
        const int64_t i3 = t2 / ne2;
        const float x = *reinterpret_cast<const float*>(
            a_bytes + i0 * a->nb[0] + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
        const float x3 = x * x * x;
        *reinterpret_cast<float*>(
            d_bytes + i0 * dst->nb[0] + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]) =
            0.5F * x * (1.0F + std::tanh(kScale * (x + kCoeff * x3)));
    }
}

void cpu_exact_rope_op(
    ggml_tensor* dst,
    const ggml_tensor* x,
    const ggml_tensor* cos_t,
    const ggml_tensor* sin_t,
    int ith,
    int nth,
    void* /*userdata*/) {
    const int64_t head_dim = x->ne[0];
    const int64_t heads = x->ne[1];
    const int64_t frames = x->ne[2];
    const int64_t half = head_dim / 2;

    const int64_t total_vecs = heads * frames;
    const int64_t chunk = (total_vecs + nth - 1) / nth;
    const int64_t start = static_cast<int64_t>(ith) * chunk;
    const int64_t end = std::min(total_vecs, start + chunk);
    if (start >= end) {
        return;
    }

    const auto* x_bytes = static_cast<const char*>(x->data);
    auto* dst_bytes = static_cast<char*>(dst->data);
    const auto* cos_bytes = static_cast<const char*>(cos_t->data);
    const auto* sin_bytes = static_cast<const char*>(sin_t->data);

    for (int64_t idx = start; idx < end; ++idx) {
        const int64_t f = idx / heads;
        const int64_t h = idx % heads;
        const auto* src = reinterpret_cast<const float*>(
            x_bytes + h * x->nb[1] + f * x->nb[2]);
        auto* out = reinterpret_cast<float*>(
            dst_bytes + h * dst->nb[1] + f * dst->nb[2]);
        const auto* c = reinterpret_cast<const float*>(cos_bytes + f * cos_t->nb[2]);
        const auto* s = reinterpret_cast<const float*>(sin_bytes + f * sin_t->nb[2]);

        for (int64_t d = 0; d < half; ++d) {
            const float xr = src[2 * d];
            const float xi = src[2 * d + 1];
            const float cd = c[d];
            const float sd = s[d];
            out[2 * d] = xr * cd - xi * sd;
            out[2 * d + 1] = xr * sd + xi * cd;
        }
    }
}

void cpu_conv1d_im2col_op(
    ggml_tensor* dst,
    int ith,
    int nth,
    void* userdata) {
    const std::uintptr_t packed = reinterpret_cast<std::uintptr_t>(userdata);
    const int64_t kernel = static_cast<int64_t>(packed >> 16U);
    const int64_t stride = static_cast<int64_t>(packed & 0xFFFFU);

    const ggml_tensor* x_t = dst->src[0];
    const ggml_tensor* prev_t = dst->src[1];
    const int64_t in_channels = x_t->ne[0];
    const int64_t prev_frames = prev_t != nullptr ? prev_t->ne[1] : 0;
    const int64_t t_out = dst->ne[1];

    const int64_t chunk = (t_out + nth - 1) / nth;
    const int64_t start = static_cast<int64_t>(ith) * chunk;
    const int64_t end = std::min(t_out, start + chunk);
    if (start >= end) {
        return;
    }

    const auto* x_bytes = static_cast<const char*>(x_t->data);
    const auto* prev_bytes = prev_t != nullptr ? static_cast<const char*>(prev_t->data) : nullptr;
    auto* dst_bytes = static_cast<char*>(dst->data);
    const std::size_t frame_bytes = static_cast<std::size_t>(in_channels) * sizeof(float);

    for (int64_t to = start; to < end; ++to) {
        char* out_col = dst_bytes + to * dst->nb[1];
        const int64_t base_frame = to * stride;
        for (int64_t k = 0; k < kernel; ++k) {
            const int64_t sf = base_frame + k;
            const char* src_frame = sf < prev_frames
                ? (prev_bytes + sf * prev_t->nb[1])
                : (x_bytes + (sf - prev_frames) * x_t->nb[1]);
            std::memcpy(out_col + static_cast<std::size_t>(k) * frame_bytes, src_frame, frame_bytes);
        }
    }
}

void cpu_convtranspose_overlap_add_op(
    ggml_tensor* dst,
    int ith,
    int nth,
    void* userdata) {
    const int64_t stride = static_cast<int64_t>(reinterpret_cast<std::uintptr_t>(userdata));
    const ggml_tensor* y_t = dst->src[0];
    const ggml_tensor* partial_t = dst->src[1];
    const ggml_tensor* bias_t = dst->src[2];

    const int64_t out_channels = partial_t->ne[0];
    const int64_t t_in = y_t->ne[1];
    const int64_t total_frames = stride * t_in;

    const int64_t chunk = (total_frames + nth - 1) / nth;
    const int64_t start = static_cast<int64_t>(ith) * chunk;
    const int64_t end = std::min(total_frames, start + chunk);
    if (start >= end) {
        return;
    }

    const auto* y_bytes = static_cast<const char*>(y_t->data);
    const auto* partial_bytes = static_cast<const char*>(partial_t->data);
    const auto* bias_ptr = bias_t != nullptr ? static_cast<const float*>(bias_t->data) : nullptr;
    auto* dst_bytes = static_cast<char*>(dst->data);
    const std::size_t chan_bytes = static_cast<std::size_t>(out_channels) * sizeof(float);

    for (int64_t out_f = start; out_f < end; ++out_f) {
        const int64_t ti = out_f / stride;
        const int64_t k = out_f % stride;

        const auto* first_ptr = reinterpret_cast<const float*>(
            y_bytes + ti * y_t->nb[1] + static_cast<std::size_t>(k) * chan_bytes);
        const auto* overlap_ptr = ti == 0
            ? reinterpret_cast<const float*>(partial_bytes + k * partial_t->nb[1])
            : reinterpret_cast<const float*>(
                  y_bytes + (ti - 1) * y_t->nb[1] +
                  static_cast<std::size_t>(stride + k) * chan_bytes);
        auto* out_ptr = reinterpret_cast<float*>(dst_bytes + out_f * dst->nb[1]);

        if (bias_ptr != nullptr) {
            for (int64_t c = 0; c < out_channels; ++c) {
                out_ptr[c] = first_ptr[c] + overlap_ptr[c] + bias_ptr[c];
            }
        } else {
            for (int64_t c = 0; c < out_channels; ++c) {
                out_ptr[c] = first_ptr[c] + overlap_ptr[c];
            }
        }
    }
}

} // namespace

bool cpu_has_fast_f16_f32() noexcept {
    return ggml_cpu_has_avx512() != 0 ||
           (ggml_cpu_has_avx() != 0 && ggml_cpu_has_f16c() != 0) ||
           ggml_cpu_has_fp16_va() != 0;
}

int checked_frame_count(std::size_t elements, int channels) {
    if (channels <= 0 || elements % static_cast<std::size_t>(channels) != 0 ||
        elements / static_cast<std::size_t>(channels) >
            static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::length_error("Audio tensor frame count is invalid or too large.");
    }
    return static_cast<int>(elements / static_cast<std::size_t>(channels));
}

std::vector<float> unpack_raw_f32(
    const void* raw_data,
    ggml_type type,
    std::size_t count) {
    if (raw_data == nullptr && count > 0) {
        throw std::runtime_error("Cannot unpack null raw tensor buffer.");
    }
    std::vector<float> values(count);
    if (count == 0) {
        return values;
    }
    if (type == GGML_TYPE_F32) {
        std::memcpy(values.data(), raw_data, count * sizeof(float));
        return values;
    }
    if (type == GGML_TYPE_BF16) {
        const auto* src = static_cast<const std::uint16_t*>(raw_data);
        for (std::size_t i = 0; i < count; ++i) {
            values[i] = bf16_to_float(src[i]);
        }
        return values;
    }
    if (type == GGML_TYPE_F16) {
        const auto* src = static_cast<const std::uint16_t*>(raw_data);
        for (std::size_t i = 0; i < count; ++i) {
            values[i] = half_to_float(src[i]);
        }
        return values;
    }
    if (type == GGML_TYPE_I32) {
        const auto* src = static_cast<const std::int32_t*>(raw_data);
        for (std::size_t i = 0; i < count; ++i) {
            values[i] = static_cast<float>(src[i]);
        }
        return values;
    }
    throw std::runtime_error(
        "Unsupported tensor dtype for F32 unpack: " + std::string(ggml_type_name(type)));
}

std::vector<float> unpack_tensor_f32(const ggml_tensor* tensor) {
    if (tensor == nullptr || !supports_tensor_element_type(tensor)) {
        throw std::runtime_error(
            "Cannot unpack tensor with null pointer or unsupported dtype.");
    }
    return unpack_raw_f32(
        tensor->data,
        tensor->type,
        static_cast<std::size_t>(ggml_nelements(tensor)));
}

GgmlMatMulRunner::GgmlMatMulRunner() = default;

GgmlMatMulRunner::~GgmlMatMulRunner() {
    reset();
}

void GgmlMatMulRunner::reset() noexcept {
    if (allocr_ != nullptr) {
        ggml_gallocr_free(allocr_);
        allocr_ = nullptr;
    }
    backend_ = nullptr;
    is_cuda_ = false;
    graph_meta_buffer_.clear();
    padded_input_.clear();
    padded_output_.clear();
}

void GgmlMatMulRunner::initialize(ggml_backend_t backend) {
    reset();
    if (backend == nullptr) {
        throw std::invalid_argument("GgmlMatMulRunner requires a valid GGML backend.");
    }
    backend_ = backend;
    is_cuda_ = std::string_view(ggml_backend_name(backend)).starts_with("CUDA");
    allocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (allocr_ == nullptr) {
        throw std::runtime_error("Could not create GGML graph allocator.");
    }
    graph_meta_buffer_.resize(kGraphMetaArenaBytes);
}

void GgmlMatMulRunner::mul_mat(
    ggml_tensor* weight,
    const float* input,
    int input_size,
    int output_size,
    int columns,
    float* output,
    const float* bias) {
    if (backend_ == nullptr || allocr_ == nullptr) {
        throw std::runtime_error("GgmlMatMulRunner has not been initialized.");
    }
    if (weight == nullptr || input == nullptr || output == nullptr ||
        input_size <= 0 || output_size <= 0 || columns <= 0 ||
        weight->ne[0] != input_size || weight->ne[1] != output_size ||
        weight->ne[2] != 1 || weight->ne[3] != 1 ||
        !ggml_is_contiguous(weight) ||
        !supports_ggml_matmul_weight_type(weight->type)) {
        throw std::runtime_error(
            "GGML matrix operation received an unsupported tensor shape or dtype.");
    }

    const int graph_columns = is_cuda_
        ? std::max(columns, kCudaMmfMaxColumns + 1)
        : columns;

    ggml_init_params params{};
    params.mem_size = graph_meta_buffer_.size();
    params.mem_buffer = graph_meta_buffer_.data();
    params.no_alloc = true;

    std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
        ggml_init(params),
        ggml_free);
    if (context == nullptr) {
        throw std::runtime_error("Could not initialize reusable GGML graph context.");
    }

    ggml_tensor* input_tensor =
        ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, input_size, graph_columns);
    ggml_tensor* output_tensor =
        ggml_mul_mat(context.get(), weight, input_tensor);
    if (input_tensor == nullptr || output_tensor == nullptr ||
        output_tensor->ne[0] != output_size ||
        output_tensor->ne[1] != graph_columns) {
        throw std::runtime_error("GGML matrix graph dimensions are invalid.");
    }
    if (!ggml_prec_set_acc(output_tensor, GGML_PREC_F32)) {
        throw std::runtime_error("Could not request F32 GGML matrix accumulation.");
    }

    ggml_cgraph* graph = ggml_new_graph(context.get());
    if (graph == nullptr) {
        throw std::runtime_error("Could not allocate GGML matrix graph.");
    }
    ggml_build_forward_expand(graph, output_tensor);

    if (!ggml_gallocr_alloc_graph(allocr_, graph)) {
        throw std::runtime_error("Could not allocate GGML matrix graph tensors.");
    }

    const float* graph_input = input;
    if (graph_columns != columns) {
        padded_input_.assign(
            static_cast<std::size_t>(input_size) * graph_columns,
            0.0F);
        std::memcpy(
            padded_input_.data(),
            input,
            static_cast<std::size_t>(input_size) * columns * sizeof(float));
        graph_input = padded_input_.data();
    }

    ggml_backend_tensor_set(input_tensor, graph_input, 0, ggml_nbytes(input_tensor));
    if (ggml_backend_graph_compute(backend_, graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("GGML matrix graph execution failed.");
    }

    if (graph_columns == columns) {
        ggml_backend_tensor_get(output_tensor, output, 0, ggml_nbytes(output_tensor));
    } else {
        padded_output_.resize(
            static_cast<std::size_t>(output_size) * graph_columns);
        ggml_backend_tensor_get(
            output_tensor,
            padded_output_.data(),
            0,
            ggml_nbytes(output_tensor));
        std::memcpy(
            output,
            padded_output_.data(),
            static_cast<std::size_t>(output_size) * columns * sizeof(float));
    }

    if (bias != nullptr) {
        for (int col = 0; col < columns; ++col) {
            float* col_out = output + static_cast<std::size_t>(col) * output_size;
            for (int row = 0; row < output_size; ++row) {
                col_out[row] += bias[row];
            }
        }
    }
}

GgmlGraphExecutor::~GgmlGraphExecutor() {
    reset();
}

GgmlGraphExecutor::GgmlGraphExecutor(GgmlGraphExecutor&& other) noexcept
    : backend_(other.backend_),
      allocr_(other.allocr_),
      graph_meta_buffer_(std::move(other.graph_meta_buffer_)) {
    other.backend_ = nullptr;
    other.allocr_ = nullptr;
}

GgmlGraphExecutor& GgmlGraphExecutor::operator=(GgmlGraphExecutor&& other) noexcept {
    if (this != &other) {
        reset();
        backend_ = other.backend_;
        allocr_ = other.allocr_;
        graph_meta_buffer_ = std::move(other.graph_meta_buffer_);
        other.backend_ = nullptr;
        other.allocr_ = nullptr;
    }
    return *this;
}

void GgmlGraphExecutor::reset() noexcept {
    if (allocr_ != nullptr) {
        ggml_gallocr_free(allocr_);
        allocr_ = nullptr;
    }
    backend_ = nullptr;
    graph_meta_buffer_.clear();
}

void GgmlGraphExecutor::initialize(ggml_backend_t backend, std::size_t meta_bytes) {
    reset();
    if (backend == nullptr) {
        throw std::invalid_argument("GgmlGraphExecutor requires a valid GGML backend.");
    }
    backend_ = backend;
    allocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (allocr_ == nullptr) {
        throw std::runtime_error("Could not create GGML graph allocator.");
    }
    graph_meta_buffer_.resize(std::max<std::size_t>(meta_bytes, 256U * 1024U));
}

ggml_tensor* ggml_mul_mat_f32(
    ggml_context* ctx,
    ggml_tensor* weight,
    ggml_tensor* input,
    bool avoid_cuda_mmf) {
    // On NVIDIA Ampere+ GPUs, GGML v1.3.0 routes non-quantized 2..16-column
    // GEMMs to mmf.cu which executes hardcoded TF32 (for F32) or FP16 MMA
    // Tensor Core PTX (10-bit mantissa), ignoring GGML_PREC_F32 and
    // NVIDIA_TF32_OVERRIDE=0. Padding ne[1] to 17 forces cuBLAS CUBLAS_COMPUTE_32F.
    // Single-column GEMVs (ne[1] == 1) already route to exact F32 mmvf.cu.
    const bool pad_for_cuda =
        avoid_cuda_mmf &&
        !ggml_is_quantized(weight->type) &&
        input->ne[1] >= 2 &&
        input->ne[1] <= kCudaMmfMaxColumns;
    const int64_t orig_cols = input->ne[1];
    ggml_tensor* effective_input = input;
    if (pad_for_cuda) {
        const int pad_cols = static_cast<int>((kCudaMmfMaxColumns + 1) - orig_cols);
        effective_input = ggml_pad(ctx, input, 0, pad_cols, 0, 0);
    }
    ggml_tensor* out = ggml_mul_mat(ctx, weight, effective_input);
    if (out == nullptr || !ggml_prec_set_acc(out, GGML_PREC_F32)) {
        throw std::runtime_error("Failed to create F32-accumulated ggml_mul_mat node.");
    }
    if (pad_for_cuda) {
        if (out->ne[2] == 1 && out->ne[3] == 1) {
            // 2D slice along ne[1] keeps both rows and columns contiguous.
            out = ggml_view_2d(ctx, out, out->ne[0], orig_cols, out->nb[1], 0);
        } else {
            ggml_tensor* sliced = ggml_view_4d(
                ctx, out, out->ne[0], orig_cols, out->ne[2], out->ne[3],
                out->nb[1], out->nb[2], out->nb[3], 0);
            out = ggml_cont(ctx, sliced);
        }
    }
    return out;
}

ggml_tensor* ggml_linear_f32(
    ggml_context* ctx,
    ggml_tensor* weight,
    ggml_tensor* bias,
    ggml_tensor* input,
    bool avoid_cuda_mmf) {
    ggml_tensor* out = ggml_mul_mat_f32(ctx, weight, input, avoid_cuda_mmf);
    if (bias != nullptr) {
        out = ggml_add(ctx, out, bias);
    }
    return out;
}

ggml_tensor* ggml_layer_norm_affine(
    ggml_context* ctx,
    ggml_tensor* x,
    ggml_tensor* weight,
    ggml_tensor* bias,
    float eps) {
    ggml_tensor* y = ggml_norm(ctx, x, eps);
    if (weight != nullptr) {
        y = ggml_mul(ctx, y, weight);
    }
    if (bias != nullptr) {
        y = ggml_add(ctx, y, bias);
    }
    return y;
}

ggml_tensor* ggml_exact_gelu_tanh(
    ggml_context* ctx,
    ggml_tensor* x,
    bool use_cpu_fused) {
    // Exact F32 PyTorch gelu(approximate='tanh'):
    //   0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    // Avoids GGML's default ggml_gelu which uses a 16-bit FP16 lookup table.
    if (use_cpu_fused && x->type == GGML_TYPE_F32) {
        const int n_tasks = ggml_nelements(x) <= 8192 ? 1 : GGML_N_TASKS_MAX;
        return ggml_map_custom1(ctx, x, cpu_exact_gelu_tanh_op, n_tasks, nullptr);
    }
    ggml_tensor* x2 = ggml_sqr(ctx, x);
    ggml_tensor* x3 = ggml_mul(ctx, x2, x);
    ggml_tensor* inner = ggml_add(ctx, x, ggml_scale(ctx, x3, 0.044715F));
    ggml_tensor* t = ggml_tanh(ctx, ggml_scale(ctx, inner, 0.7978845608028654F));
    return ggml_mul(ctx, ggml_scale(ctx, x, 0.5F), ggml_scale_bias(ctx, t, 1.0F, 1.0F));
}

void fill_rope_cos_sin(
    int head_dim,
    int offset,
    int frames,
    float max_period,
    std::vector<float>& cos_out,
    std::vector<float>& sin_out) {
    if (head_dim <= 0 || (head_dim % 2) != 0 || frames <= 0) {
        throw std::runtime_error("fill_rope_cos_sin received invalid dimensions.");
    }
    const int half = head_dim / 2;
    cos_out.resize(static_cast<std::size_t>(frames) * half);
    sin_out.resize(static_cast<std::size_t>(frames) * half);

    const float log_scale =
        static_cast<float>(-std::log(static_cast<double>(max_period)) * 2.0 / static_cast<double>(head_dim));
    std::vector<float> freqs(static_cast<std::size_t>(half));
    for (int d = 0; d < half; ++d) {
        freqs[static_cast<std::size_t>(d)] = std::exp(static_cast<float>(d) * log_scale);
    }

    for (int t = 0; t < frames; ++t) {
        const float pos = static_cast<float>(offset + t);
        float* c_row = cos_out.data() + static_cast<std::size_t>(t) * half;
        float* s_row = sin_out.data() + static_cast<std::size_t>(t) * half;
        for (int d = 0; d < half; ++d) {
            const float angle = freqs[static_cast<std::size_t>(d)] * pos;
            c_row[d] = std::cos(angle);
            s_row[d] = std::sin(angle);
        }
    }
}

ggml_tensor* ggml_exact_rope(
    ggml_context* ctx,
    ggml_tensor* x,
    ggml_tensor* cos_in,
    ggml_tensor* sin_in,
    bool use_cpu_fused) {
    const int64_t head_dim = x->ne[0];
    const int64_t heads = x->ne[1];
    const int64_t frames = x->ne[2];
    const int64_t half = head_dim / 2;
    if (head_dim <= 0 || (head_dim % 2) != 0 ||
        cos_in->ne[0] != half || cos_in->ne[1] != 1 || cos_in->ne[2] != frames ||
        sin_in->ne[0] != half || sin_in->ne[1] != 1 || sin_in->ne[2] != frames) {
        throw std::runtime_error("ggml_exact_rope received incompatible tensor shapes.");
    }

    if (use_cpu_fused && x->type == GGML_TYPE_F32 &&
        cos_in->type == GGML_TYPE_F32 && sin_in->type == GGML_TYPE_F32) {
        const int n_tasks = (heads * frames <= 16) ? 1 : GGML_N_TASKS_MAX;
        return ggml_map_custom3(ctx, x, cos_in, sin_in, cpu_exact_rope_op, n_tasks, nullptr);
    }

    ggml_tensor* x_pair = ggml_reshape_4d(ctx, x, 2, half, heads, frames);
    ggml_tensor* x_split = ggml_cont(ctx, ggml_permute(ctx, x_pair, 3, 0, 1, 2)); // [half, heads, frames, 2]
    ggml_tensor* xr = ggml_view_3d(
        ctx, x_split, half, heads, frames, x_split->nb[1], x_split->nb[2], 0);
    ggml_tensor* xi = ggml_view_3d(
        ctx, x_split, half, heads, frames, x_split->nb[1], x_split->nb[2], x_split->nb[3]);

    ggml_tensor* out_r = ggml_sub(ctx, ggml_mul(ctx, xr, cos_in), ggml_mul(ctx, xi, sin_in));
    ggml_tensor* out_i = ggml_add(ctx, ggml_mul(ctx, xr, sin_in), ggml_mul(ctx, xi, cos_in));

    ggml_tensor* stacked = ggml_concat(
        ctx,
        ggml_reshape_4d(ctx, out_r, half, heads, frames, 1),
        ggml_reshape_4d(ctx, out_i, half, heads, frames, 1),
        3); // [half, heads, frames, 2]
    ggml_tensor* interleaved = ggml_cont(ctx, ggml_permute(ctx, stacked, 1, 2, 3, 0)); // [2, half, heads, frames]
    return ggml_reshape_3d(ctx, interleaved, head_dim, heads, frames);
}

ggml_tensor* ggml_streaming_conv1d(
    ggml_context* ctx,
    ggml_cgraph* graph,
    ggml_tensor* x,
    ggml_tensor* weight,
    ggml_tensor* bias,
    ggml_tensor* prev_state,
    int kernel,
    int stride,
    bool use_cpu_fused,
    bool avoid_cuda_mmf) {
    const int64_t in_channels = x->ne[0];
    const int64_t t_in = x->ne[1];
    if (kernel <= 0 || stride <= 0 || t_in <= 0 || (t_in % stride) != 0) {
        throw std::runtime_error("ggml_streaming_conv1d received invalid dimensions.");
    }
    const int64_t prev_frames = kernel - stride;
    if (prev_frames < 0) {
        throw std::runtime_error("ggml_streaming_conv1d requires kernel >= stride.");
    }

    if (kernel == 1 && stride == 1) {
        return ggml_linear_f32(ctx, weight, bias, x, avoid_cuda_mmf);
    }

    if (prev_frames > 0) {
        if (prev_state == nullptr || prev_state->ne[0] != in_channels ||
            prev_state->ne[1] != prev_frames) {
            throw std::runtime_error("ggml_streaming_conv1d prev_state shape mismatch.");
        }
    }

    const int64_t total_frames = t_in + prev_frames;
    const int64_t t_out = (total_frames - kernel) / stride + 1;

    if (use_cpu_fused && x->type == GGML_TYPE_F32 &&
        (prev_frames == 0 || prev_state->type == GGML_TYPE_F32) &&
        kernel <= 65535 && stride <= 65535) {
        ggml_tensor* args[2] = {x, prev_state};
        const int n_args = prev_frames > 0 ? 2 : 1;
        const std::uintptr_t packed =
            (static_cast<std::uintptr_t>(kernel) << 16U) | static_cast<std::uintptr_t>(stride);
        const int64_t elems = static_cast<int64_t>(kernel) * in_channels * t_out;
        const int n_tasks = elems <= 8192 ? 1 : GGML_N_TASKS_MAX;
        ggml_tensor* x_col = ggml_custom_4d(
            ctx,
            GGML_TYPE_F32,
            static_cast<int64_t>(kernel) * in_channels,
            t_out,
            1,
            1,
            args,
            n_args,
            cpu_conv1d_im2col_op,
            n_tasks,
            reinterpret_cast<void*>(packed));
        ggml_tensor* out = ggml_linear_f32(ctx, weight, bias, x_col, avoid_cuda_mmf);

        if (prev_frames > 0 && graph != nullptr) {
            ggml_build_forward_expand(graph, out);
            if (t_in >= prev_frames) {
                ggml_tensor* new_prev = ggml_view_2d(
                    ctx, x, in_channels, prev_frames, x->nb[1],
                    static_cast<std::size_t>(t_in - prev_frames) * x->nb[1]);
                ggml_build_forward_expand(graph, ggml_cpy(ctx, new_prev, prev_state));
            } else {
                ggml_tensor* x_pad = ggml_concat(ctx, prev_state, x, 1);
                ggml_tensor* new_prev = ggml_view_2d(
                    ctx, x_pad, in_channels, prev_frames, x_pad->nb[1],
                    static_cast<std::size_t>(total_frames - prev_frames) * x_pad->nb[1]);
                ggml_build_forward_expand(graph, ggml_cpy(ctx, new_prev, prev_state));
            }
        }
        return out;
    }

    ggml_tensor* x_pad = prev_frames > 0 ? ggml_concat(ctx, prev_state, x, 1) : x;
    const std::size_t col_stride = static_cast<std::size_t>(stride) * x_pad->nb[1];

    ggml_tensor* x_col = ggml_view_2d(
        ctx, x_pad, in_channels, t_out, col_stride, 0);
    if (kernel == 1) {
        if (stride > 1) {
            x_col = ggml_cont(ctx, x_col);
        }
    } else {
        for (int k = 1; k < kernel; ++k) {
            ggml_tensor* vk = ggml_view_2d(
                ctx, x_pad, in_channels, t_out, col_stride,
                static_cast<std::size_t>(k) * x_pad->nb[1]);
            x_col = ggml_concat(ctx, x_col, vk, 0);
        }
    }

    ggml_tensor* out = ggml_linear_f32(ctx, weight, bias, x_col, avoid_cuda_mmf);

    // Ensure `out` (which reads `prev_state` via `x_pad`) is scheduled BEFORE
    // overwriting `prev_state` with the tail of `x_pad`.
    if (prev_frames > 0 && graph != nullptr) {
        ggml_build_forward_expand(graph, out);
        ggml_tensor* new_prev = ggml_view_2d(
            ctx, x_pad, in_channels, prev_frames, x_pad->nb[1],
            static_cast<std::size_t>(total_frames - prev_frames) * x_pad->nb[1]);
        ggml_build_forward_expand(graph, ggml_cpy(ctx, new_prev, prev_state));
    }
    return out;
}

ggml_tensor* ggml_streaming_convtranspose1d(
    ggml_context* ctx,
    ggml_cgraph* graph,
    ggml_tensor* x,
    ggml_tensor* weight,
    ggml_tensor* bias,
    ggml_tensor* partial_state,
    int kernel,
    int stride,
    bool use_cpu_fused,
    bool avoid_cuda_mmf) {
    const int64_t t_in = x->ne[1];
    if (kernel <= 0 || stride <= 0 || kernel != 2 * stride || t_in <= 0) {
        throw std::runtime_error(
            "ggml_streaming_convtranspose1d requires kernel == 2 * stride and t_in > 0.");
    }
    if (partial_state == nullptr || partial_state->ne[1] != stride) {
        throw std::runtime_error(
            "ggml_streaming_convtranspose1d partial_state shape mismatch.");
    }
    const int64_t out_channels = partial_state->ne[0];
    if (weight->ne[1] != static_cast<int64_t>(kernel) * out_channels) {
        throw std::runtime_error(
            "ggml_streaming_convtranspose1d weight output dimension mismatch.");
    }

    // Single GEMM produces [K * C_out, T_in], layout [C_out, K, T_in].
    ggml_tensor* y_col = ggml_mul_mat_f32(ctx, weight, x, avoid_cuda_mmf);

    if (use_cpu_fused && partial_state->type == GGML_TYPE_F32 &&
        (bias == nullptr || bias->type == GGML_TYPE_F32)) {
        ggml_tensor* args[3] = {y_col, partial_state, bias};
        const int n_args = bias != nullptr ? 3 : 2;
        const int64_t total_out_frames = static_cast<int64_t>(stride) * t_in;
        const int n_tasks = (out_channels * total_out_frames <= 8192) ? 1 : GGML_N_TASKS_MAX;
        ggml_tensor* out = ggml_custom_4d(
            ctx,
            GGML_TYPE_F32,
            out_channels,
            total_out_frames,
            1,
            1,
            args,
            n_args,
            cpu_convtranspose_overlap_add_op,
            n_tasks,
            reinterpret_cast<void*>(static_cast<std::uintptr_t>(stride)));

        if (graph != nullptr) {
            ggml_build_forward_expand(graph, out);
            const std::size_t row_bytes = static_cast<std::size_t>(out_channels) * sizeof(float);
            const std::size_t tail_offset =
                static_cast<std::size_t>(t_in - 1) * y_col->nb[1] +
                static_cast<std::size_t>(stride) * row_bytes;
            ggml_tensor* new_partial = ggml_view_2d(
                ctx, y_col, out_channels, stride, row_bytes, tail_offset);
            ggml_build_forward_expand(graph, ggml_cpy(ctx, new_partial, partial_state));
        }
        return out;
    }

    ggml_tensor* y_3d = ggml_reshape_3d(ctx, y_col, out_channels, kernel, t_in);

    // First half (k in [0..S-1]) and second half (k in [S..2S-1]).
    ggml_tensor* first_half = ggml_reshape_2d(
        ctx,
        ggml_cont(
            ctx,
            ggml_view_3d(
                ctx, y_3d, out_channels, stride, t_in,
                y_3d->nb[1], y_3d->nb[2], 0)),
        out_channels,
        static_cast<int64_t>(stride) * t_in);

    ggml_tensor* second_half = ggml_reshape_2d(
        ctx,
        ggml_cont(
            ctx,
            ggml_view_3d(
                ctx, y_3d, out_channels, stride, t_in,
                y_3d->nb[1], y_3d->nb[2],
                static_cast<std::size_t>(stride) * y_3d->nb[1])),
        out_channels,
        static_cast<int64_t>(stride) * t_in);

    ggml_tensor* overlap = partial_state;
    if (t_in > 1) {
        ggml_tensor* second_prefix = ggml_view_2d(
            ctx, second_half, out_channels,
            static_cast<int64_t>(stride) * (t_in - 1),
            second_half->nb[1], 0);
        overlap = ggml_concat(ctx, partial_state, second_prefix, 1);
    }

    ggml_tensor* out = ggml_add(ctx, first_half, overlap);
    if (bias != nullptr) {
        out = ggml_add(ctx, out, bias);
    }

    // Schedule `out` (which reads `partial_state`) BEFORE saving the new
    // unbiased overlap tail into `partial_state`.
    if (graph != nullptr) {
        ggml_build_forward_expand(graph, out);
        ggml_tensor* new_partial = ggml_view_2d(
            ctx, second_half, out_channels, stride, second_half->nb[1],
            static_cast<std::size_t>(stride) * static_cast<std::size_t>(t_in - 1) *
                second_half->nb[1]);
        ggml_build_forward_expand(graph, ggml_cpy(ctx, new_partial, partial_state));
    }
    return out;
}

} // namespace pocket_tts::detail
