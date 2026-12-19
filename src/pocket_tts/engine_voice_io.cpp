#include "engine_internal.hpp"

#include <yyjson.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace pocket_tts::detail {
namespace {

void read_u64(std::istream& input, std::uint64_t& value) {
    std::array<unsigned char, 8> bytes{};
    input.read(reinterpret_cast<char*>(bytes.data()), 8);
    if (!input) {
        throw std::runtime_error("Could not read Safetensors header length.");
    }
    value = 0;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        value |= static_cast<std::uint64_t>(bytes[i]) << (i * 8);
    }
}

struct safetensor_slice {
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
    std::size_t byte_count = 0;
};

safetensor_slice parse_safetensor_tensor_metadata(
    const safetensor_file& file,
    const std::string& tensor_name,
    std::vector<std::uint64_t>& shape,
    std::string& dtype) {
    std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> document(
        yyjson_read(file.header.data(), file.header.size(), YYJSON_READ_NOFLAG),
        &yyjson_doc_free);
    if (!document) {
        throw std::runtime_error("Voice Safetensors header is invalid JSON.");
    }
    const auto* root = yyjson_doc_get_root(document.get());
    if (!yyjson_is_obj(root)) {
        throw std::runtime_error("Voice Safetensors header root must be a JSON object.");
    }
    const yyjson_val* metadata = yyjson_obj_get(root, tensor_name.c_str());
    if (!yyjson_is_obj(metadata)) {
        std::string upstream_name = tensor_name;
        const std::string separator = ".self_attn.";
        const std::size_t separator_pos = upstream_name.find(separator);
        if (separator_pos != std::string::npos) {
            upstream_name.replace(separator_pos, separator.size(), ".self_attn/");
            metadata = yyjson_obj_get(root, upstream_name.c_str());
        }
    }
    if (!yyjson_is_obj(metadata)) {
        throw std::runtime_error("Voice tensor not found: " + tensor_name);
    }
    const auto* dtype_value = yyjson_obj_get(metadata, "dtype");
    const auto* shape_value = yyjson_obj_get(metadata, "shape");
    const auto* offsets_value = yyjson_obj_get(metadata, "data_offsets");
    if (!yyjson_is_str(dtype_value) || !yyjson_is_arr(shape_value) ||
        !yyjson_is_arr(offsets_value) || yyjson_arr_size(offsets_value) != 2) {
        throw std::runtime_error(
            "Voice tensor metadata is incomplete: " + tensor_name);
    }
    dtype = yyjson_get_str(dtype_value);
    shape.clear();
    std::size_t element_count = 1;
    yyjson_val* shape_item = nullptr;
    yyjson_arr_iter shape_iterator;
    yyjson_arr_iter_init(shape_value, &shape_iterator);
    while ((shape_item = yyjson_arr_iter_next(&shape_iterator)) != nullptr) {
        if (!yyjson_is_uint(shape_item)) {
            throw std::runtime_error(
                "Voice tensor shape is invalid: " + tensor_name);
        }
        const std::uint64_t dimension = yyjson_get_uint(shape_item);
        if (dimension > std::numeric_limits<std::size_t>::max() ||
            (dimension != 0 &&
             element_count >
                 std::numeric_limits<std::size_t>::max() /
                     static_cast<std::size_t>(dimension))) {
            throw std::runtime_error(
                "Voice tensor shape exceeds supported dimensions: " +
                tensor_name);
        }
        shape.push_back(dimension);
        element_count *= static_cast<std::size_t>(dimension);
    }
    const auto* begin_value = yyjson_arr_get(offsets_value, 0);
    const auto* end_value = yyjson_arr_get(offsets_value, 1);
    if (!yyjson_is_uint(begin_value) || !yyjson_is_uint(end_value)) {
        throw std::runtime_error(
            "Voice tensor offsets are invalid: " + tensor_name);
    }
    const std::uint64_t begin = yyjson_get_uint(begin_value);
    const std::uint64_t end = yyjson_get_uint(end_value);
    if (end < begin ||
        end - begin > std::numeric_limits<std::size_t>::max() ||
        end - begin > static_cast<std::uint64_t>(
                          std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error(
            "Voice tensor data range is invalid: " + tensor_name);
    }
    const std::size_t byte_count = static_cast<std::size_t>(end - begin);
    std::size_t element_size = 0;
    if (dtype == "F32") {
        element_size = sizeof(float);
    } else if (dtype == "BF16" || dtype == "F16") {
        element_size = sizeof(std::uint16_t);
    } else if (dtype == "I64") {
        element_size = sizeof(std::int64_t);
    } else {
        throw std::runtime_error(
            "Unsupported voice tensor dtype " + dtype + ": " + tensor_name);
    }
    if (element_count >
            std::numeric_limits<std::size_t>::max() / element_size ||
        byte_count != element_count * element_size) {
        throw std::runtime_error(
            "Voice tensor data size does not match its shape: " +
            tensor_name);
    }
    return safetensor_slice{begin, end, byte_count};
}

std::vector<float> decode_safetensor_bytes(
    const unsigned char* data,
    std::size_t byte_count,
    const std::string& dtype,
    const std::string& tensor_name) {
    if (dtype == "F32") {
        std::vector<float> values(byte_count / sizeof(float));
        if (byte_count > 0) {
            std::memcpy(values.data(), data, byte_count);
        }
        return values;
    }
    if (dtype == "BF16") {
        std::vector<float> values(byte_count / 2);
        for (std::size_t i = 0; i < values.size(); ++i) {
            std::uint16_t raw = 0;
            std::memcpy(&raw, data + i * sizeof(std::uint16_t), sizeof(raw));
            values[i] = bf16_to_float(raw);
        }
        return values;
    }
    if (dtype == "F16") {
        std::vector<float> values(byte_count / 2);
        for (std::size_t i = 0; i < values.size(); ++i) {
            std::uint16_t raw = 0;
            std::memcpy(&raw, data + i * sizeof(std::uint16_t), sizeof(raw));
            values[i] = half_to_float(raw);
        }
        return values;
    }
    if (dtype == "I64") {
        std::vector<float> values(byte_count / sizeof(std::int64_t));
        for (std::size_t i = 0; i < values.size(); ++i) {
            std::int64_t raw = 0;
            std::memcpy(&raw, data + i * sizeof(std::int64_t), sizeof(raw));
            values[i] = static_cast<float>(raw);
        }
        return values;
    }
    throw std::runtime_error(
        "Unsupported voice tensor dtype " + dtype + ": " + tensor_name);
}

} // namespace

safetensor_file read_safetensor_header(
    const std::filesystem::path& path,
    std::ifstream& input) {
    if (input.is_open()) {
        input.close();
    }
    input.clear();
    input.open(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Could not open voice Safetensors file.");
    }
    std::uint64_t header_size = 0;
    read_u64(input, header_size);
    if (header_size == 0 || header_size > 64U * 1024U * 1024U) {
        throw std::runtime_error("Voice Safetensors header is invalid.");
    }
    safetensor_file result;
    result.header.resize(static_cast<std::size_t>(header_size));
    input.read(result.header.data(), static_cast<std::streamsize>(header_size));
    if (!input) {
        throw std::runtime_error("Could not read voice Safetensors header.");
    }
    result.data_start = 8 + header_size;
    return result;
}

safetensor_file read_safetensor_header_from_memory(
    std::span<const std::uint8_t> bytes) {
    if (bytes.size() < 8U) {
        throw std::runtime_error("Voice Safetensors buffer is too small.");
    }
    std::uint64_t header_size = 0;
    for (std::size_t i = 0; i < 8U; ++i) {
        header_size |= static_cast<std::uint64_t>(bytes[i]) << (i * 8U);
    }
    if (header_size == 0 || header_size > 64U * 1024U * 1024U ||
        header_size > static_cast<std::uint64_t>(bytes.size() - 8U)) {
        throw std::runtime_error("Voice Safetensors header is invalid.");
    }
    safetensor_file result;
    result.header.assign(
        reinterpret_cast<const char*>(bytes.data() + 8U),
        static_cast<std::size_t>(header_size));
    result.data_start = 8U + header_size;
    return result;
}

std::vector<float> read_safetensor_tensor(
    const std::filesystem::path& path,
    const safetensor_file& file,
    const std::string& tensor_name,
    std::vector<std::uint64_t>& shape,
    std::string& dtype) {
    const safetensor_slice slice =
        parse_safetensor_tensor_metadata(file, tensor_name, shape, dtype);

    std::error_code file_size_error;
    const std::uint64_t file_size =
        std::filesystem::file_size(path, file_size_error);
    if (file_size_error || file.data_start > file_size ||
        slice.begin > file_size - file.data_start ||
        slice.end > file_size - file.data_start) {
        throw std::runtime_error(
            "Voice tensor data range exceeds the file: " + tensor_name);
    }
    std::ifstream input(path, std::ios::binary);
    input.seekg(
        static_cast<std::streamoff>(file.data_start + slice.begin),
        std::ios::beg);
    if (!input) {
        throw std::runtime_error(
            "Could not seek to voice tensor data: " + tensor_name);
    }
    std::vector<unsigned char> bytes(slice.byte_count);
    if (slice.byte_count > 0) {
        input.read(
            reinterpret_cast<char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
        if (!input) {
            throw std::runtime_error(
                "Could not read voice tensor data: " + tensor_name);
        }
    }
    return decode_safetensor_bytes(bytes.data(), slice.byte_count, dtype, tensor_name);
}

std::vector<float> read_safetensor_tensor_from_memory(
    std::span<const std::uint8_t> bytes,
    const safetensor_file& file,
    const std::string& tensor_name,
    std::vector<std::uint64_t>& shape,
    std::string& dtype) {
    const safetensor_slice slice =
        parse_safetensor_tensor_metadata(file, tensor_name, shape, dtype);
    const std::uint64_t total_size = static_cast<std::uint64_t>(bytes.size());
    if (file.data_start > total_size ||
        slice.begin > total_size - file.data_start ||
        slice.end > total_size - file.data_start) {
        throw std::runtime_error(
            "Voice tensor data range exceeds the buffer: " + tensor_name);
    }
    const unsigned char* data =
        reinterpret_cast<const unsigned char*>(
            bytes.data() + static_cast<std::size_t>(file.data_start + slice.begin));
    return decode_safetensor_bytes(data, slice.byte_count, dtype, tensor_name);
}

} // namespace pocket_tts::detail
