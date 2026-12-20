#pragma once

#include <memory>
#include <string>
#include <vector>

namespace pocket_tts::detail {

class SentencePieceRuntime {
public:
    SentencePieceRuntime();
    ~SentencePieceRuntime();

    SentencePieceRuntime(const SentencePieceRuntime&) = delete;
    SentencePieceRuntime& operator=(const SentencePieceRuntime&) = delete;
    SentencePieceRuntime(SentencePieceRuntime&&) noexcept;
    SentencePieceRuntime& operator=(SentencePieceRuntime&&) noexcept;

    bool load_from_serialized_proto(const std::string& serialized_proto);
    bool load(const std::string& path);
    int piece_size() const;
    bool encode(const std::string& text, std::vector<int>& ids) const;
    bool decode(const std::vector<int>& ids, std::string& text) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace pocket_tts::detail
