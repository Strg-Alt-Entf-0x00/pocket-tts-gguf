#include "sentencepiece_runtime.hpp"

#include <sentencepiece_processor.h>

namespace pocket_tts::detail {

struct SentencePieceRuntime::Impl {
    sentencepiece::SentencePieceProcessor processor;
};

SentencePieceRuntime::SentencePieceRuntime() : impl_(std::make_unique<Impl>()) {}
SentencePieceRuntime::~SentencePieceRuntime() = default;
SentencePieceRuntime::SentencePieceRuntime(SentencePieceRuntime&&) noexcept = default;
SentencePieceRuntime& SentencePieceRuntime::operator=(SentencePieceRuntime&&) noexcept = default;

bool SentencePieceRuntime::load_from_serialized_proto(const std::string& serialized_proto) {
    return impl_->processor.LoadFromSerializedProto(serialized_proto).ok();
}

bool SentencePieceRuntime::load(const std::string& path) {
    return impl_->processor.Load(path).ok();
}

int SentencePieceRuntime::piece_size() const {
    return impl_->processor.GetPieceSize();
}

bool SentencePieceRuntime::encode(const std::string& text, std::vector<int>& ids) const {
    return impl_->processor.Encode(text, &ids).ok();
}

bool SentencePieceRuntime::decode(const std::vector<int>& ids, std::string& text) const {
    return impl_->processor.Decode(ids, &text).ok();
}

} // namespace pocket_tts::detail
