#include "engine_internal.hpp"

#include <sentencepiece_processor.h>
#include <yyjson.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pocket_tts::detail {
namespace {

constexpr std::string_view kMetaspace = "\xe2\x96\x81";

std::string to_lower_ascii(std::string_view input) {
    std::string out(input);
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::string trim_ascii_whitespace(std::string_view value) {
    const std::size_t start = value.find_first_not_of(" \t\r\n");
    if (start == std::string_view::npos) {
        return {};
    }
    const std::size_t end = value.find_last_not_of(" \t\r\n");
    return std::string(value.substr(start, end - start + 1));
}

void replace_all_in_place(std::string& text, std::string_view from, std::string_view to) {
    if (from.empty()) {
        return;
    }
    std::size_t pos = 0;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
    }
}

// Advances one UTF-8 codepoint safely (returns byte length >= 1).
std::size_t utf8_char_length(std::string_view s, std::size_t index) {
    const unsigned char c = static_cast<unsigned char>(s[index]);
    std::size_t len = 1;
    if ((c & 0x80U) == 0U) {
        len = 1;
    } else if ((c & 0xE0U) == 0xC0U) {
        len = 2;
    } else if ((c & 0xF0U) == 0xE0U) {
        len = 3;
    } else if ((c & 0xF8U) == 0xF0U) {
        len = 4;
    }
    return std::min(len, s.size() - index);
}

bool is_sentence_abbreviation(std::string_view word) {
    static constexpr std::array<std::string_view, 9> kTitles = {
        "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Rev.", "vs.", "e.g.", "i.e."
    };
    for (const auto title : kTitles) {
        if (word == title) {
            return true;
        }
    }
    return false;
}

// Matches upstream _ENDS_WITH_DECIMAL_NUMBER = r"\d[.,]\d+\W*$":
// prevents ending a chunk on "... $822.95," or "... de 822,95 €,".
bool ends_with_decimal_number(std::string_view text) {
    if (text.empty()) {
        return false;
    }
    std::size_t i = text.size();
    // Skip trailing non-word characters (punctuation, spaces, currency symbols).
    while (i > 0) {
        const unsigned char c = static_cast<unsigned char>(text[i - 1]);
        if (std::isalnum(c) != 0 || c == '_') {
            break;
        }
        --i;
    }
    const std::size_t digits_end = i;
    while (i > 0 && std::isdigit(static_cast<unsigned char>(text[i - 1])) != 0) {
        --i;
    }
    if (i == digits_end || i < 2) {
        return false;
    }
    const char sep = text[i - 1];
    if (sep != '.' && sep != ',') {
        return false;
    }
    return std::isdigit(static_cast<unsigned char>(text[i - 2])) != 0;
}

bool is_closing_quote_or_bracket(std::string_view text, std::size_t pos, std::size_t& matched_len) {
    static constexpr std::array<std::string_view, 7> kClosers = {
        "\"", "'", ")", "]", "\xe2\x80\x9d", "\xe2\x80\x99", "\xc2\xbb"
    };
    for (const auto closer : kClosers) {
        if (pos + closer.size() <= text.size() &&
            text.compare(pos, closer.size(), closer) == 0) {
            matched_len = closer.size();
            return true;
        }
    }
    return false;
}

// Detects sentence boundary ending at `i` (where text[i] is '.', '!', '?', or
// start of UTF-8 ellipsis "\xe2\x80\xa6"). Returns boundary byte index after
// any directly attached closers, or std::string::npos if not a real boundary.
std::size_t check_sentence_boundary(
    std::string_view text,
    std::size_t sentence_start,
    std::size_t i,
    bool allow_end_of_string) {
    std::size_t punct_len = 0;
    if (text[i] == '.' || text[i] == '!' || text[i] == '?') {
        punct_len = 1;
        // Handle multi-dot ellipsis "..."
        if (text[i] == '.') {
            while (i + punct_len < text.size() && text[i + punct_len] == '.') {
                ++punct_len;
            }
        }
    } else if (i + 3 <= text.size() &&
               text.compare(i, 3, "\xe2\x80\xa6") == 0) {
        punct_len = 3;
    } else {
        return std::string::npos;
    }

    // Inner punctuation: decimal/domain/email (e.g. "3.14", "www.kyutai.org", "4 p.m.").
    if (punct_len == 1 && text[i] == '.' && i + 1 < text.size()) {
        const unsigned char next = static_cast<unsigned char>(text[i + 1]);
        if (std::isalnum(next) != 0) {
            return std::string::npos;
        }
    }

    std::size_t boundary = i + punct_len;
    while (boundary < text.size()) {
        std::size_t closer_len = 0;
        if (is_closing_quote_or_bracket(text, boundary, closer_len)) {
            boundary += closer_len;
        } else {
            break;
        }
    }

    if (boundary < text.size()) {
        if (std::isspace(static_cast<unsigned char>(text[boundary])) == 0) {
            return std::string::npos;
        }
    } else if (!allow_end_of_string) {
        return std::string::npos;
    }

    const std::string candidate =
        trim_ascii_whitespace(text.substr(sentence_start, boundary - sentence_start));
    const std::size_t word_start = candidate.find_last_of(" \t\r\n");
    const std::string_view last_word =
        word_start == std::string::npos
            ? std::string_view(candidate)
            : std::string_view(candidate).substr(word_start + 1);
    if (is_sentence_abbreviation(last_word)) {
        return std::string::npos;
    }

    return boundary;
}

// ============================================================================
// HuggingFace tokenizer.json (Unigram & BPE) implementation
// ============================================================================

struct HfTokenizer {
    enum class ModelKind {
        Unigram,
        BPE,
    };

    struct ReplaceRule {
        std::string pattern;
        std::string content;
    };

    ModelKind kind = ModelKind::Unigram;
    std::vector<std::string> id_to_piece;
    std::vector<double> unigram_scores;
    std::unordered_map<std::string, int> piece_to_id;
    std::unordered_map<std::string, int> bpe_merge_rank;
    std::vector<ReplaceRule> normalizer_replacements;
    std::string metaspace_replacement = std::string(kMetaspace);
    bool use_metaspace = true;
    bool prepend_metaspace = true;
    int unk_id = 0;
    std::size_t max_piece_len = 1;
    std::array<int, 256> byte_fallback_ids{};

    HfTokenizer() {
        byte_fallback_ids.fill(-1);
    }

    void parse_normalizer(const yyjson_val* node) {
        if (!yyjson_is_obj(node)) {
            return;
        }
        const auto* type_val = yyjson_obj_get(node, "type");
        if (!yyjson_is_str(type_val)) {
            return;
        }
        const std::string_view type(yyjson_get_str(type_val));
        if (type == "Sequence") {
            const auto* list = yyjson_obj_get(node, "normalizers");
            if (yyjson_is_arr(list)) {
                yyjson_arr_iter it;
                yyjson_arr_iter_init(list, &it);
                yyjson_val* item = nullptr;
                while ((item = yyjson_arr_iter_next(&it)) != nullptr) {
                    parse_normalizer(item);
                }
            }
        } else if (type == "Replace") {
            const auto* pattern_obj = yyjson_obj_get(node, "pattern");
            const auto* content_val = yyjson_obj_get(node, "content");
            if (yyjson_is_obj(pattern_obj) && yyjson_is_str(content_val)) {
                const auto* str_pat = yyjson_obj_get(pattern_obj, "String");
                if (yyjson_is_str(str_pat)) {
                    normalizer_replacements.push_back(
                        {yyjson_get_str(str_pat), yyjson_get_str(content_val)});
                }
            }
        } else if (type == "Prepend") {
            const auto* prepend_val = yyjson_obj_get(node, "prepend");
            if (yyjson_is_str(prepend_val) &&
                std::string_view(yyjson_get_str(prepend_val)) == kMetaspace) {
                prepend_metaspace = true;
            }
        }
    }

    void parse_pre_tokenizer(const yyjson_val* node) {
        if (!yyjson_is_obj(node)) {
            return;
        }
        const auto* type_val = yyjson_obj_get(node, "type");
        if (!yyjson_is_str(type_val)) {
            return;
        }
        const std::string_view type(yyjson_get_str(type_val));
        if (type == "Sequence") {
            const auto* list = yyjson_obj_get(node, "pretokenizers");
            if (yyjson_is_arr(list)) {
                yyjson_arr_iter it;
                yyjson_arr_iter_init(list, &it);
                yyjson_val* item = nullptr;
                while ((item = yyjson_arr_iter_next(&it)) != nullptr) {
                    parse_pre_tokenizer(item);
                }
            }
        } else if (type == "Metaspace") {
            use_metaspace = true;
            const auto* rep = yyjson_obj_get(node, "replacement");
            if (yyjson_is_str(rep)) {
                metaspace_replacement = yyjson_get_str(rep);
            }
            const auto* prepend_scheme = yyjson_obj_get(node, "prepend_scheme");
            if (yyjson_is_str(prepend_scheme)) {
                const std::string_view scheme(yyjson_get_str(prepend_scheme));
                prepend_metaspace = (scheme != "never");
            } else {
                const auto* add_prefix = yyjson_obj_get(node, "add_prefix_space");
                if (yyjson_is_bool(add_prefix)) {
                    prepend_metaspace = yyjson_get_bool(add_prefix);
                }
            }
        } else if (type == "ByteLevel") {
            use_metaspace = false;
            prepend_metaspace = false;
        }
    }

    void index_byte_fallback(const std::string& piece, int id) {
        if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' &&
            piece[2] == 'x' && piece[5] == '>') {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
                if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
                return -1;
            };
            const int hi = hex(piece[3]);
            const int lo = hex(piece[4]);
            if (hi >= 0 && lo >= 0) {
                byte_fallback_ids[static_cast<std::size_t>((hi << 4) | lo)] = id;
            }
        }
    }

    void load_from_json(const std::string& json_bytes) {
        std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(
            yyjson_read(json_bytes.data(), json_bytes.size(), YYJSON_READ_NOFLAG),
            &yyjson_doc_free);
        if (!doc) {
            throw std::runtime_error("tokenizer.json contains invalid JSON.");
        }
        const auto* root = yyjson_doc_get_root(doc.get());
        if (!yyjson_is_obj(root)) {
            throw std::runtime_error("tokenizer.json root must be a JSON object.");
        }

        parse_normalizer(yyjson_obj_get(root, "normalizer"));
        parse_pre_tokenizer(yyjson_obj_get(root, "pre_tokenizer"));

        const auto* model = yyjson_obj_get(root, "model");
        if (!yyjson_is_obj(model)) {
            throw std::runtime_error("tokenizer.json is missing its model section.");
        }
        const auto* model_type_val = yyjson_obj_get(model, "type");
        if (!yyjson_is_str(model_type_val)) {
            throw std::runtime_error("tokenizer.json model is missing its type.");
        }
        const std::string_view model_type(yyjson_get_str(model_type_val));

        if (model_type == "Unigram") {
            kind = ModelKind::Unigram;
            const auto* unk_val = yyjson_obj_get(model, "unk_id");
            if (yyjson_is_int(unk_val)) {
                unk_id = static_cast<int>(yyjson_get_int(unk_val));
            }
            const auto* vocab = yyjson_obj_get(model, "vocab");
            if (!yyjson_is_arr(vocab) || yyjson_arr_size(vocab) == 0) {
                throw std::runtime_error("Unigram tokenizer.json has an empty vocab.");
            }
            const std::size_t n = yyjson_arr_size(vocab);
            id_to_piece.reserve(n);
            unigram_scores.reserve(n);
            piece_to_id.reserve(n);

            yyjson_arr_iter it;
            yyjson_arr_iter_init(vocab, &it);
            yyjson_val* entry = nullptr;
            int id = 0;
            while ((entry = yyjson_arr_iter_next(&it)) != nullptr) {
                if (!yyjson_is_arr(entry) || yyjson_arr_size(entry) != 2) {
                    throw std::runtime_error("Invalid Unigram vocab entry in tokenizer.json.");
                }
                const auto* piece_val = yyjson_arr_get(entry, 0);
                const auto* score_val = yyjson_arr_get(entry, 1);
                if (!yyjson_is_str(piece_val) || !yyjson_is_num(score_val)) {
                    throw std::runtime_error("Malformed Unigram piece/score in tokenizer.json.");
                }
                std::string piece(yyjson_get_str(piece_val));
                const double score = yyjson_get_num(score_val);
                max_piece_len = std::max(max_piece_len, piece.size());
                index_byte_fallback(piece, id);
                piece_to_id.emplace(piece, id);
                id_to_piece.push_back(std::move(piece));
                unigram_scores.push_back(score);
                ++id;
            }
        } else if (model_type == "BPE") {
            kind = ModelKind::BPE;
            const auto* vocab = yyjson_obj_get(model, "vocab");
            if (!yyjson_is_obj(vocab) || yyjson_obj_size(vocab) == 0) {
                throw std::runtime_error("BPE tokenizer.json has an empty vocab.");
            }
            std::size_t max_id = 0;
            {
                yyjson_obj_iter it;
                yyjson_obj_iter_init(vocab, &it);
                yyjson_val* key = nullptr;
                while ((key = yyjson_obj_iter_next(&it)) != nullptr) {
                    const auto* val = yyjson_obj_iter_get_val(key);
                    if (!yyjson_is_uint(val)) {
                        throw std::runtime_error("Invalid BPE vocab ID in tokenizer.json.");
                    }
                    max_id = std::max<std::size_t>(max_id, static_cast<std::size_t>(yyjson_get_uint(val)));
                }
            }
            id_to_piece.resize(max_id + 1);
            piece_to_id.reserve(max_id + 1);
            {
                yyjson_obj_iter it;
                yyjson_obj_iter_init(vocab, &it);
                yyjson_val* key = nullptr;
                while ((key = yyjson_obj_iter_next(&it)) != nullptr) {
                    const auto* val = yyjson_obj_iter_get_val(key);
                    std::string piece(yyjson_get_str(key));
                    const int id = static_cast<int>(yyjson_get_uint(val));
                    max_piece_len = std::max(max_piece_len, piece.size());
                    index_byte_fallback(piece, id);
                    id_to_piece[static_cast<std::size_t>(id)] = piece;
                    piece_to_id.emplace(std::move(piece), id);
                }
            }
            const auto* unk_tok = yyjson_obj_get(model, "unk_token");
            if (yyjson_is_str(unk_tok)) {
                const auto it = piece_to_id.find(yyjson_get_str(unk_tok));
                if (it != piece_to_id.end()) {
                    unk_id = it->second;
                }
            }
            const auto* merges = yyjson_obj_get(model, "merges");
            if (yyjson_is_arr(merges)) {
                yyjson_arr_iter it;
                yyjson_arr_iter_init(merges, &it);
                yyjson_val* item = nullptr;
                int rank = 0;
                while ((item = yyjson_arr_iter_next(&it)) != nullptr) {
                    if (yyjson_is_str(item)) {
                        bpe_merge_rank.emplace(yyjson_get_str(item), rank++);
                    } else if (yyjson_is_arr(item) && yyjson_arr_size(item) == 2) {
                        const auto* a = yyjson_arr_get(item, 0);
                        const auto* b = yyjson_arr_get(item, 1);
                        if (yyjson_is_str(a) && yyjson_is_str(b)) {
                            bpe_merge_rank.emplace(
                                std::string(yyjson_get_str(a)) + " " + yyjson_get_str(b),
                                rank++);
                        }
                    }
                }
            }
        } else {
            throw std::runtime_error(
                "Unsupported tokenizer.json model type: " + std::string(model_type));
        }

        const auto* added = yyjson_obj_get(root, "added_tokens");
        if (yyjson_is_arr(added)) {
            yyjson_arr_iter it;
            yyjson_arr_iter_init(added, &it);
            yyjson_val* item = nullptr;
            while ((item = yyjson_arr_iter_next(&it)) != nullptr) {
                const auto* id_val = yyjson_obj_get(item, "id");
                const auto* content_val = yyjson_obj_get(item, "content");
                if (yyjson_is_uint(id_val) && yyjson_is_str(content_val)) {
                    const std::size_t id = static_cast<std::size_t>(yyjson_get_uint(id_val));
                    const std::string content(yyjson_get_str(content_val));
                    if (id >= id_to_piece.size()) {
                        id_to_piece.resize(id + 1);
                    }
                    if (id_to_piece[id].empty()) {
                        id_to_piece[id] = content;
                    }
                    piece_to_id.emplace(content, static_cast<int>(id));
                }
            }
        }
    }

    std::string prepare_input(const std::string& raw) const {
        std::string text = raw;
        for (const auto& rule : normalizer_replacements) {
            replace_all_in_place(text, rule.pattern, rule.content);
        }
        if (use_metaspace && !text.empty()) {
            replace_all_in_place(text, " ", metaspace_replacement);
            if (prepend_metaspace &&
                text.compare(0, metaspace_replacement.size(), metaspace_replacement) != 0) {
                text.insert(0, metaspace_replacement);
            }
        }
        return text;
    }

    std::vector<int> encode_unigram(const std::string& text) const {
        const std::size_t n = text.size();
        if (n == 0) {
            return {};
        }

        // Collect valid UTF-8 codepoint boundary offsets.
        std::vector<std::size_t> boundaries;
        boundaries.reserve(n + 1);
        for (std::size_t pos = 0; pos < n;) {
            boundaries.push_back(pos);
            pos += utf8_char_length(text, pos);
        }
        boundaries.push_back(n);

        const double kNegInf = -std::numeric_limits<double>::infinity();
        const double kUnkPenalty = -100.0;
        std::vector<double> best_score(n + 1, kNegInf);
        std::vector<int> best_token(n + 1, -1);
        std::vector<std::size_t> best_prev(n + 1, 0);
        best_score[0] = 0.0;

        for (std::size_t bi = 0; bi + 1 < boundaries.size(); ++bi) {
            const std::size_t start = boundaries[bi];
            if (best_score[start] == kNegInf) {
                continue;
            }
            bool matched_any = false;
            const std::size_t max_end = std::min(n, start + max_piece_len);
            for (std::size_t bj = bi + 1; bj < boundaries.size(); ++bj) {
                const std::size_t end = boundaries[bj];
                if (end > max_end) {
                    break;
                }
                const std::string candidate = text.substr(start, end - start);
                const auto it = piece_to_id.find(candidate);
                if (it != piece_to_id.end()) {
                    const int tid = it->second;
                    const double score =
                        best_score[start] + unigram_scores[static_cast<std::size_t>(tid)];
                    if (score > best_score[end]) {
                        best_score[end] = score;
                        best_token[end] = tid;
                        best_prev[end] = start;
                    }
                    matched_any = true;
                }
            }
            if (!matched_any) {
                const std::size_t end = boundaries[bi + 1];
                const double score = best_score[start] + kUnkPenalty;
                if (score > best_score[end]) {
                    best_score[end] = score;
                    best_token[end] = -2; // sentinel for byte-fallback / unk
                    best_prev[end] = start;
                }
            }
        }

        std::vector<std::pair<int, std::pair<std::size_t, std::size_t>>> rev;
        std::size_t cursor = n;
        while (cursor > 0) {
            const std::size_t prev = best_prev[cursor];
            rev.push_back({best_token[cursor], {prev, cursor}});
            cursor = prev;
        }
        std::reverse(rev.begin(), rev.end());

        std::vector<int> ids;
        ids.reserve(rev.size());
        for (const auto& [tid, range] : rev) {
            if (tid >= 0) {
                ids.push_back(tid);
            } else {
                // Use byte fallback tokens if available, otherwise unk_id.
                bool all_bytes_supported = true;
                for (std::size_t k = range.first; k < range.second; ++k) {
                    if (byte_fallback_ids[static_cast<unsigned char>(text[k])] < 0) {
                        all_bytes_supported = false;
                        break;
                    }
                }
                if (all_bytes_supported) {
                    for (std::size_t k = range.first; k < range.second; ++k) {
                        ids.push_back(byte_fallback_ids[static_cast<unsigned char>(text[k])]);
                    }
                } else {
                    if (ids.empty() || ids.back() != unk_id) {
                        ids.push_back(unk_id);
                    }
                }
            }
        }
        return ids;
    }

    std::vector<int> encode_bpe(const std::string& text) const {
        if (text.empty()) {
            return {};
        }
        std::vector<std::string> symbols;
        for (std::size_t pos = 0; pos < text.size();) {
            const std::size_t len = utf8_char_length(text, pos);
            symbols.push_back(text.substr(pos, len));
            pos += len;
        }

        while (symbols.size() >= 2) {
            int best_rank = std::numeric_limits<int>::max();
            std::size_t best_idx = std::string::npos;
            for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
                const auto it = bpe_merge_rank.find(symbols[i] + " " + symbols[i + 1]);
                if (it != bpe_merge_rank.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) {
                break;
            }
            symbols[best_idx] += symbols[best_idx + 1];
            symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
        }

        std::vector<int> ids;
        ids.reserve(symbols.size());
        for (const auto& sym : symbols) {
            const auto it = piece_to_id.find(sym);
            if (it != piece_to_id.end()) {
                ids.push_back(it->second);
            } else {
                bool pushed = false;
                for (unsigned char b : sym) {
                    if (byte_fallback_ids[b] >= 0) {
                        ids.push_back(byte_fallback_ids[b]);
                        pushed = true;
                    }
                }
                if (!pushed) {
                    ids.push_back(unk_id);
                }
            }
        }
        return ids;
    }

    std::vector<int> encode(const std::string& raw) const {
        const std::string prepared = prepare_input(raw);
        if (kind == ModelKind::Unigram) {
            return encode_unigram(prepared);
        }
        return encode_bpe(prepared);
    }

    std::string decode(std::span<const int> ids) const {
        std::string out;
        for (const int id : ids) {
            if (id < 0 || static_cast<std::size_t>(id) >= id_to_piece.size()) {
                continue;
            }
            const std::string& piece = id_to_piece[static_cast<std::size_t>(id)];
            if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' &&
                piece[2] == 'x' && piece[5] == '>') {
                const int val = std::stoi(piece.substr(3, 2), nullptr, 16);
                out.push_back(static_cast<char>(val));
            } else {
                out += piece;
            }
        }
        if (use_metaspace && !metaspace_replacement.empty()) {
            replace_all_in_place(out, metaspace_replacement, " ");
            if (prepend_metaspace && !out.empty() && out.front() == ' ') {
                out.erase(out.begin());
            }
        }
        return out;
    }
};

} // namespace

// ============================================================================
// Unified Tokenizer wrapper
// ============================================================================

struct Tokenizer::impl {
    bool loaded = false;
    bool is_hf_json = false;
    sentencepiece::SentencePieceProcessor spm;
    HfTokenizer hf;
};

Tokenizer::Tokenizer() : impl_(std::make_unique<impl>()) {}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

void Tokenizer::load_from_memory(std::span<const std::uint8_t> bytes) {
    impl_->loaded = false;
    impl_->is_hf_json = false;
    if (bytes.empty()) {
        throw std::runtime_error("Tokenizer buffer is empty.");
    }
    std::string contents(
        reinterpret_cast<const char*>(bytes.data()),
        bytes.size());

    const std::size_t first_non_ws = contents.find_first_not_of(" \t\r\n");
    const bool looks_like_json =
        first_non_ws != std::string::npos && contents[first_non_ws] == '{';

    if (looks_like_json) {
        HfTokenizer parsed;
        parsed.load_from_json(contents);
        impl_->hf = std::move(parsed);
        impl_->is_hf_json = true;
        impl_->loaded = true;
        return;
    }

    if (!impl_->spm.LoadFromSerializedProto(contents).ok()) {
        throw std::runtime_error("Could not load SentencePiece tokenizer from memory buffer.");
    }
    impl_->is_hf_json = false;
    impl_->loaded = true;
}

void Tokenizer::load(const std::filesystem::path& path) {
    impl_->loaded = false;
    impl_->is_hf_json = false;
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Could not open tokenizer file: " + path.string());
    }
    std::string contents(
        (std::istreambuf_iterator<char>(input)),
        std::istreambuf_iterator<char>());
    if (contents.empty()) {
        throw std::runtime_error("Tokenizer file is empty: " + path.string());
    }

    const std::size_t first_non_ws = contents.find_first_not_of(" \t\r\n");
    const bool looks_like_json =
        first_non_ws != std::string::npos && contents[first_non_ws] == '{';

    if (looks_like_json || path.extension() == ".json") {
        HfTokenizer parsed;
        parsed.load_from_json(contents);
        impl_->hf = std::move(parsed);
        impl_->is_hf_json = true;
        impl_->loaded = true;
        return;
    }

    if (!impl_->spm.Load(path.string()).ok()) {
        throw std::runtime_error("Could not load SentencePiece tokenizer: " + path.string());
    }
    impl_->is_hf_json = false;
    impl_->loaded = true;
}

bool Tokenizer::is_loaded() const noexcept {
    return impl_ != nullptr && impl_->loaded;
}

int Tokenizer::vocab_size() const noexcept {
    if (!is_loaded()) {
        return 0;
    }
    if (impl_->is_hf_json) {
        return static_cast<int>(impl_->hf.id_to_piece.size());
    }
    return impl_->spm.GetPieceSize();
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    if (!is_loaded()) {
        throw std::logic_error("Tokenizer is not loaded.");
    }
    if (impl_->is_hf_json) {
        return impl_->hf.encode(text);
    }
    std::vector<int> ids;
    if (!impl_->spm.Encode(text, &ids).ok()) {
        throw std::runtime_error("SentencePiece failed to encode text.");
    }
    return ids;
}

std::string Tokenizer::decode(std::span<const int> ids) const {
    if (!is_loaded()) {
        throw std::logic_error("Tokenizer is not loaded.");
    }
    if (impl_->is_hf_json) {
        return impl_->hf.decode(ids);
    }
    std::vector<int> id_vec(ids.begin(), ids.end());
    std::string out;
    if (!impl_->spm.Decode(id_vec, &out).ok()) {
        throw std::runtime_error("SentencePiece failed to decode tokens.");
    }
    return out;
}

// ============================================================================
// Multilingual text normalization & upstream-accurate chunking
// ============================================================================

std::vector<std::pair<std::string, std::string>> default_replace_characters_for_language(
    std::string_view language) {
    const std::string lower = to_lower_ascii(language);
    if (lower.empty() || lower == "en" || lower == "english" ||
        lower == "english_2026-10" || lower == "english_2026-09_24l") {
        return {
            {"\xe2\x80\x99", "'"},
            {"\xe2\x80\x98", "'"},
        };
    }
    if (lower == "english_2m_2026-10" || lower == "english_2m_refl_2026-10" ||
        lower == "en_2m" || lower == "2m" ||
        lower == "english_7m_2026-10" || lower == "english_7m_refl_2026-10" ||
        lower == "en_7m" || lower == "7m" ||
        lower == "english_18m_2026-10" || lower == "english_18m_refl_2026-10" ||
        lower == "en_18m" || lower == "18m") {
        return {
            {"\xe2\x80\x93", ","},
            {"\xe2\x80\x94", ","},
            {"\xe2\x80\x99", "'"},
            {"\xe2\x80\x98", "'"},
        };
    }
    if (lower == "de" || lower == "german" || lower == "german_24l") {
        return {
            {"\"", ""},
            {"\xe2\x80\x9c", ""},
            {"\xe2\x80\x9d", ""},
            {"\xe2\x80\x9e", ""},
            {"\xc2\xab", ""},
            {"\xc2\xbb", ""},
            {"\xe2\x80\x99", "'"},
            {"\xe2\x80\x98", "'"},
            {"(", ""},
            {")", ""},
            {"[", ""},
            {"]", ""},
            {"\xe2\x80\x93", ","},
            {"\xe2\x80\x94", ","},
        };
    }
    if (lower == "fr" || lower == "french" || lower == "french_24l") {
        return {
            {"\"", ""},
            {"\xe2\x80\x9c", ""},
            {"\xe2\x80\x9d", ""},
            {"\xe2\x80\x9e", ""},
            {"\xc2\xab", ""},
            {"\xc2\xbb", ""},
            {"\xe2\x80\x99", "'"},
            {"\xe2\x80\x98", "'"},
            {":", ","},
            {"(", ""},
            {")", ""},
            {"[", ""},
            {"]", ""},
            {"\xe2\x80\x93", ","},
        };
    }
    if (lower == "es" || lower == "spanish" || lower == "spanish_24l") {
        return {
            {"\"", ""},
            {"\xe2\x80\x9c", ""},
            {"\xe2\x80\x9d", ""},
            {"\xe2\x80\x9e", ""},
            {"\xc2\xab", ""},
            {"\xc2\xbb", ""},
            {"\xe2\x80\x99", "'"},
            {"\xe2\x80\x98", "'"},
            {"(", ""},
            {")", ""},
            {"[", ""},
            {"]", ""},
            {"\xc2\xa1", ""},
            {"\xc2\xbf", ""},
            {"\xe2\x80\x93", ","},
        };
    }
    if (lower == "it" || lower == "italian" || lower == "italian_24l" ||
        lower == "pt" || lower == "portuguese" || lower == "portuguese_24l" ||
        lower == "nl" || lower == "dutch" || lower == "dutch_24l") {
        return {
            {"\"", ""},
            {"\xe2\x80\x9c", ""},
            {"\xe2\x80\x9d", ""},
            {"\xe2\x80\x9e", ""},
            {"\xc2\xab", ""},
            {"\xc2\xbb", ""},
            {"\xe2\x80\x99", "'"},
            {"\xe2\x80\x98", "'"},
            {"(", ""},
            {")", ""},
            {"[", ""},
            {"]", ""},
            {"\xe2\x80\x93", ","},
        };
    }
    return {
        {"\xe2\x80\x99", "'"},
        {"\xe2\x80\x98", "'"},
    };
}

bool default_remove_semicolons_for_language(std::string_view language) {
    const std::string lower = to_lower_ascii(language);
    return lower == "de" || lower == "german" || lower == "german_24l" ||
           lower == "fr" || lower == "french" || lower == "french_24l";
}

std::string normalize_text(
    std::string text,
    bool remove_semicolons,
    bool append_terminal_punctuation,
    bool capitalize_first_letter,
    bool pad_with_spaces_for_short_inputs,
    const std::vector<std::pair<std::string, std::string>>& replace_characters) {
    if (!replace_characters.empty()) {
        for (const auto& [from, to] : replace_characters) {
            replace_all_in_place(text, from, to);
        }
    } else {
        replace_all_in_place(text, "\xe2\x80\x99", "'");
        replace_all_in_place(text, "\xe2\x80\x98", "'");
    }

    std::string normalized;
    normalized.reserve(text.size());
    bool previous_space = true;
    for (unsigned char character : text) {
        if (std::isspace(character) != 0) {
            if (!previous_space) {
                normalized.push_back(' ');
            }
            previous_space = true;
        } else {
            normalized.push_back(static_cast<char>(character));
            previous_space = false;
        }
    }
    if (!normalized.empty() && normalized.back() == ' ') {
        normalized.pop_back();
    }

    // Match upstream cleanup after deleting quotes:
    // '"Hi?", she said' -> 'Hi?, she said' -> 'Hi? she said'.
    if (!replace_characters.empty()) {
        std::string cleaned;
        cleaned.reserve(normalized.size());
        for (std::size_t i = 0; i < normalized.size();) {
            std::size_t term_len = 0;
            if (normalized[i] == '.' || normalized[i] == '!' || normalized[i] == '?') {
                term_len = 1;
            } else if (i + 3 <= normalized.size() &&
                       normalized.compare(i, 3, "\xe2\x80\xa6") == 0) {
                term_len = 3;
            }
            if (term_len > 0) {
                cleaned.append(normalized, i, term_len);
                std::size_t j = i + term_len;
                while (j < normalized.size() && normalized[j] == ' ') {
                    ++j;
                }
                if (j < normalized.size() &&
                    (normalized[j] == ',' || normalized[j] == ';' || normalized[j] == ':')) {
                    i = j + 1;
                    continue;
                }
                i += term_len;
            } else {
                cleaned.push_back(normalized[i]);
                ++i;
            }
        }
        normalized = trim_ascii_whitespace(cleaned);
    }

    if (normalized.empty()) {
        throw std::invalid_argument("Text prompt cannot be empty.");
    }
    if (remove_semicolons) {
        std::replace(normalized.begin(), normalized.end(), ';', ',');
    }

    if (capitalize_first_letter) {
        static constexpr std::array<std::string_view, 7> kOpeners = {
            "\"", "'", "(", "[", "\xe2\x80\x9c", "\xe2\x80\x98", "\xc2\xab"
        };
        std::size_t position = 0;
        bool advanced = true;
        while (advanced) {
            advanced = false;
            for (const auto opener : kOpeners) {
                if (position + opener.size() <= normalized.size() &&
                    normalized.compare(position, opener.size(), opener) == 0) {
                    position += opener.size();
                    advanced = true;
                    break;
                }
            }
        }
        if (position < normalized.size()) {
            const unsigned char ch = static_cast<unsigned char>(normalized[position]);
            if (ch < 0x80U) {
                normalized[position] = static_cast<char>(std::toupper(ch));
            } else if (ch == 0xC3U && position + 1 < normalized.size()) {
                // UTF-8 Latin-1 Supplement lowercase letters U+00E0..U+00FE
                // (excluding U+00F7 '÷') map to uppercase U+00C0..U+00DE by
                // subtracting 0x20 from the trailing byte (ä->Ä, ö->Ö, ü->Ü, é->É, etc.).
                const unsigned char b1 = static_cast<unsigned char>(normalized[position + 1]);
                if (b1 >= 0xA0U && b1 <= 0xBEU && b1 != 0xB7U) {
                    normalized[position + 1] = static_cast<char>(b1 - 0x20U);
                }
            }
        }
    }

    if (append_terminal_punctuation) {
        static constexpr std::array<std::string_view, 7> kClosers = {
            "\"", "'", ")", "]", "\xe2\x80\x9d", "\xe2\x80\x99", "\xc2\xbb"
        };
        std::size_t core_end = normalized.size();
        bool removed = true;
        while (removed && core_end > 0) {
            removed = false;
            if (normalized[core_end - 1] == ' ') {
                --core_end;
                removed = true;
                continue;
            }
            for (const auto closer : kClosers) {
                if (core_end >= closer.size() &&
                    normalized.compare(core_end - closer.size(), closer.size(), closer) == 0) {
                    core_end -= closer.size();
                    removed = true;
                    break;
                }
            }
        }
        const std::string core = normalized.substr(0, core_end);
        const bool terminal =
            core.ends_with(".") || core.ends_with("!") || core.ends_with("?") ||
            core.ends_with("\xe2\x80\xa6");
        if (!core.empty() && !terminal) {
            static constexpr std::array<std::string_view, 6> kWeakPunctuation = {
                ",", ";", ":", "-", "\xe2\x80\x93", "\xe2\x80\x94"
            };
            std::size_t punctuation_end = core.size();
            bool removed_weak = true;
            while (removed_weak && punctuation_end > 0) {
                removed_weak = false;
                if (core[punctuation_end - 1] == ' ') {
                    --punctuation_end;
                    removed_weak = true;
                    continue;
                }
                for (const auto punctuation : kWeakPunctuation) {
                    if (punctuation_end >= punctuation.size() &&
                        core.compare(
                            punctuation_end - punctuation.size(),
                            punctuation.size(),
                            punctuation) == 0) {
                        punctuation_end -= punctuation.size();
                        removed_weak = true;
                        break;
                    }
                }
            }
            if (punctuation_end < core.size()) {
                normalized = core.substr(0, punctuation_end) + "." +
                    trim_ascii_whitespace(normalized.substr(core_end));
            } else {
                normalized.push_back('.');
            }
        }
    }

    if (pad_with_spaces_for_short_inputs) {
        std::istringstream words(normalized);
        std::size_t word_count = 0;
        std::string word;
        while (words >> word) {
            ++word_count;
        }
        if (word_count < 5) {
            normalized.insert(0, 8, ' ');
        }
    }
    return normalized;
}

std::vector<std::string> split_text(
    const Tokenizer& tokenizer,
    const std::string& text,
    std::size_t max_tokens) {
    const auto token_count = [&tokenizer](const std::string& value) {
        return tokenizer.encode(value).size();
    };

    const auto append_clause_pieces =
        [](const std::string& text_part,
           std::vector<std::string>& output) {
            std::size_t start = 0;
            for (std::size_t i = 0; i < text_part.size(); ++i) {
                const char c = text_part[i];
                if (c != ',' && c != ';' && c != ':') {
                    continue;
                }
                // Skip inner commas in numbers like "1,000" or decimal commas "3,14".
                if (c == ',' && i + 1 < text_part.size() &&
                    std::isalnum(static_cast<unsigned char>(text_part[i + 1])) != 0) {
                    continue;
                }
                const std::string piece =
                    trim_ascii_whitespace(std::string_view(text_part).substr(start, i - start + 1));
                if (!piece.empty()) {
                    output.push_back(piece);
                }
                start = i + 1;
            }
            const std::string tail =
                trim_ascii_whitespace(std::string_view(text_part).substr(start));
            if (!tail.empty()) {
                output.push_back(tail);
            }
        };

    std::vector<std::string> sentences;
    std::size_t sentence_start = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const std::size_t boundary =
            check_sentence_boundary(text, sentence_start, i, true);
        if (boundary == std::string::npos) {
            continue;
        }
        const std::string candidate =
            trim_ascii_whitespace(std::string_view(text).substr(sentence_start, boundary - sentence_start));
        if (!candidate.empty()) {
            sentences.push_back(candidate);
        }
        sentence_start = boundary;
        while (sentence_start < text.size() &&
               std::isspace(static_cast<unsigned char>(text[sentence_start])) != 0) {
            ++sentence_start;
        }
        i = sentence_start == 0 ? 0 : sentence_start - 1;
    }
    const std::string final_sentence =
        trim_ascii_whitespace(std::string_view(text).substr(sentence_start));
    if (!final_sentence.empty()) {
        sentences.push_back(final_sentence);
    }
    if (sentences.empty()) {
        sentences.push_back(text);
    }

    // Safe fallback for arbitrarily long punctuation-free run-on text: split on
    // whitespace boundaries ONLY when a single clause exceeds max(max_tokens, 64)
    // so short-sentence chunking parity (e.g. max_tokens=4) is 100% preserved
    // while infinitely long unpunctuated inputs never overflow Flow LM context.
    const std::size_t hard_clause_limit = std::max<std::size_t>(max_tokens, 64U);
    const auto append_word_bounded_pieces =
        [&](const std::string& segment, std::vector<std::string>& out) {
            if (token_count(segment) <= hard_clause_limit) {
                out.push_back(segment);
                return;
            }
            std::istringstream words(segment);
            std::string word;
            std::string cur;
            while (words >> word) {
                const std::string cand = cur.empty() ? word : (cur + " " + word);
                if (!cur.empty() && token_count(cand) > max_tokens) {
                    out.push_back(std::move(cur));
                    cur = word;
                } else {
                    cur = cand;
                }
            }
            if (!cur.empty()) {
                out.push_back(std::move(cur));
            }
        };

    std::vector<std::string> refined_segments;
    for (const auto& sentence : sentences) {
        if (token_count(sentence) <= max_tokens) {
            refined_segments.push_back(sentence);
            continue;
        }
        std::vector<std::string> subsegments;
        append_clause_pieces(sentence, subsegments);
        if (subsegments.size() <= 1) {
            append_word_bounded_pieces(sentence, refined_segments);
            continue;
        }
        for (const auto& sub : subsegments) {
            append_word_bounded_pieces(sub, refined_segments);
        }
    }

    // Never end a chunk on a decimal number (matches upstream text_chunking.py).
    std::vector<std::string> glued_segments;
    for (const auto& segment : refined_segments) {
        if (!glued_segments.empty() && ends_with_decimal_number(glued_segments.back())) {
            glued_segments.back() =
                trim_ascii_whitespace(glued_segments.back()) + " " + trim_ascii_whitespace(segment);
        } else {
            glued_segments.push_back(segment);
        }
    }

    std::vector<std::string> chunks;
    std::string current;
    for (const auto& segment : glued_segments) {
        const std::string candidate =
            current.empty() ? segment : current + " " + segment;
        if (!current.empty() && token_count(candidate) > max_tokens) {
            chunks.push_back(std::move(current));
            current = segment;
        } else {
            current = candidate;
        }
    }
    if (!current.empty()) {
        chunks.push_back(std::move(current));
    }
    return chunks;
}

std::vector<std::string> extract_streaming_segments(
    std::string& pending_text,
    const Tokenizer& tokenizer,
    std::size_t max_tokens,
    bool flushed) {
    if (pending_text.empty()) {
        return {};
    }

    if (flushed) {
        const std::string remaining = trim_ascii_whitespace(pending_text);
        pending_text.clear();
        if (remaining.empty()) {
            return {};
        }
        return split_text(tokenizer, remaining, max_tokens);
    }

    // Incremental mode (not flushed): extract every complete sentence that is
    // unambiguously terminated by whitespace (so we never prematurely split
    // "3." before "14" arrives, or "Dr." before "Miller" arrives).
    std::vector<std::string> ready;
    std::size_t cursor = 0;
    std::size_t consumed_until = 0;

    while (cursor < pending_text.size()) {
        while (cursor < pending_text.size() &&
               std::isspace(static_cast<unsigned char>(pending_text[cursor])) != 0) {
            ++cursor;
        }
        if (cursor >= pending_text.size()) {
            break;
        }

        std::size_t found_boundary = std::string::npos;
        for (std::size_t i = cursor; i < pending_text.size(); ++i) {
            const std::size_t boundary =
                check_sentence_boundary(pending_text, cursor, i, false);
            if (boundary != std::string::npos) {
                found_boundary = boundary;
                break;
            }
        }
        if (found_boundary == std::string::npos) {
            break;
        }

        const std::string sentence = trim_ascii_whitespace(
            std::string_view(pending_text).substr(cursor, found_boundary - cursor));
        if (!sentence.empty()) {
            // If this sentence ends in a decimal number, keep waiting unless flushed.
            if (ends_with_decimal_number(sentence)) {
                break;
            }
            const auto sub_chunks = split_text(tokenizer, sentence, max_tokens);
            ready.insert(ready.end(), sub_chunks.begin(), sub_chunks.end());
        }
        cursor = found_boundary;
        while (cursor < pending_text.size() &&
               std::isspace(static_cast<unsigned char>(pending_text[cursor])) != 0) {
            ++cursor;
        }
        consumed_until = cursor;
    }

    if (consumed_until > 0) {
        pending_text.erase(0, consumed_until);
    }

    // If no complete sentence ended yet, check if the buffered run-on text
    // already exceeds max_tokens; if so, emit up to the last safe clause or
    // word boundary so streaming latency stays bounded.
    if (ready.empty()) {
        const std::string trimmed = trim_ascii_whitespace(pending_text);
        if (!trimmed.empty() && tokenizer.encode(trimmed).size() > max_tokens) {
            std::size_t split_pos = std::string::npos;
            // Prefer clause punctuation followed by whitespace.
            for (std::size_t i = pending_text.size(); i-- > 0;) {
                const char c = pending_text[i];
                if ((c == ',' || c == ';' || c == ':') &&
                    i + 1 < pending_text.size() &&
                    std::isspace(static_cast<unsigned char>(pending_text[i + 1])) != 0) {
                    const std::string candidate =
                        trim_ascii_whitespace(std::string_view(pending_text).substr(0, i + 1));
                    if (!candidate.empty() &&
                        !ends_with_decimal_number(candidate) &&
                        tokenizer.encode(candidate).size() <= max_tokens) {
                        split_pos = i + 1;
                        break;
                    }
                }
            }
            // Fallback to last whitespace boundary within max_tokens.
            if (split_pos == std::string::npos) {
                for (std::size_t i = pending_text.size(); i-- > 0;) {
                    if (std::isspace(static_cast<unsigned char>(pending_text[i])) != 0) {
                        const std::string candidate =
                            trim_ascii_whitespace(std::string_view(pending_text).substr(0, i));
                        if (!candidate.empty() &&
                            !ends_with_decimal_number(candidate) &&
                            tokenizer.encode(candidate).size() <= max_tokens) {
                            split_pos = i;
                            break;
                        }
                    }
                }
            }
            if (split_pos != std::string::npos) {
                const std::string emit =
                    trim_ascii_whitespace(std::string_view(pending_text).substr(0, split_pos));
                if (!emit.empty()) {
                    ready.push_back(emit);
                }
                while (split_pos < pending_text.size() &&
                       std::isspace(static_cast<unsigned char>(pending_text[split_pos])) != 0) {
                    ++split_pos;
                }
                pending_text.erase(0, split_pos);
            }
        }
    }

    return ready;
}

} // namespace pocket_tts::detail
