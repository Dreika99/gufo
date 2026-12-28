#pragma once
#include <unicode/regex.h>

#include <array>
#include <gufo/ext/gguf_reader.hpp>
#include <stdexcept>

namespace gufo::models::gigachat4 {
using Tokens = std::vector<uint32_t>;
class Tokenizer {
  std::array<std::string, 256> bytes;
  std::unordered_map<std::string, uint32_t> ids;
  std::unordered_map<std::string, int> ranks;
  std::vector<std::string> pieces;
  void chunk(std::string_view text, Tokens& result) const {
    std::vector<std::string> symbols;
    for (unsigned char c : text)
      symbols.push_back(bytes[c]);
    while (symbols.size() > 1) {
      size_t index = 0;
      int best = std::numeric_limits<int>::max();
      for (size_t i = 1; i < symbols.size(); i++) {
        auto it = ranks.find(symbols[i - 1] + " " + symbols[i]);
        if (it != ranks.end() && it->second < best) {
          best = it->second;
          index = i;
        }
      }
      if (!index)
        break;
      symbols[index - 1] += symbols[index];
      symbols.erase(symbols.begin() + index);
    }
    for (auto& s : symbols)
      result.push_back(ids.at(s));
  }

public:
  explicit Tokenizer(const core::GgufReader& r) {
    std::unordered_map<std::string, char> inverse;
    int extra = 256;
    for (int i = 0; i < 256; i++) {
      int c = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174
                  ? i
                  : extra++;
      if (c < 128)
        bytes[i] += char(c);
      else {
        bytes[i] += char(192 | (c >> 6));
        bytes[i] += char(128 | (c & 63));
      }
      inverse.emplace(bytes[i], char(i));
    }
    auto vocab = r.GetMetadataStringArray("tokenizer.ggml.tokens");
    if (vocab.size() != 128256 || vocab[128000] != "<|role_sep|>\n" ||
        vocab[128001] != "<|message_sep|>\n\n")
      throw std::invalid_argument("Invalid GigaChat4 vocabulary");
    for (uint32_t i = 0; i < vocab.size(); i++) {
      auto s = vocab[i];
      ids.emplace(s, i);
      std::string raw;
      if (i >= 128000 || i < 3)
        raw = s;
      else
        while (!s.empty()) {
          size_t n = static_cast<unsigned char>(s[0]) < 128 ? 1 : 2;
          raw += inverse.at(std::string(s.substr(0, n)));
          s.remove_prefix(n);
        }
      pieces.push_back(std::move(raw));
    }
    int rank = 0;
    for (auto m : r.GetMetadataStringArray("tokenizer.ggml.merges"))
      ranks.emplace(m, rank++);
  }
  const std::string& piece(uint32_t id) const { return pieces.at(id); }
  void append(std::string_view s, Tokens& result) const {
    if (s.size() > 1048576)
      throw std::length_error("GigaChat4 reference input too long");
    UErrorCode status = U_ZERO_ERROR;
    auto text = icu::UnicodeString::fromUTF8(
        icu::StringPiece(s.data(), static_cast<int32_t>(s.size())));
    icu::RegexMatcher matcher(
        icu::UnicodeString::fromUTF8(
            R"gc([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)gc"),
        text, 0, status);
    int32_t offset = 0;
    while (matcher.find(status)) {
      if (matcher.start(status) != offset)
        throw std::invalid_argument("Invalid GigaChat4 text");
      offset = matcher.end(status);
      std::string part;
      matcher.group(status).toUTF8String(part);
      if (part.size() > 4096)
        throw std::length_error("GigaChat4 reference piece too long");
      chunk(part, result);
    }
    if (U_FAILURE(status) || offset != text.length())
      throw std::runtime_error("GigaChat4 pretokenization failed");
  }
  Tokens chat(std::string_view user) const {
    Tokens result{1};
    append("user", result);
    result.push_back(128000);
    append(user, result);
    result.push_back(128001);
    append("assistant", result);
    result.insert(result.end(), {128000, 128014, 128015, 127825});
    return result;
  }
};
}  // namespace gufo::models::gigachat4
