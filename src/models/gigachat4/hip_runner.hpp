#pragma once
#include <gufo/ext/gguf_reader.hpp>
namespace gufo::models::gigachat4 {
class HipWeights;
std::shared_ptr<HipWeights> upload(const core::GgufReader&);
class HipStream {
  struct Impl;
  std::unique_ptr<Impl> impl;

public:
  HipStream(std::shared_ptr<HipWeights>, unsigned);
  ~HipStream();
  std::vector<float> step(int token, bool logits = true);
};
}  // namespace gufo::models::gigachat4
