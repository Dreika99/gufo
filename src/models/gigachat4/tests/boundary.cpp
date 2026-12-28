// Optional long-running check. Feed real Q8_0 weights past the point where
// every MLA layer must choose a subset of its causal history.
#include <iostream>

#include "../forward.hpp"
#include "../validate.hpp"

int main(int argc, char** argv) try {
  if (argc != 2)
    return 2;
  std::string err;
  auto reader = gufo::core::GgufReader::OpenFile(argv[1], &err);
  if (!reader)
    throw std::runtime_error(err);
  using namespace gufo::models::gigachat4;
  if (!compatible(*reader))
    return 2;
  Stream state(*reader);
  for (int i = 0; i < 2049; i++) {
    auto row = state.step(i == 0 ? 1 : 1716, i >= 2047);
    if (i >= 2047 && (row.size() != 128256 ||
                      !std::all_of(row.begin(), row.end(),
                                   [](float f) { return std::isfinite(f); })))
      return 1;
  }
  // "The capital of France is" after the repeated prefix.
  for (int id : {1153, 11319, 367, 17781})
    state.step(id, false);
  auto out = state.step(465);
  auto best = std::max_element(out.begin(), out.end()) - out.begin();
  std::cout << best << " " << out[best] << std::endl;
  return best == 19904 ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
