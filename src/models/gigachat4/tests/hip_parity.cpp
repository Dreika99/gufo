// Fixed teacher-forced input. Compare every logit before sampling.
#include <iostream>

#include "../forward.hpp"
#include "../hip_runner.hpp"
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
  Stream cpu(*reader);
  HipStream gpu(upload(*reader), 64);
  const int tokens[] = {1,     1153, 11319, 367, 17781, 465,
                        19904, 16,   1716,  465, 296,   2831};
  bool ok = true;
  for (int id : tokens) {
    auto ref = cpu.step(id), actual = gpu.step(id);
    if (ref.size() != 128256 || actual.size() != ref.size())
      return 1;
    double err2 = 0, norm2 = 0, peak = 0;
    for (size_t i = 0; i < ref.size(); i++) {
      double diff = double(actual[i]) - ref[i];
      if (!std::isfinite(diff))
        return 1;
      err2 += diff * diff;
      norm2 += ref[i] * ref[i];
      peak = std::max(peak, std::abs(diff));
    }
    auto top = [](const Vec& v) {
      return std::max_element(v.begin(), v.end()) - v.begin();
    };
    double relative = std::sqrt(err2 / norm2);
    std::cout << id << " " << top(ref) << " " << top(actual) << " " << relative
              << " " << peak << std::endl;
    ok &= top(ref) == top(actual) && relative < 0.001;
  }
  return ok ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
