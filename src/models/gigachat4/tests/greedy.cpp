#include <chrono>
#include <iostream>

#include "../forward.hpp"
#include "../tokenizer.hpp"
int main(int argc, char** argv) try {
  if (argc < 4)
    return 2;
  std::string err;
  auto reader = gufo::core::GgufReader::OpenFile(argv[1], &err);
  if (!reader)
    throw std::runtime_error(err);
  gufo::models::gigachat4::Tokenizer vocab(*reader);
  gufo::models::gigachat4::Stream stream(*reader);
  auto start = std::chrono::steady_clock::now();
  auto prompt = vocab.chat(argv[3]);
  for (size_t i = 0; i + 1 < prompt.size(); i++)
    stream.step(prompt[i], false);
  int token = prompt.back();
  for (int n = 0; n < std::stoi(argv[2]); n++) {
    auto scores = stream.step(token);
    token = std::max_element(scores.begin(), scores.end()) - scores.begin();
    std::cout << token << " " << vocab.piece(token) << " " << scores[token]
              << " "
              << std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - start)
                     .count()
              << std::endl;
    if (token == 2 || token == 128001)
      break;
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
