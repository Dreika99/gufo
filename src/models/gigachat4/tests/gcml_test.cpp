#include "../gcml.hpp"

#include <iostream>

int main() {
  using namespace gufo;
  using namespace gufo::models::gigachat4;
  std::vector<ext::ScannedToolCall> calls;
  std::vector<std::pair<size_t, size_t>> spans;
  auto parse = [&](std::string_view s) {
    calls.clear();
    spans.clear();
    scan(s, {}, &calls, &spans, false);
  };
  constexpr auto block = R"(<｜GCML｜tool_calls>
<｜GCML｜invoke name="weather">
<｜GCML｜parameter name="city" string="true">Омск</｜GCML｜parameter>
<｜GCML｜parameter name="days" string="false">2</｜GCML｜parameter>
</｜GCML｜invoke>
</｜GCML｜tool_calls>)";
  parse(block);
  if (calls.size() != 1 || !calls[0].valid || !calls[0].complete ||
      calls[0].name != "weather" || calls[0].arguments.size() != 2 ||
      calls[0].arguments[0].value != "Омск" ||
      !calls[0].arguments[0].is_string || calls[0].arguments[1].value != "2" ||
      calls[0].arguments[1].is_string || spans.size() != 1 ||
      spans[0].first != 0 || spans[0].second != std::string_view(block).size())
    return 1;
  parse(std::string_view(block).substr(0, std::string_view(block).size() - 1));
  if (!calls.empty())
    return 2;
  std::string bad(block);
  bad.replace(bad.find(">2<"), 3, ">invalid<");
  parse(bad);
  if (!calls.empty())
    return 3;
  parse("plain text");
  if (!calls.empty())
    return 4;
  std::cout << "GCML scanner passed\n";
}
