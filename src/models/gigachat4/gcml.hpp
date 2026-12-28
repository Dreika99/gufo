#pragma once
#include <gufo/ext/json.hpp>
#include <gufo/ext/text.hpp>

#include "tokenizer.hpp"

namespace gufo::models::gigachat4 {
inline constexpr std::string_view open = "<｜GCML｜tool_calls>";
inline constexpr std::string_view close = "</｜GCML｜tool_calls>";
inline constexpr std::string_view invoke = "<｜GCML｜invoke name=\"";
inline constexpr std::string_view end_call = "</｜GCML｜invoke>";
inline constexpr std::string_view param = "<｜GCML｜parameter name=\"";
inline constexpr std::string_view end_param = "</｜GCML｜parameter>";

inline void scan(std::string_view text, std::span<const std::string_view>,
                 std::vector<ext::ScannedToolCall>* calls,
                 std::vector<std::pair<size_t, size_t>>* spans, bool partial) {
  auto pos = text.find(open);
  if (pos == text.npos)
    return;
  size_t begin = pos;
  pos += open.size();
  auto consume = [&](std::string_view s) {
    if (!text.substr(pos).starts_with(s))
      return false;
    pos += s.size();
    return true;
  };
  auto skip = [&] {
    while (pos < text.size() &&
           std::string_view(" \t\r\n").find(text[pos]) != text.npos)
      ++pos;
  };
  auto name = [&] {
    auto end = text.find('"', pos);
    if (end == text.npos || end == pos)
      return std::string{};
    auto s = std::string(text.substr(pos, end - pos));
    pos = end + 1;
    return s;
  };
  skip();
  while (consume(invoke)) {
    ext::ScannedToolCall call;
    call.name = name();
    if (call.name.empty() || !consume(">"))
      return;
    skip();
    while (consume(param)) {
      ext::ScannedToolArgument arg;
      arg.name = name();
      if (arg.name.empty())
        return;
      if (consume(" string=\"true\">"))
        arg.is_string = true;
      else if (consume(" string=\"false\">"))
        arg.is_string = false;
      else
        return;
      auto end = text.find(end_param, pos);
      if (end == text.npos)
        return;
      arg.value = text.substr(pos, end - pos);
      if (!arg.is_string) {
        try {
          (void)json::parse(arg.value);
        } catch (const std::exception&) {
          return;
        }
      }
      for (auto& prev : call.arguments)
        if (prev.name == arg.name)
          return;
      call.arguments.push_back(std::move(arg));
      pos = end + end_param.size();
      skip();
    }
    call.complete = consume(end_call);
    call.valid = call.complete;
    if (!call.complete && !partial)
      return;
    skip();
    bool last = consume(close);
    if (!last && !partial && !text.substr(pos).starts_with(invoke))
      return;
    calls->push_back(std::move(call));
    spans->emplace_back(begin, pos);
    if (last || !calls->back().complete)
      return;
    begin = pos;
  }
}
inline ext::ToolDialect dialect() {
  using Grammar = sampling::JsonConstraint;
  Grammar::ToolSyntax syntax;
  syntax.open = open;
  syntax.name_prefix = "\n" + std::string(invoke);
  syntax.name_suffix = "\">\n";
  syntax.close = end_call;
  syntax.block_close = "\n" + std::string(close);
  syntax.tagged =
      Grammar::TaggedArguments{.parameter_open = std::string(param),
                               .raw_value_open = "\" string=\"true\">",
                               .typed_value_open = "\" string=\"false\">",
                               .value_close = std::string(end_param),
                               .parameter_separator = "\n"};
  return {.markers = {open},
          .scan_tool_calls = &scan,
          .id = "gigachat4-gcml",
          .syntax = syntax};
}
inline std::string definitions(const std::vector<ext::ChatTool>& tools) {
  std::string result = "namespace functions {\n";
  for (auto& tool : tools) {
    if (!tool.description.empty()) {
      std::istringstream lines(tool.description);
      for (std::string line; std::getline(lines, line);)
        if (!line.empty())
          result += "// " + line + "\n";
    }
    auto schema =
        json::parse(tool.parameters_json.empty() ? "{}" : tool.parameters_json);
    auto props = schema.find("properties");
    result += "type " + tool.name + " = (";
    if (props && props->size()) {
      result += "_: {\n";
      for (auto& [key, spec] : props->members()) {
        bool required = false;
        if (auto fields = schema.find("required"))
          for (auto& field : fields->items())
            if (field.str() == key)
              required = true;
        auto type = spec.member_str("type", "any");
        if (type == "integer")
          type = "number";
        if (type == "array")
          type = "any[]";
        auto desc = spec.member_str("description");
        if (!desc.empty())
          result += "  // " + desc + "\n";
        result += "  " + key + (required ? ": " : "?: ") + type + ",\n";
      }
      result += "}";
    }
    result += ") => any;\n\n";
  }
  return result + "} // namespace functions";
}
inline std::optional<Tokens> render(const Tokenizer& vocab,
                                    const ext::ChatRequest& req) {
  if (req.messages.empty())
    return std::nullopt;
  Tokens t{1};
  auto role = [&](std::string_view s) {
    vocab.append(s, t);
    t.push_back(128000);
  };
  auto content = [&](std::string_view s) {
    vocab.append(s, t);
    t.push_back(128001);
  };
  size_t i = 0;
  role("system");
  if (req.messages.front().role == ext::ChatRole::kSystem)
    content(req.messages[i++].content);
  else
    content(
        "Ты — GigaChat 4. Соответствуешь законодательству Российской "
        "Федерации. Ограничение знаний: ноябрь, 2026 год.");
  if (!req.tools.empty()) {
    role("function descriptions");
    content(definitions(req.tools));
  }
  auto tag = [&](std::string_view name, bool end = false) {
    vocab.append(end ? "</" : "<", t);
    t.push_back(128013);
    vocab.append(name, t);
  };
  for (; i < req.messages.size(); i++) {
    auto& m = req.messages[i];
    if (!m.images.empty())
      return std::nullopt;
    if (m.role == ext::ChatRole::kUser) {
      role("user");
      content(m.content);
      continue;
    }
    if (m.role != ext::ChatRole::kAssistant)
      return std::nullopt;
    role("assistant");
    t.push_back(128014);
    vocab.append(m.thought, t);
    t.push_back(128015);
    if (!m.content.empty()) {
      t.push_back(127825);
      vocab.append(m.content, t);
    }
    if (m.tool_calls.empty()) {
      t.push_back(128001);
      continue;
    }
    t.push_back(127825);
    tag("tool_calls>\n");
    for (auto& c : m.tool_calls) {
      tag("invoke name=\"" + c.name + "\">\n");
      for (auto& a : c.arguments) {
        tag("parameter name=\"" + a.name + "\" string=\"" +
            (a.is_string ? "true" : "false") + "\">");
        vocab.append(a.value, t);
        tag("parameter>\n", true);
      }
      tag("invoke>\n", true);
    }
    tag("tool_calls>", true);
    t.push_back(128001);
    role("function result");
    std::string results;
    for (auto& c : m.tool_calls) {
      if (++i >= req.messages.size())
        return std::nullopt;
      auto& reply = req.messages[i];
      if (reply.role != ext::ChatRole::kTool || reply.tool_call_id != c.id)
        return std::nullopt;
      if (!results.empty())
        results += "\n";
      results += "<function_response name=\"" + c.name + "\">" + reply.content +
                 "</function_response>";
    }
    content(results);
  }
  role("assistant");
  t.insert(t.end(), {128014, 128015, 127825});
  return t;
}
}  // namespace gufo::models::gigachat4
