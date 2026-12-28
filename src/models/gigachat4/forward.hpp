#pragma once
#include <array>
#include <cmath>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <numeric>
#include <stdexcept>

namespace gufo::models::gigachat4 {
using Vec = std::vector<float>;
using View = std::span<const float>;
inline float sigmoid(float x) {
  return 1.f / (1.f + std::exp(-x));
}
inline float silu(float x) {
  return x * sigmoid(x);
}
inline float dot(View a, View b) {
  return std::inner_product(a.begin(), a.end(), b.begin(), 0.f);
}
inline void add(Vec& a, View b, float scale = 1) {
  for (size_t i = 0; i < a.size(); ++i)
    a[i] += scale * b[i];
}

// One unbatched reference stream with per-layer recurrent and MLA state.
class Stream {
  const core::GgufReader& reader;
  struct Layer {
    Vec conv, state;
    std::vector<Vec> cache, keys;
  };
  std::array<Layer, 32> layers;
  int pos = 0;
  std::string prefix;
  const core::GgufTensorInfo& tensor(const std::string& name,
                                     core::GgmlType type,
                                     std::vector<uint64_t> shape) const {
    auto t = reader.FindTensor(prefix + name);
    if (!t || !t->sized || !t->data || t->type != type ||
        t->dimensions != shape)
      throw std::runtime_error("Invalid tensor: " + prefix + name);
    return *t;
  }
  View floats(const std::string& name, std::vector<uint64_t> shape) const {
    auto& t = tensor(name, core::GgmlType::kF32, shape);
    return {static_cast<const float*>(t.data),
            static_cast<size_t>(t.ElementCount())};
  }
  static float scale(const int8_t* block) {
    _Float16 d;
    std::memcpy(&d, block, 2);
    return static_cast<float>(d);
  }
  Vec project(const std::string& name, View x, uint64_t rows, int part = -1,
              int parts = 192) const {
    std::vector<uint64_t> shape{x.size(), rows};
    if (part >= 0)
      shape.push_back(parts);
    const auto& t = tensor(name + ".weight", core::GgmlType::kQ8_0, shape);
    const auto stride = x.size() / 32 * 34;
    auto data =
        static_cast<const int8_t*>(t.data) + std::max(part, 0) * rows * stride;
    Vec out(rows);
#pragma omp parallel for schedule(static) if (rows >= 512)
    for (uint64_t row = 0; row < rows; row++) {
      auto block = data + row * stride;
      float acc = 0;
      for (size_t k = 0; k < x.size(); k += 32, block += 34) {
        float sum = 0;
#pragma omp simd reduction(+ : sum)
        for (int j = 0; j < 32; j++)
          sum += x[k + j] * block[2 + j];
        acc += scale(block) * sum;
      }
      out[row] = acc;
    }
    return out;
  }
  Vec norm(const std::string& name, View x) const {
    auto n = x.size();
    auto w = floats(name + ".weight", {n});
    auto up = floats(name + "_gate_up.weight", {n, 16});
    auto down = floats(name + "_gate_down.weight", {16, n});
    float s = 1 / std::sqrt(dot(x, x) / n + 1e-6f);
    Vec v(n), gate(16);
    for (size_t i = 0; i < n; ++i)
      v[i] = s * x[i] * w[i];
    for (int j = 0; j < 16; ++j)
      gate[j] = silu(dot(up.subspan(j * n, n), v));
    for (size_t i = 0; i < n; ++i)
      v[i] *= 2 * sigmoid(dot(down.subspan(i * 16, 16), gate));
    return v;
  }
  Vec mlp(View x, const std::string& suffix, int id = -1) const {
    auto n = suffix.empty() ? 8192 : 768;
    auto g = project("ffn_gate" + suffix, x, n, id);
    auto u = project("ffn_up" + suffix, x, n, id);
    for (int i = 0; i < n; ++i)
      g[i] = silu(std::min(g[i], 10.f)) * std::clamp(u[i], -10.f, 10.f);
    return project("ffn_down" + suffix, g, 2560, id);
  }
  Vec moe(View x) const {
    auto w = floats("ffn_gate_inp.weight", {2560, 192});
    auto b = floats("exp_probs_b.bias", {192});
    Vec p(192);
    std::array<int, 192> ids{};
    for (int i = 0; i < 192; ++i) {
      ids[i] = i;
      p[i] = sigmoid(dot(w.subspan(i * 2560, 2560), x));
    }
    std::partial_sort(ids.begin(), ids.begin() + 8, ids.end(),
                      [&](int a, int c) { return p[a] + b[a] > p[c] + b[c]; });
    float total = 1e-20f;
    for (int i = 0; i < 8; i++)
      total += p[ids[i]];
    auto out = mlp(x, "_shexp");
    for (int i = 0; i < 8; i++)
      add(out, mlp(x, "_exps", ids[i]), 2.5f * p[ids[i]] / total);
    return out;
  }
  Vec recurrent(Layer& l, View x) {
    auto qkv = project("attn_qkv", x, 8192);
    auto gate = project("attn_gate", x, 4096);
    auto a = project("ssm_alpha", x, 32), b = project("ssm_beta", x, 32);
    auto decay = floats("ssm_a", {32}), bias = floats("ssm_dt.bias", {32});
    auto kernel = floats("ssm_conv1d.weight", {4, 8192}),
         w = floats("ssm_norm.weight", {128});
    l.conv.resize(8192 * 4);
    l.state.resize(4096 * 128);
    for (int i = 0; i < 8192; i++) {
      auto c = l.conv.data() + 4 * i;
      c[0] = c[1];
      c[1] = c[2];
      c[2] = c[3];
      c[3] = qkv[i];
      qkv[i] = silu(dot({c, 4}, kernel.subspan(i * 4, 4)));
    }
    for (int i = 0; i < 4096; i += 128) {
      View v(qkv.data() + i, 128);
      float s = 1 / std::sqrt(dot(v, v) + 1e-6f);
      for (int j = 0; j < 128; j++)
        qkv[i + j] *= s;
    }
    Vec y(4096);
#pragma omp parallel for schedule(static)
    for (int h = 0; h < 32; h++) {
      auto q = qkv.data() + 128 * (h / 2), k = q + 2048,
           v = qkv.data() + 4096 + h * 128;
      auto z = y.data() + 128 * h;
      float t = a[h] + bias[h];
      float d = std::exp(
          decay[h] * (std::max(t, 0.f) + std::log1p(std::exp(-std::abs(t)))));
      float beta = sigmoid(b[h]);
      float delta[128] = {};
      auto m = l.state.data() + h * 128 * 128;
      for (int i = 0; i < 128; i++)
        for (int j = 0; j < 128; j++) {
          m[i * 128 + j] *= d;
          delta[j] += m[i * 128 + j] * k[i];
        }
      for (int j = 0; j < 128; j++)
        delta[j] = beta * (v[j] - delta[j]);
      for (int i = 0; i < 128; i++)
        for (int j = 0; j < 128; j++) {
          m[i * 128 + j] += k[i] * delta[j];
          z[j] += q[i] * m[i * 128 + j];
        }
      float s = 2 / std::sqrt(dot({z, 128}, {z, 128}) / 128 + 128e-6f);
      for (int j = 0; j < 128; j++)
        z[j] *= s * w[j] * sigmoid(gate[128 * h + j]);
    }
    return project("ssm_out", y, 2560);
  }
  void rotate(float* p, bool interleaved = true) const {
    for (int i = 0; i < 32; i++) {
      float freq = std::pow(100000.f, -i / 32.f);
      float ramp = std::clamp((i - 14.f) / 10.f, 0.f, 1.f);
      float theta = pos * freq * (1 - ramp + ramp / 32);
      float c = std::cos(theta), s = std::sin(theta);
      int left = interleaved ? 2 * i : i,
          right = interleaved ? 2 * i + 1 : i + 32;
      float a = p[left], b = p[right];
      p[left] = c * a - s * b;
      p[right] = s * a + c * b;
    }
  }
  std::vector<int> select(Layer& l, View x, View qa) {
    auto k = project("indexer.attn_k", x, 128);
    auto norm_w = floats("indexer.k_norm.weight", {128});
    float scale = 1 / std::sqrt(dot(k, k) / 128 + 1e-6f);
    for (int j = 0; j < 128; j++)
      k[j] *= norm_w[j] * scale;
    // Unlike MLA, the indexer rotates the two halves of its first 64 channels.
    rotate(k.data(), false);
    l.keys.push_back(std::move(k));
    std::vector<int> rows(pos + 1);
    std::iota(rows.begin(), rows.end(), 0);
    if (rows.size() <= 2048)
      return rows;
    auto q = project("indexer.attn_q_b", qa, 8192);
    auto weights = project("indexer.proj", x, 64);
    for (int h = 0; h < 64; h++)
      rotate(q.data() + 128 * h, false);
    Vec scores(pos + 1);
// The global positive factors 1/sqrt(64) and 1/sqrt(128) do not affect rank.
#pragma omp parallel for schedule(static)
    for (int i = 0; i <= pos; i++) {
      float score = 0;
      for (int h = 0; h < 64; h++)
        score += weights[h] *
                 std::max(0.f, dot(View(q).subspan(h * 128, 128), l.keys[i]));
      scores[i] = score;
    }
    std::nth_element(
        rows.begin(), rows.begin() + 2048, rows.end(), [&](int a, int b) {
          return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
    rows.resize(2048);
    std::sort(rows.begin(), rows.end());
    return rows;
  }
  Vec attention(Layer& l, View x) {
    auto qa = norm("attn_q_a_norm", project("attn_q_a", x, 1536));
    for (auto& a : qa)
      a *= std::sqrt(2560.f / 1536);
    auto rows = select(l, x, qa);
    auto q = project("attn_q_b", qa, 6144);
    auto kv = project("attn_kv_a_mqa", x, 576);
    auto latent = norm("attn_kv_a_norm", View(kv).first(512));
    for (int i = 0; i < 512; i++)
      kv[i] = std::sqrt(5.f) * latent[i];
    rotate(kv.data() + 512);
    l.cache.push_back(std::move(kv));
    auto gate = project("attn_gate", x, 4096);
    Vec y(4096);
    for (int h = 0; h < 32; h++) {
      auto head = q.data() + 192 * h;
      rotate(head + 128);
      auto query = project("attn_k_b", {head, 128}, 512, h, 32);
      query.insert(query.end(), head + 128, head + 192);
      Vec scores(rows.size());
      float mscale = 1 + 0.1f * std::log(32.f);
      for (size_t i = 0; i < rows.size(); i++)
        scores[i] =
            dot(query, l.cache[rows[i]]) * mscale * mscale / std::sqrt(192.f);
      float peak = *std::max_element(scores.begin(), scores.end()), total = 0;
      for (auto& s : scores) {
        s = std::exp(s - peak);
        total += s;
      }
      Vec ctx(512);
      for (size_t i = 0; i < rows.size(); i++)
        add(ctx, l.cache[rows[i]], scores[i] / total);
      auto value = project("attn_v_b", ctx, 128, h, 32);
      for (int j = 0; j < 128; j++)
        y[h * 128 + j] = value[j] * sigmoid(gate[h * 128 + j]);
    }
    return project("attn_output", y, 2560);
  }

public:
  explicit Stream(const core::GgufReader& r) : reader(r) {
    if (r.GetMetadataString("general.architecture") != "gigachat4" ||
        r.GetMetadataUint32("gigachat4.block_count") != 33 ||
        r.GetMetadataUint32("gigachat4.nextn_predict_layers") != 1 ||
        r.GetMetadataUint32("gigachat4.attention.indexer.top_k") != 2048)
      throw std::invalid_argument("Expected GigaChat4-37B-A4B");
  }
  Vec step(int token, bool logits = true) {
    if (token < 0 || token >= 128256 || pos >= 65536)
      throw std::out_of_range("Token or position");
    prefix.clear();
    auto& emb =
        tensor("token_embd.weight", core::GgmlType::kQ8_0, {2560, 128256});
    auto data = static_cast<const int8_t*>(emb.data) +
                static_cast<size_t>(token) * 80 * 34;
    Vec x(2560);
    for (int i = 0; i < 2560; i += 32, data += 34)
      for (int j = 0; j < 32; j++)
        x[i + j] = scale(data) * data[2 + j];
    for (int i = 0; i < 32; i++) {
      prefix = "blk." + std::to_string(i) + ".";
      auto a = norm("attn_norm", x);
      auto h = i % 4 == 3 ? attention(layers[i], a) : recurrent(layers[i], a);
      add(x, norm("post_attention_norm", h));
      auto z = norm("ffn_norm", x);
      add(x, norm("post_ffw_norm", i == 0 ? mlp(z, "") : moe(z)));
    }
    pos++;
    if (!logits)
      return {};
    prefix.clear();
    auto out = project("output", norm("output_norm", x), 128256);
    for (auto& f : out)
      f = 30 * std::tanh(f / 30);
    return out;
  }
};
}  // namespace gufo::models::gigachat4
