#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include "hip_runner.hpp"

namespace gufo::models::gigachat4 {
namespace {
void check(hipError_t e) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("GigaChat4 HIP: ") +
                             hipGetErrorString(e));
}
struct Allocation {
  void* ptr = nullptr;
  explicit Allocation(size_t bytes) { check(hipMalloc(&ptr, bytes)); }
  Allocation(const Allocation&) = delete;
  ~Allocation() {
    if (ptr)
      (void)hipFree(ptr);
  }
  float* data() const { return static_cast<float*>(ptr); }
};
struct Queue {
  hipStream_t stream{};
  Queue() { check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking)); }
  ~Queue() {
    (void)hipStreamSynchronize(stream);
    (void)hipStreamDestroy(stream);
  }
};
__device__ float sig(float x) {
  return 1.f / (1.f + expf(-x));
}
__device__ float swish(float x) {
  return x * sig(x);
}
__device__ float sum32(float v) {
#pragma unroll
  for (int i = 16; i; i /= 2)
    v += __shfl_xor(v, i, 32);
  return v;
}
__device__ float blockSum(float v) {
  __shared__ float part[8];
  v = sum32(v);
  if (threadIdx.x % 32 == 0)
    part[threadIdx.x / 32] = v;
  __syncthreads();
  float r =
      sum32(threadIdx.x % 32 < blockDim.x / 32 ? part[threadIdx.x % 32] : 0.f);
  __syncthreads();
  return r;
}
struct Route {
  int id[8];
  float scale[8];
};
using Byte = signed char;
__device__ float factor(const Byte* block) {
  return __half2float(*reinterpret_cast<const __half*>(block));
}
// Four lanes share each GGUF scale. Each wave computes one output row.
// Grid Y indexes either the selected experts or the MLA heads.
__global__ void gemv(const Byte* w, const float* x, float* y, int n, int rows,
                     int xstride, int ystride, const Route* route) {
  int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
  if (row >= rows)
    return;
  int part = blockIdx.y;
  x += part * xstride;
  y += part * ystride;
  int matrix = route ? route->id[part] : part;
  w += (size_t(matrix) * rows + row) * (n / 32) * 34;
  float acc = 0;
  for (int k = lane / 4; k < n / 32; k += 8) {
    auto b = w + 34 * k;
    int offset = 8 * (lane % 4);
    float d = 0;
#pragma unroll
    for (int i = 0; i < 8; i++)
      d += x[k * 32 + offset + i] * float(b[2 + offset + i]);
    acc += factor(b) * d;
  }
  acc = sum32(acc);
  if (!lane)
    y[row] = acc;
}
__global__ void embed(const Byte* w, int token, float* x) {
  int i = blockIdx.x * 128 + threadIdx.x;
  auto b = w + (size_t(token) * 80 + i / 32) * 34;
  x[i] = factor(b) * b[2 + i % 32];
}
__global__ void rms(const float* x, const float* w, float* out, int n,
                    float eps) {
  int h = blockIdx.x * n;
  float sum = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    sum += x[h + i] * x[h + i];
  float scale = rsqrtf(blockSum(sum) / n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    out[h + i] = x[h + i] * scale * w[i];
}
__global__ void linear(const float* x, const float* w, float* out, int n) {
  float v = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    v += w[blockIdx.x * n + i] * x[i];
  v = blockSum(v);
  if (threadIdx.x == 0)
    out[blockIdx.x] = v;
}
__global__ void gated(float* y, const float* small, const float* w, float scale,
                      float* residual) {
  int i = blockIdx.x * 128 + threadIdx.x;
  float g = 0;
#pragma unroll
  for (int j = 0; j < 16; j++)
    g += swish(small[j]) * w[i * 16 + j];
  float z = y[i] * 2 * sig(g) * scale;
  if (residual)
    residual[i] += z;
  else
    y[i] = z;
}
__global__ void top8(const float* logits, const float* bias, Route* route) {
  __shared__ float scores[256];
  __shared__ int ids[256];
  int i = threadIdx.x;
  float p = i < 192 ? sig(logits[i]) : 0;
  bool used = i >= 192;
  float total = 1e-20f;
  for (int k = 0; k < 8; k++) {
    scores[i] = used ? -INFINITY : p + bias[i];
    ids[i] = i;
    __syncthreads();
    for (int s = 128; s; s /= 2) {
      if (i < s && scores[i + s] > scores[i]) {
        scores[i] = scores[i + s];
        ids[i] = ids[i + s];
      }
      __syncthreads();
    }
    int best = ids[0];
    if (i == 0) {
      route->id[k] = best;
      route->scale[k] = sig(logits[best]);
      total += route->scale[k];
    }
    used |= best == i;
    __syncthreads();
  }
  if (!i)
    for (int k = 0; k < 8; k++)
      route->scale[k] *= 2.5f / total;
}
__global__ void activation(float* gate, const float* up) {
  int i = blockIdx.x * 128 + threadIdx.x;
  gate[i] = swish(fminf(gate[i], 10.f)) * fminf(10.f, fmaxf(-10.f, up[i]));
}
__global__ void mix(float* out, const float* experts, const Route* route) {
  int i = blockIdx.x * 128 + threadIdx.x;
  float v = out[i];
  for (int j = 0; j < 8; j++)
    v += experts[j * 2560 + i] * route->scale[j];
  out[i] = v;
}
__global__ void convolve(float* qkv, float* history, const float* kernel) {
  int i = blockIdx.x * 128 + threadIdx.x;
  float* c = history + 4 * i;
  c[0] = c[1];
  c[1] = c[2];
  c[2] = c[3];
  c[3] = qkv[i];
  float v = 0;
  for (int j = 0; j < 4; j++)
    v += c[j] * kernel[i * 4 + j];
  v = swish(v);
  if (blockIdx.x < 32)
    v *= rsqrtf(blockSum(v * v) + 1e-6f);
  qkv[i] = v;
}
// Each wave updates a 32-column slice. The recurrence stores the
// unscaled matrix; the query scale is folded into the RMS epsilon below.
__global__ void delta(const float* qkv, const float* alpha, const float* beta,
                      const float* bias, const float* decay, float* state,
                      float* y) {
  int h = blockIdx.x, j = threadIdx.x;
  auto q = qkv + 128 * (h / 2), k = q + 2048;
  auto m = state + 16384 * h + j;
  float t = alpha[h] + bias[h];
  float d = expf(decay[h] * (fmaxf(t, 0.f) + log1pf(expf(-fabsf(t)))));
  float memory = 0;
#pragma unroll 4
  for (int i = 0; i < 128; i++)
    memory += m[i * 128] * k[i];
  float correction = sig(beta[h]) * (qkv[4096 + h * 128 + j] - memory * d);
  float z = 0;
#pragma unroll 4
  for (int i = 0; i < 128; i++) {
    float a = m[i * 128] * d + k[i] * correction;
    m[i * 128] = a;
    z += q[i] * a;
  }
  y[h * 128 + j] = z;
}
__global__ void gateOutput(float* y, const float* gate, const float* w) {
  int i = blockIdx.x * 128 + threadIdx.x;
  float z = y[i];
  if (w)
    z *= 2 * rsqrtf(blockSum(z * z) / 128 + 128e-6f) * w[threadIdx.x];
  y[i] = z * sig(gate[i]);
}
__global__ void rope(float* base, int stride, int pos, bool split) {
  int i = threadIdx.x;
  float* p = base + blockIdx.x * stride;
  float ramp = fminf(1.f, fmaxf(0.f, (i - 14.f) / 10));
  float angle = pos * powf(100000.f, -i / 32.f) * (1 - ramp + ramp / 32);
  int l = split ? i : 2 * i, r = split ? i + 32 : 2 * i + 1;
  float a = p[l], b = p[r], s, c;
  sincosf(angle, &s, &c);
  p[l] = c * a - s * b;
  p[r] = s * a + c * b;
}
__global__ void indexScores(const float* keys, const float* q,
                            const float* weights, float* scores) {
  int i = blockIdx.x;
  float v = 0;
  for (int h = threadIdx.x / 32; h < 64; h += 8) {
    float d = 0;
    for (int j = threadIdx.x % 32; j < 128; j += 32)
      d += q[h * 128 + j] * keys[i * 128 + j];
    float s = sum32(d);
    if (threadIdx.x % 32 == 0)
      v += weights[h] * fmaxf(0.f, s);
  }
  v = blockSum(v);
  if (!threadIdx.x)
    scores[i] = v;
}
__global__ void logitsMLA(const float* q, const float* projected,
                          const float* kv, const int* rows, int count,
                          float* scores) {
  int h = blockIdx.y, i = blockIdx.x * 4 + threadIdx.x / 32;
  if (i >= count)
    return;
  auto key = kv + (rows ? rows[i] : i) * 576;
  float v = 0;
  for (int j = threadIdx.x % 32; j < 512; j += 32)
    v += key[j] * projected[h * 512 + j];
  for (int j = threadIdx.x % 32; j < 64; j += 32)
    v += key[512 + j] * q[h * 192 + 128 + j];
  v = sum32(v);
  float m = 1 + 0.1f * logf(32.f);
  if (threadIdx.x % 32 == 0)
    scores[h * count + i] = v * m * m * rsqrtf(192.f);
}
__global__ void softmax(float* scores, int count) {
  scores += blockIdx.x * count;
  __shared__ float peaks[256];
  int j = threadIdx.x;
  float peak = -INFINITY;
  for (int i = j; i < count; i += 256)
    peak = fmaxf(peak, scores[i]);
  peaks[j] = peak;
  __syncthreads();
  for (int s = 128; s > 0; s /= 2) {
    if (j < s)
      peaks[j] = fmaxf(peaks[j], peaks[j + s]);
    __syncthreads();
  }
  float total = 0;
  for (int i = j; i < count; i += 256) {
    float e = expf(scores[i] - peaks[0]);
    scores[i] = e;
    total += e;
  }
  total = blockSum(total);
  for (int i = j; i < count; i += 256)
    scores[i] /= total;
}
__global__ void combine(const float* kv, const int* rows, int count,
                        const float* scores, float* out) {
  int i = blockIdx.x * 128 + threadIdx.x, h = blockIdx.y;
  float z = 0;
  for (int j = 0; j < count; j++)
    z += scores[h * count + j] * kv[(rows ? rows[j] : j) * 576 + i];
  out[h * 512 + i] = z;
}
__global__ void softcap(float* scores) {
  int i = blockIdx.x * 128 + threadIdx.x;
  scores[i] = 30 * tanhf(scores[i] / 30);
}
}  // namespace
class HipWeights {
public:
  std::unordered_map<std::string, std::unique_ptr<Allocation>> tensors;
  explicit HipWeights(const core::GgufReader& reader) {
    // Bound the pinned working set. Mapping the full GGUF through SVM
    // causes repeated page migration under pressure on shared-memory APUs.
    constexpr size_t chunk = 16ull << 20;
    void* buffer = nullptr;
    check(hipHostMalloc(&buffer, chunk));
    std::unique_ptr<void, decltype(&hipHostFree)> staging(buffer, hipHostFree);
    for (auto& t : reader.GetTensors()) {
      if (t.name.starts_with("blk.32."))
        continue;
      auto storage = std::make_unique<Allocation>(t.size_bytes);
      for (size_t offset = 0; offset < t.size_bytes; offset += chunk) {
        size_t bytes = std::min(chunk, t.size_bytes - offset);
        std::memcpy(buffer, static_cast<const Byte*>(t.data) + offset, bytes);
        check(hipMemcpy(static_cast<Byte*>(storage->ptr) + offset, buffer,
                        bytes, hipMemcpyHostToDevice));
      }
      tensors.emplace(t.name, std::move(storage));
    }
  }
};
std::shared_ptr<HipWeights> upload(const core::GgufReader& reader) {
  return std::make_shared<HipWeights>(reader);
}
struct HipStream::Impl {
  std::shared_ptr<HipWeights> model;
  unsigned limit;
  int pos = 0;
  std::string prefix;
  static constexpr int recurrence = 8192 * 4 + 4096 * 128;
  Allocation state{24ull * recurrence * sizeof(float)};
  Allocation history;
  Allocation scratch{512 * 1024 * sizeof(float)};
  Queue queue;
  hipStream_t s = queue.stream;
  float *x = scratch.data(), *a = x + 2560, *h = a + 2560, *small = h + 2560,
        *gate = small + 64, *buf = gate + 4096, *out = buf + 131072;
  Route* route = reinterpret_cast<Route*>(out + 128256);
  Impl(std::shared_ptr<HipWeights> m, unsigned n)
      : model(std::move(m)), limit(n), history(8ull * 704 * n * sizeof(float)) {
    check(hipMemsetAsync(state.ptr, 0, 24ull * recurrence * sizeof(float), s));
  }
  float* f(const std::string& name) {
    return model->tensors.at(prefix + name)->data();
  }
  const Byte* w(const std::string& name) {
    return reinterpret_cast<Byte*>(f(name + ".weight"));
  }
  void mv(const std::string& name, const float* input, float* output, int width,
          int rows, int parts = 1, int stride = 0, Route* selected = nullptr) {
    gemv<<<dim3((rows + 3) / 4, parts), 128, 0, s>>>(
        w(name), input, output, width, rows, stride, rows, selected);
  }
  void norm(const std::string& name, const float* input, float* output,
            int n = 2560, float scale = 1, float* residual = nullptr) {
    rms<<<1, 256, 0, s>>>(input, f(name + ".weight"), output, n, 1e-6f);
    linear<<<16, 256, 0, s>>>(output, f(name + "_gate_up.weight"), small, n);
    gated<<<n / 128, 128, 0, s>>>(output, small, f(name + "_gate_down.weight"),
                                  scale, residual);
  }
  void mlp(const std::string& suffix, int width, float* result,
           Route* selected = nullptr) {
    int parts = selected ? 8 : 1;
    mv("ffn_gate" + suffix, a, buf, 2560, width, parts, 0, selected);
    mv("ffn_up" + suffix, a, buf + 8192, 2560, width, parts, 0, selected);
    activation<<<parts * width / 128, 128, 0, s>>>(buf, buf + 8192);
    mv("ffn_down" + suffix, buf, result, width, 2560, parts, width, selected);
  }
  void moe() {
    linear<<<192, 256, 0, s>>>(a, f("ffn_gate_inp.weight"), buf, 2560);
    top8<<<1, 256, 0, s>>>(buf, f("exp_probs_b.bias"), route);
    mlp("_shexp", 768, h);
    mlp("_exps", 768, buf + 16384, route);
    mix<<<20, 128, 0, s>>>(h, buf + 16384, route);
  }
  void recurrent(int layer) {
    float* hist = state.data() + layer * recurrence;
    mv("attn_qkv", a, buf, 2560, 8192);
    mv("ssm_alpha", a, buf + 8192, 2560, 32);
    mv("ssm_beta", a, buf + 8224, 2560, 32);
    convolve<<<64, 128, 0, s>>>(buf, hist, f("ssm_conv1d.weight"));
    auto y = buf + 8256;
    delta<<<32, 128, 0, s>>>(buf, buf + 8192, buf + 8224, f("ssm_dt.bias"),
                             f("ssm_a"), hist + 32768, y);
    gateOutput<<<32, 128, 0, s>>>(y, gate, f("ssm_norm.weight"));
    mv("ssm_out", y, h, 4096, 2560);
  }
  int* select(float* keys) {
    auto key = keys + pos * 128;
    mv("indexer.attn_k", a, key, 2560, 128);
    rms<<<1, 128, 0, s>>>(key, f("indexer.k_norm.weight"), key, 128, 1e-6f);
    rope<<<1, 32, 0, s>>>(key, 128, pos, true);
    if (pos < 2048)
      return nullptr;
    auto q = buf + 1536;
    mv("indexer.attn_q_b", buf, q, 1536, 8192);
    mv("indexer.proj", a, q + 8192, 2560, 64);
    rope<<<64, 32, 0, s>>>(q, 128, pos, true);
    indexScores<<<pos + 1, 256, 0, s>>>(keys, q, q + 8192, out);
    std::vector<float> scores(pos + 1);
    check(hipMemcpyAsync(scores.data(), out, scores.size() * sizeof(float),
                         hipMemcpyDeviceToHost, s));
    check(hipStreamSynchronize(s));
    std::vector<int> rows(pos + 1);
    std::iota(rows.begin(), rows.end(), 0);
    std::nth_element(
        rows.begin(), rows.begin() + 2048, rows.end(), [&](int i, int j) {
          return scores[i] == scores[j] ? i < j : scores[i] > scores[j];
        });
    std::sort(rows.begin(), rows.begin() + 2048);
    auto dest = reinterpret_cast<int*>(out);
    check(hipMemcpyAsync(dest, rows.data(), 2048 * sizeof(int),
                         hipMemcpyHostToDevice, s));
    check(hipStreamSynchronize(s));
    return dest;
  }
  void attention(int layer) {
    float* kv = history.data() + layer * limit * 704;
    float* current = kv + pos * 576;
    mv("attn_q_a", a, buf, 2560, 1536);
    norm("attn_q_a_norm", buf, buf, 1536, std::sqrt(2560.f / 1536));
    auto rows = select(kv + limit * 576);
    int count = std::min(pos + 1, 2048);
    auto q = buf + 1536, projected = q + 6144, scores = projected + 16384,
         ctx = scores + 65536, y = ctx + 16384;
    mv("attn_q_b", buf, q, 1536, 6144);
    mv("attn_kv_a_mqa", a, current, 2560, 576);
    norm("attn_kv_a_norm", current, current, 512, std::sqrt(5.f));
    rope<<<1, 32, 0, s>>>(current + 512, 576, pos, false);
    rope<<<32, 32, 0, s>>>(q + 128, 192, pos, false);
    mv("attn_k_b", q, projected, 128, 512, 32, 192);
    logitsMLA<<<dim3((count + 3) / 4, 32), 128, 0, s>>>(q, projected, kv, rows,
                                                        count, scores);
    softmax<<<32, 256, 0, s>>>(scores, count);
    combine<<<dim3(4, 32), 128, 0, s>>>(kv, rows, count, scores, ctx);
    mv("attn_v_b", ctx, y, 512, 128, 32, 512);
    gateOutput<<<32, 128, 0, s>>>(y, gate, nullptr);
    mv("attn_output", y, h, 4096, 2560);
  }
  std::vector<float> step(int token, bool logits) {
    if (token < 0 || token >= 128256 || unsigned(pos) >= limit)
      throw std::out_of_range("Token or position");
    prefix.clear();
    embed<<<20, 128, 0, s>>>(w("token_embd"), token, x);
    for (int i = 0; i < 32; i++) {
      prefix = "blk." + std::to_string(i) + ".";
      norm("attn_norm", x, a);
      mv("attn_gate", a, gate, 2560, 4096);
      if (i % 4 == 3)
        attention(i / 4);
      else
        recurrent(i - i / 4);
      norm("post_attention_norm", h, h, 2560, 1, x);
      norm("ffn_norm", x, a);
      if (i == 0)
        mlp("", 8192, h);
      else
        moe();
      norm("post_ffw_norm", h, h, 2560, 1, x);
    }
    std::vector<float> result;
    if (logits) {
      prefix.clear();
      norm("output_norm", x, a);
      mv("output", a, out, 2560, 128256);
      softcap<<<1002, 128, 0, s>>>(out);
      result.resize(128256);
      check(hipMemcpyAsync(result.data(), out, result.size() * sizeof(float),
                           hipMemcpyDeviceToHost, s));
    }
    check(hipGetLastError());
    check(hipStreamSynchronize(s));
    ++pos;
    return result;
  }
};
HipStream::HipStream(std::shared_ptr<HipWeights> model, unsigned limit)
    : impl(std::make_unique<Impl>(std::move(model), limit)) {}
HipStream::~HipStream() = default;
std::vector<float> HipStream::step(int token, bool logits) {
  return impl->step(token, logits);
}
}  // namespace gufo::models::gigachat4
