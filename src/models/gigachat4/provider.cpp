#include <gufo/ext/cache.hpp>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/generated/gigachat4_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "forward.hpp"
#ifdef GIGACHAT4_HIP
#include "hip_runner.hpp"
#endif
#include "gcml.hpp"
#include "tokenizer.hpp"
#include "validate.hpp"

namespace gufo::models::gigachat4 {
namespace {
struct Slot final : cache::Slot {
  bool IsValid() const noexcept override { return true; }
  size_t position = 0;
};
struct Sync final : cache::Stream {
  cache::TransferResult Synchronize() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};
struct Cold final : cache::Adapter {
  cache::Capabilities GetCapabilities() const override { return {}; }
  std::span<const cache::ComponentDescriptor> Components() const override {
    static constexpr cache::ComponentDescriptor desc{
        .id = {1},
        .layout_version = 1,
        .kind = cache::ComponentKind::kPrivateState,
        .state_bytes = 1600ull << 20};
    return {&desc, 1};
  }
  cache::Identity CompatibilityIdentity() const override {
    std::string id = "gigachat4-cpu-v1";
    return cache::Identity(id.begin(), id.end());
  }
  std::unique_ptr<cache::Slot> CreateSlot(cache::MutationGuard&) override {
    return std::make_unique<Slot>();
  }
  std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override {
    return {
        {.id = {1}, .valid_rows = dynamic_cast<const Slot&>(slot).position}};
  }
  std::vector<cache::Rows> PlanPrefill(const cache::Slot&, cache::Rows first,
                                       cache::Rows end) const override {
    std::vector<cache::Rows> result;
    while (first < end)
      result.push_back(++first);
    return result;
  }
  void BeginRestore(cache::Slot&,
                    std::span<const cache::ComponentPosition>) override {
    throw std::logic_error("No snapshots");
  }
  cache::Completion CapturePrivate(const cache::Slot&, cache::ComponentId,
                                   std::span<std::byte>,
                                   cache::Stream&) override {
    throw std::logic_error("No snapshots");
  }
  cache::Completion CopyRowsOut(const cache::Slot&, cache::ComponentId,
                                cache::Rows, cache::Rows, std::span<std::byte>,
                                cache::Stream&) override {
    throw std::logic_error("No snapshots");
  }
  cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId, cache::Rows,
                               cache::Rows, std::span<const std::byte>,
                               cache::Stream&) override {
    throw std::logic_error("No snapshots");
  }
  cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                std::span<const std::byte>,
                                cache::Stream&) override {
    throw std::logic_error("No snapshots");
  }
  bool Validate(cache::Slot&,
                std::span<const cache::ComponentPosition>) override {
    return false;
  }
  bool Invalidate(cache::Slot& slot) noexcept override {
    static_cast<Slot&>(slot).position = 0;
    return true;
  }
};
struct State final : ext::TextRunnerState {
  Slot& slot;
#ifdef GIGACHAT4_HIP
  std::unique_ptr<HipStream> stream;
#else
  std::unique_ptr<Stream> stream;
#endif
  Vec scores;
  explicit State(Slot& s) : slot(s) {}
  void Invalidate() noexcept override {
    stream.reset();
    scores.clear();
    slot.position = 0;
  }
};
class Runner final : public ext::TextModelRunner {
  std::shared_ptr<const core::GgufReader> reader;
  Tokenizer vocab;
  uint32_t limit;
#ifdef GIGACHAT4_HIP
  std::shared_ptr<HipWeights> weights;
#endif

public:
  explicit Runner(const ext::TextRunnerOptions& o)
      : reader(o.reader),
        vocab(*reader),
        limit(o.max_context ? o.max_context : 65536) {
    if (limit > 65536)
      throw std::invalid_argument(
          "GigaChat4 reference requires --context 65536 or less");
#ifdef GIGACHAT4_HIP
    weights = upload(*reader);
#endif
  }
  ext::TextRunnerDescriptor Descriptor() const override {
    return {.model_id = "gigachat4-37b-a4b-q8",
#ifdef GIGACHAT4_HIP
            .state_abi = "gigachat4-hip-v1",
#else
            .state_abi = "gigachat4-cpu-v1",
#endif
            .max_context = limit,
            .capabilities = {.incremental_prefill = true,
                             .final_token_advance_required = false,
                             .prefix_reuse = false},
            .scheduling = {.pass_tokens = 1,
                           .max_layer_groups = 1,
                           .max_yield_decode_width = 1}};
  }
  ext::TextRunnerResourceClaim ResourceClaim() const override {
    return {.resident_weights_bytes = reader->GetSize(),
            .per_request_state_bytes = 1600ull << 20,
            .temporary_scratch_bytes = 8ull << 20,
            .retained_snapshot_capacity_bytes = 0,
            .retained_snapshot_ceiling_bytes = 0};
  }
  std::vector<ext::TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = ext::TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }
  uint32_t VocabularySize() const override { return 128256; }
  Tokens Tokenize(std::string_view text) const override {
    Tokens t;
    vocab.append(text, t);
    return t;
  }
  std::string ToolDialectId() const override { return "gigachat4-gcml"; }
  std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        VocabularySize(), [this](uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{vocab.piece(id),
                                                       id == 2 || id == 128001};
        });
  }
  std::optional<Tokens> RenderAndTokenize(
      const ext::ChatRequest& req) const override {
    return render(vocab, req);
  }
  std::string Decode(std::span<const uint32_t> tokens) const override {
    std::string s;
    for (auto id : tokens)
      s += vocab.piece(id);
    return s;
  }
  std::unique_ptr<ext::ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger&, size_t) const override {
    auto r = std::make_unique<ext::ComponentCacheResources>();
    r->adapter = std::make_unique<Cold>();
    r->stream = [] { return std::make_unique<Sync>(); };
    return r;
  }
  std::unique_ptr<ext::TextRunnerState> BindComponentState(
      cache::Adapter&, cache::Slot& s) const override {
    return std::make_unique<State>(dynamic_cast<Slot&>(s));
  }
  void ReconcileComponentState(ext::TextRunnerState& s,
                               size_t position) const override {
    if (position)
      throw std::logic_error("No GigaChat4 prefix reuse");
    s.Invalidate();
  }
  ext::TextPrefillStep Prefill(ext::TextRunnerState& s,
                               std::span<const uint32_t> tokens, size_t offset,
                               size_t count) const override {
    auto& state = dynamic_cast<State&>(s);
    if (!count || offset >= tokens.size())
      throw std::invalid_argument("Invalid prefill");
    if (!offset) {
      state.Invalidate();
#ifdef GIGACHAT4_HIP
      state.stream = std::make_unique<HipStream>(weights, limit);
#else
      state.stream = std::make_unique<Stream>(*reader);
#endif
    }
    if (offset != state.slot.position || !state.stream)
      throw std::logic_error("Wrong prefill frontier");
    bool last = offset + 1 == tokens.size();
    state.scores = state.stream->step(tokens[offset], last);
    state.slot.position++;
    return {.consumed_tokens = 1, .decode_ready = last};
  }
  ext::TextDecodeSelection SelectNext(
      ext::TextRunnerState& s, sampling::SamplerState& sampler) const override {
    auto& state = dynamic_cast<State&>(s);
    if (state.scores.empty())
      throw std::logic_error("Missing logits");
    auto id = sampler.Sample(state.scores);
    bool stop = state.stop_at_eos() && (id == 2 || id == 128001);
    return {.stop = stop,
            .token = id,
            .piece = stop ? "" : vocab.piece(id),
            .logprobs = sampling::CollectLogprobs(state.scores, id,
                                                  sampler.config().logprobs)};
  }
  void Advance(ext::TextRunnerState& s, uint32_t token) const override {
    auto& state = dynamic_cast<State&>(s);
    state.scores = state.stream->step(token);
    state.slot.position++;
  }
  size_t CheckpointPosition(const ext::TextRunnerState& s) const override {
    return dynamic_cast<const State&>(s).slot.position;
  }
};
std::shared_ptr<ext::TextModelRunner> Create(const ext::TextRunnerOptions& o,
                                             std::string* error) {
  try {
    if (!o.reader || !compatible(*o.reader))
      throw std::invalid_argument("Expected GigaChat4 Q8_0");
    return std::make_shared<Runner>(o);
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return {};
  }
}
}  // namespace
}  // namespace gufo::models::gigachat4
void gigachat4_register(gufo::ext::Registry&) {
  gufo::ext::RegisterToolDialect(gufo::models::gigachat4::dialect());
}
void gigachat4_provider_register(gufo::ext::Registry& r) {
  r.AddProvider(gufo::ext::generated::extension_gigachat4::
                    kProvider_gigachat4_37b_a4b_q8);
  r.AddTextProvider({.id = "gigachat4-37b-a4b-q8",
                     .probe_gguf = &gufo::models::gigachat4::compatible,
                     .create = &gufo::models::gigachat4::Create});
}
