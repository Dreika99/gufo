#pragma once
#include <gufo/ext/gguf_reader.hpp>
namespace gufo::models::gigachat4 {
// The optional next-token predictor is not read by this
// reference runner. Only bind the mandatory autoregressive trunk.
inline bool compatible(const core::GgufReader& r) {
  using T = core::GgmlType;
  if (r.GetMetadataString("general.architecture") != "gigachat4" ||
      r.GetMetadataString("tokenizer.ggml.pre") != "gigachat4" ||
      r.GetMetadataUint32("gigachat4.block_count") != 33 ||
      r.GetMetadataUint32("gigachat4.nextn_predict_layers") != 1 ||
      r.GetMetadataUint32("gigachat4.attention.indexer.top_k") != 2048 ||
      r.GetMetadataUint32("gigachat4.embedding_length") != 2560 ||
      r.GetMetadataUint32("gigachat4.expert_count") != 192 ||
      r.GetMetadataUint32("gigachat4.expert_used_count") != 8 ||
      r.GetMetadataFloat32("gigachat4.expert_weights_scale") != 2.5f ||
      r.GetMetadataFloat32("gigachat4.rope.freq_base") != 100000.f ||
      r.GetMetadataFloat32("gigachat4.rope.scaling.factor") != 32.f ||
      r.GetMetadataFloat32("gigachat4.final_logit_softcapping") != 30.f)
    return false;
  std::string prefix;
  auto weight = [&](std::string name, std::vector<uint64_t> shape,
                    T type = T::kQ8_0) {
    auto t = r.FindTensor(prefix + name);
    return t && t->data && t->sized && t->type == type &&
           t->dimensions == shape;
  };
  auto norm = [&](std::string name, uint64_t n) {
    return weight(name + ".weight", {n}, T::kF32) &&
           weight(name + "_gate_up.weight", {n, 16}, T::kF32) &&
           weight(name + "_gate_down.weight", {16, n}, T::kF32);
  };
  if (!weight("token_embd.weight", {2560, 128256}) ||
      !weight("output.weight", {2560, 128256}) || !norm("output_norm", 2560))
    return false;
  for (int i = 0; i < 32; i++) {
    prefix = "blk." + std::to_string(i) + ".";
    for (auto n :
         {"attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"})
      if (!norm(n, 2560))
        return false;
    if (!weight("attn_gate.weight", {2560, 4096}))
      return false;
    if (i % 4 == 3) {
      if (!weight("indexer.attn_k.weight", {2560, 128}) ||
          !weight("indexer.k_norm.weight", {128}, T::kF32) ||
          !weight("indexer.attn_q_b.weight", {1536, 8192}) ||
          !weight("indexer.proj.weight", {2560, 64}) ||
          !norm("attn_q_a_norm", 1536) || !norm("attn_kv_a_norm", 512) ||
          !weight("attn_q_a.weight", {2560, 1536}) ||
          !weight("attn_q_b.weight", {1536, 6144}) ||
          !weight("attn_kv_a_mqa.weight", {2560, 576}) ||
          !weight("attn_k_b.weight", {128, 512, 32}) ||
          !weight("attn_v_b.weight", {512, 128, 32}) ||
          !weight("attn_output.weight", {4096, 2560}))
        return false;
    } else if (!weight("attn_qkv.weight", {2560, 8192}) ||
               !weight("ssm_conv1d.weight", {4, 8192}, T::kF32) ||
               !weight("ssm_dt.bias", {32}, T::kF32) ||
               !weight("ssm_a", {32}, T::kF32) ||
               !weight("ssm_alpha.weight", {2560, 32}) ||
               !weight("ssm_beta.weight", {2560, 32}) ||
               !weight("ssm_norm.weight", {128}, T::kF32) ||
               !weight("ssm_out.weight", {4096, 2560}))
      return false;
    if (i == 0) {
      if (!weight("ffn_up.weight", {2560, 8192}) ||
          !weight("ffn_gate.weight", {2560, 8192}) ||
          !weight("ffn_down.weight", {8192, 2560}))
        return false;
    } else if (!weight("ffn_gate_inp.weight", {2560, 192}, T::kF32) ||
               !weight("exp_probs_b.bias", {192}, T::kF32) ||
               !weight("ffn_gate_exps.weight", {2560, 768, 192}) ||
               !weight("ffn_up_exps.weight", {2560, 768, 192}) ||
               !weight("ffn_down_exps.weight", {768, 2560, 192}) ||
               !weight("ffn_gate_shexp.weight", {2560, 768}) ||
               !weight("ffn_up_shexp.weight", {2560, 768}) ||
               !weight("ffn_down_shexp.weight", {768, 2560}))
      return false;
  }
  return true;
}
}  // namespace gufo::models::gigachat4
