#!/usr/bin/env python3
"""Generate the manito model commands for our checkpoint from its GGUF tensor table.

REUSABLE model code (meant to survive into the chat server):
  <out>/manito_layers.loom   one command per layer, `@manito_layer_decode_L<n>`: one token,
                             residual updated in place. Every weight is a `command.parameter`
                             with the tensor's exact byte size, and every projection launches
                             the linear kernel matching that tensor's quantization type, so no
                             format decision is left to run time.
  <out>/manito_model.loom    `@manito_decode_token[token_index]`: embedding lookup + the 64
                             layers; `@manito_output_head`: final norm input -> logits.

TEMPORARY verification wrapper (docs/stage3-design.md section 7, not the chat engine):
  <out>/manito_check.loom    `@manito_check`: runs TOKENS tokens through the model inside one
                             command for the finite "check service", returning every token's
                             final normalized hidden state and the last token's logits.

  python3 -I engine/gen_model.py --out build/pkg/src --tokens 4 [--layers 64] [--cache-capacity 256]

Layer structure mirrors hrx-loom-library model/Qwen/Qwen3.8-27B/program/{gdn,attention}_layer_decode.loom
(Loom's F32 kernels are reused unchanged); the launch chains are the ones verified stage by
stage against llama.cpp with engine/gen_layer_test.py.
"""
import argparse, json, os, sys

HOME = os.path.expanduser("~")
LLAMA_SRC = os.environ.get("MANITO_LLAMA_SRC", f"{HOME}/src/llama.cpp")
sys.path.insert(0, os.path.join(LLAMA_SRC, "gguf-py"))
import gguf  # noqa: E402

MODEL = os.environ.get("MANITO_GGUF", f"{HOME}/models/qwen3.8-27b/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf")
FAST = {"iq4_xs", "iq3_s", "iq3_xxs"}
GENERIC = {"q4_k", "q6_k", "q2_k", "iq2_xxs", "iq2_xs", "iq2_s", "iq1_m"}
H, QKV, GDN, GATE, FFN, QG, KV, ATT, VOCAB = 5120, 10240, 6144, 48, 17408, 12288, 1024, 6144, 248320
SPLITS, PARTIAL_BYTES = int(os.environ.get("MANITO_SPLITS", "10")), 24768   # MANITO_SPLITS: experiment only (engine/build_serve_package.sh rewrites the config value to match)
# Lookup tables of the fast formats, packed into one 4096-byte buffer (kernels/tables/<fmt>.bin).
TABLES = {"iq3_s": (0, 2048), "iq3_xxs": (2048, 1024), "iq4_xs": (3072, 512)}
TABLES_BYTES = 4096
SKIP_CLASSES = {"bf16": "@manito_linear_bf16", "intlinear": "@manito_linear_i", "klinear": "@manito_linear_q", "linear": "@manito_linear_", "quant": "@ggml_quantize_", "gdn": "@qwen38_gdn_", "attention": "@qwen38_attention_",
                "norm": "@qwen38_rmsnorm_", "residual": "@qwen38_residual_add_", "swiglu": "@qwen38_swiglu_", "embedding": "@manito_embedding_"}
GDN_STATE_BYTES, CONV_BYTES = 3145728, 122880  # per GDN layer: recurrent state, convolution history
GDN_LAYER_BYTES = GDN_STATE_BYTES + CONV_BYTES  # both multiples of 256, packed back to back
CACHE_TOKEN_BYTES = 2048  # per token, per attention layer, for keys and again for values (F16)
KV_BITS = 0                # coded K/V cache (kernels/gen_kvq.py): 4, 5, 6 or 8 bits per number; 0 = F16 rows
KV_WORDS = {4: 144, 5: 176, 6: 208, 8: 272}     # 32-bit words per token record (gen_kvq.py words())
KVQ_KERNELS = {"@qwen38_attention_kv_prepare_decode(": "@manito_kvq_prepare_decode(", "@qwen38_attention_kv_prepare_prefill(": "@manito_kvq_prepare_prefill(", "@qwen38_attention_kv_prepare_prefill[": "@manito_kvq_prepare_prefill[",
               "@qwen38_attention_decode_split_matrix_partial(": "@manito_attention_decode_split_matrix_partial_kvq(", "@qwen38_attention_prefill_f16_matrix(": "@manito_attention_prefill_matrix_kvq(",
               "@qwen38_attention_prefill_f16_matrix[": "@manito_attention_prefill_matrix_kvq["}


KV_QUAD = False            # kernels/gen_kvq.py --quad: rows r .. r + 3 in one cache traversal (launched for r = 0 only)
KV_PAIR = False            # kernels/gen_kvq.py --pair: the generation kernel serves rows r and r + 1 in one cache traversal (launched for r = 0, 2 only)
KV_ROT = False             # the rotated coding of kernels/gen_kvq.py --rot (queries rotated before, outputs rotated back after the attention kernels)
ROT_DECLS = ("kernel.decl @manito_kvq_qprep(%token_count: index) launch(%token_count_l: index, %query: buffer, %gate: buffer, %gate_saved: buffer)",
             "kernel.decl @manito_kvq_post(%token_count: index) launch(%token_count_l: index, %gate_saved: buffer, %output: buffer)")


def kv_mode(bits=0, rot=False, pair=False, quad=False):
    """Call before any generator object is made: every cache view, cache size and K/V kernel name follows."""
    global KV_BITS, CACHE_TOKEN_BYTES, KV_ROT, KV_PAIR, KV_QUAD
    assert bits in (0, 4, 5, 6, 8), bits
    assert not rot or bits, "the rotated coding needs a coded cache"
    KV_BITS = bits; CACHE_TOKEN_BYTES = KV_WORDS[bits] * 4 if bits else 2048; KV_ROT = bool(rot); KV_PAIR = bool(pair); KV_QUAD = bool(quad)
    assert not quad or pair, "four rows per traversal builds on two"
    assert not pair or bits, "two rows per traversal exists only in the coded generation kernel"


def rot_before(count="%c1"):
    """after the query-prepare kernel (rotated coding only)"""
    return [f"  kernel.launch @manito_kvq_qprep[{count}]({count}, %query, %gate, %gate_saved) : [index](index, buffer, buffer, buffer)"] if KV_ROT else []


def rot_after(count="%c1"):
    """after the attention kernels wrote %attention_output (rotated coding only)"""
    return [f"  kernel.launch @manito_kvq_post[{count}]({count}, %gate_saved, %attention_output) : [index](index, buffer, buffer)"] if KV_ROT else []


def cache_view(cap):
    return f"view<{cap * KV_WORDS[KV_BITS]}xi32>" if KV_BITS else f"view<{cap * KV}xf16>"


def kv_names(text):
    if KV_BITS:
        for a, b in KVQ_KERNELS.items(): text = text.replace(a, b)
    return text


def q8_bytes(n):
    return n // 128 * 144


def is_attention(layer):
    return (layer + 1) % 4 == 0


class Gen:
    def __init__(self, a):
        self.a = a
        r = gguf.GGUFReader(MODEL)
        self.T = {t.name: t for t in r.tensors}
        self.decls = {}
        self.used_formats = set()
        self.tables_used = set()
        self.wname = {}
        self.tb = a.kernels == "tb"
        self.targ = ", %tables: buffer" if self.tb else ""   # extra launch argument of layer commands
        self.tpass, self.ttype = (", %tables", ", buffer") if self.tb else ("", "")
        self.table = []

    # ---- declarations (collected once) -------------------------------------------------
    def decl(self, text):
        self.decls[kv_names(text)] = True

    def fixed_decls(self):
        for d in ("kernel.decl @ggml_quantize_q8_1_x4_f32(%token_count0: index, %input_size0: index) launch(%token_count: index, %input_size: index, %input: buffer, %output: buffer)",
                  "kernel.decl @qwen38_rmsnorm_f32_decode() launch(%epsilon: f32, %input: buffer, %weight: buffer, %output: buffer)",
                  "kernel.decl @qwen38_residual_add_f32_decode() launch(%lhs: buffer, %rhs: buffer, %output: buffer)",
                  "kernel.decl @qwen38_swiglu_f32_decode() launch(%gate: buffer, %up: buffer, %output: buffer)",
                  "kernel.decl @qwen38_gdn_conv_prepare_decode() launch(%l2_epsilon: f32, %qkv_input: buffer, %conv_weight: buffer, %conv_history: buffer, %qkv_silu: buffer, %qk_inverse_norm: buffer)",
                  "kernel.decl @qwen38_gdn_recurrent_decode_x4() launch(%qkv_silu: buffer, %qk_inverse_norm: buffer, %alpha: buffer, %beta: buffer, %ssm_a: buffer, %dt_bias: buffer, %state: buffer, %raw_output: buffer)",
                  "kernel.decl @qwen38_gdn_norm_gate_decode() launch(%rms_epsilon: f32, %raw_output: buffer, %norm_weight: buffer, %z: buffer, %output: buffer)",
                  "kernel.decl @qwen38_attention_query_prepare_decode() launch(%epsilon: f32, %control: buffer, %query_gate_projection: buffer, %norm_weight: buffer, %query: buffer, %gate: buffer)",
                  "kernel.decl @qwen38_attention_kv_prepare_decode() launch(%epsilon: f32, %control: buffer, %key_projection: buffer, %value_projection: buffer, %norm_weight: buffer, %key_cache: buffer, %value_cache: buffer)",
                  "kernel.decl @qwen38_attention_decode_split_matrix_partial() launch(%token_count_data: index, %token_ordinal_data: index, %control_position_index_data: index, %control: buffer, %query: buffer, %key_cache: buffer, %value_cache: buffer, %partials: buffer)",
                  "kernel.decl @qwen38_attention_decode_split_reduce() launch(%token_count_data: index, %token_ordinal_data: index, %gate: buffer, %partials: buffer, %output: buffer)"):
            self.decl(d)
        if KV_ROT:
            for d in ROT_DECLS: self.decl(d)

    # ---- per-tensor facts ---------------------------------------------------------------
    def tensor(self, name, expect_shape):
        t = self.T[name]
        fmt, shape = t.tensor_type.name.lower(), [int(x) for x in t.shape]
        assert shape == list(expect_shape), (name, shape, expect_shape)
        nbytes = int(t.n_bytes)
        ty = f"view<{nbytes // 4}xf32>" if fmt == "f32" else f"view<{nbytes}xi8>"
        self.table.append({"tensor": name, "format": fmt, "shape": shape, "bytes": nbytes})
        return ty, fmt

    def param(self, var, name, shape):
        ty, fmt = self.tensor(name, shape)
        self.w[var] = (ty, fmt)
        self.wname[var] = name
        return f'  %{var} = command.parameter %parameters, "{name}" : {ty}'

    def linear(self, out, in_q8, in_f32, wvar, k, n):
        ty, fmt = self.w[wvar]
        name = self.wname[wvar]
        role = name.split(".")[2] if name.startswith("blk.") else name.split(".")[0]
        if self.a.linear_roles and role not in self.a.linear_roles:
            return f"  // (timing ablation) projection {name} left out"
        nbytes = int(self.T[name].n_bytes)
        if self.a.kernels == "probe" and not name.startswith("blk."):
            pass
        elif self.a.kernels == "probe" and nbytes >= 262144:
            assert nbytes <= 67108864, name
            self.decl("kernel.decl @manito_probe_read(%bytes: index) launch(%bytes_l: index, %weight: buffer, %output: buffer)")
            return (f"  %probe_size_{wvar} = index.constant {nbytes} : index\n" + self.alloca(f"probe_{wvar}", 262144) + "\n"
                    f"  kernel.launch @manito_probe_read[%probe_size_{wvar}](%probe_size_{wvar}, %{wvar}, %probe_{wvar}) : [index](index, {ty}, buffer)")
        elif self.a.kernels == "probe":
            return f"  // (probe) projection {name} too small to probe, left out"
        if fmt == "bf16":
            bk = "manito_linear_bf16_f32" + ("_v16" if self.a.bf16_kernel == "v16" else "")
            self.decl(f"kernel.decl @{bk}(%input_size: index, %output_size: index) launch(%input_size_l: index, %output_size_l: index, %input: buffer, %weight: buffer, %output: buffer)")
            if self.a.rows > 1:   # one launch per row (timing stand-in; same weight read each time)
                one = f"  kernel.launch @{bk}[%c{k}, %c{n}](%c{k}, %c{n}, %{in_f32}, %{wvar}, %{out}) : [index, index](index, index, buffer, {ty}, buffer)"
                return "\n".join([one] * self.a.rows)
            return f"  kernel.launch @{bk}[%c{k}, %c{n}](%c{k}, %c{n}, %{in_f32}, %{wvar}, %{out}) : [index, index](index, index, buffer, {ty}, buffer)"
        assert fmt in FAST | GENERIC, fmt
        self.used_formats.add(fmt)
        if self.a.kernels == "tb" and fmt in TABLES:
            N = self.a.rows
            kern = f"manito_linear_{fmt}_q8_1_x4_m{N}" + ("_r4" if N >= 4 else "") + "_tb"
            self.decl(f"kernel.decl @{kern}(%input_size: index, %output_size: index) launch(%input_size_l: index, %output_size_l: index, %q8_input: buffer, %weight: buffer, %output: buffer, %table: buffer)")
            self.tables_used.add(fmt)
            return f"  kernel.launch @{kern}[%c{k}, %c{n}](%c{k}, %c{n}, %{in_q8}, %{wvar}, %{out}, %table_{fmt}) : [index, index](index, index, buffer, {ty}, buffer, view<{TABLES[fmt][1]}xi8>)"
        kern = f"manito_linear_{fmt}_q8_1_x4_m{self.a.rows}"
        assert self.a.rows in (1, 2, 3, 4, 5, 8, 16) or fmt not in GENERIC, "generic formats have m1..m5, m8 and m16 only"
        self.decl(f"kernel.decl @{kern}(%input_size: index, %output_size: index) launch(%input_size_l: index, %output_size_l: index, %q8_input: buffer, %weight: buffer, %output: buffer)")
        return f"  kernel.launch @{kern}[%c{k}, %c{n}](%c{k}, %c{n}, %{in_q8}, %{wvar}, %{out}) : [index, index](index, index, buffer, {ty}, buffer)"

    ROWS = 1

    @classmethod
    def alloca(cls, var, nbytes):
        nbytes = nbytes * cls.ROWS
        return f"  %{var}_bytes = index.constant {nbytes} : offset\n  %{var} = buffer.alloca<global> align(256) %{var}_bytes : buffer"

    @staticmethod
    def consts(names):
        return "\n".join(f"  %c{n} = index.constant {n} : index" for n in sorted(set(names)))

    def quant(self, src, dst, n):
        if self.a.rows > 1:
            return (f"  %rows_{dst} = index.constant {self.a.rows} : index\n"
                    f"  kernel.launch @ggml_quantize_q8_1_x4_f32[%rows_{dst}, %c{n}](%rows_{dst}, %c{n}, %{src}, %{dst}) : [index, index](index, index, buffer, buffer)")
        return f"  kernel.launch @ggml_quantize_q8_1_x4_f32[%c1, %c{n}](%c1, %c{n}, %{src}, %{dst}) : [index, index](index, index, buffer, buffer)"

    def rms(self, src, wvar, dst):
        return f"  kernel.launch @qwen38_rmsnorm_f32_decode(%epsilon, %{src}, %{wvar}, %{dst}) : (f32, buffer, {self.w[wvar][0]}, buffer)"

    def table_views(self):
        if not self.tb:
            return []
        o = []
        for fmt, (off, size) in TABLES.items():
            o += [f"  %table_offset_{fmt} = index.constant {off} : offset",
                  f"  %table_{fmt} = buffer.view %tables[%table_offset_{fmt}] : buffer -> view<{size}xi8>"]
        return o

    def finish(self, lines):
        """Join a layer body; drop launches of ablated kernel classes (timing experiments only)."""
        text = kv_names("\n".join(lines))
        if self.a.skip:
            pats = [SKIP_CLASSES[x] for x in self.a.skip]
            if "attention" in self.a.skip: pats += ["@manito_attention_", "@manito_kvq_"]     # the coded-K/V kernels were renamed above (2026-11-21: without this the class was not removed in coded packages)
            text = "\n".join(l for l in text.split("\n") if not (l.lstrip().startswith("kernel.launch") and any(p in l for p in pats)))
        return text

    def ffn_tail(self, L):
        o = [self.alloca("post_normalized", H * 4), self.alloca("post_normalized_q8", q8_bytes(H)), self.alloca("ffn_gate", FFN * 4),
             self.alloca("ffn_up", FFN * 4), self.alloca("swiglu", FFN * 4), self.alloca("swiglu_q8", q8_bytes(FFN)), self.alloca("ffn_output", H * 4),
             self.rms("residual", "post_norm", "post_normalized"), self.quant("post_normalized", "post_normalized_q8", H),
             self.linear("ffn_gate", "post_normalized_q8", "post_normalized", "w_gate", H, FFN),
             self.linear("ffn_up", "post_normalized_q8", "post_normalized", "w_up", H, FFN),
             "  kernel.launch @qwen38_swiglu_f32_decode(%ffn_gate, %ffn_up, %swiglu) : (buffer, buffer, buffer)",
             self.quant("swiglu", "swiglu_q8", FFN),
             self.linear("ffn_output", "swiglu_q8", "swiglu", "w_down", FFN, H),
             "  kernel.launch @qwen38_residual_add_f32_decode(%residual, %ffn_output, %residual) : (buffer, buffer, buffer)", "  command.return", "}"]
        return o

    def common_params(self, L):
        return [self.param("attn_norm", f"blk.{L}.attn_norm.weight", (H,)), self.param("post_norm", f"blk.{L}.post_attention_norm.weight", (H,)),
                self.param("w_gate", f"blk.{L}.ffn_gate.weight", (H, FFN)), self.param("w_up", f"blk.{L}.ffn_up.weight", (H, FFN)),
                self.param("w_down", f"blk.{L}.ffn_down.weight", (FFN, H))]

    def gdn_layer(self, L, ordinal):
        self.w = {}
        o = [f"// Gated DeltaNet layer {L} (recurrent slot {ordinal}).",
             f"command.def public @manito_layer_decode_L{L}() launch(%parameters: buffer, %residual: buffer, %control: buffer, %gdn_state: buffer, %attention_cache: buffer{self.targ}) {{",
             "  %c1 = index.constant 1 : index", self.consts([H, QKV, GDN, GATE, FFN]), "  %epsilon = scalar.constant 9.9999999999999995e-07 : f32"] + self.table_views()
        o += self.common_params(L)
        o += [self.param("w_qkv", f"blk.{L}.attn_qkv.weight", (H, QKV)), self.param("w_z", f"blk.{L}.attn_gate.weight", (H, GDN)),
              self.param("w_alpha", f"blk.{L}.ssm_alpha.weight", (H, GATE)), self.param("w_beta", f"blk.{L}.ssm_beta.weight", (H, GATE)),
              self.param("w_out", f"blk.{L}.ssm_out.weight", (GDN, H)), self.param("ssm_a", f"blk.{L}.ssm_a", (GATE,)),
              self.param("dt_bias", f"blk.{L}.ssm_dt.bias", (GATE,)), self.param("conv_w", f"blk.{L}.ssm_conv1d.weight", (4, QKV)),
              self.param("ssm_norm", f"blk.{L}.ssm_norm.weight", (128,)),
              f"  %state_offset = index.constant {ordinal * GDN_LAYER_BYTES} : offset",
              f"  %conv_offset = index.constant {ordinal * GDN_LAYER_BYTES + GDN_STATE_BYTES} : offset",
              "  %state = buffer.view %gdn_state[%state_offset] : buffer -> view<786432xf32>",
              "  %conv_history = buffer.view %gdn_state[%conv_offset] : buffer -> view<30720xf32>",
              self.alloca("normalized", H * 4), self.alloca("normalized_q8", q8_bytes(H)), self.alloca("qkv", QKV * 4), self.alloca("z", GDN * 4),
              self.alloca("alpha", GATE * 4), self.alloca("beta", GATE * 4), self.alloca("qkv_silu", QKV * 4), self.alloca("qk_inverse_norm", 128),
              self.alloca("raw_gdn", GDN * 4), self.alloca("gated_gdn", GDN * 4), self.alloca("gated_gdn_q8", q8_bytes(GDN)), self.alloca("attention_output", H * 4),
              self.rms("residual", "attn_norm", "normalized"), self.quant("normalized", "normalized_q8", H),
              self.linear("qkv", "normalized_q8", "normalized", "w_qkv", H, QKV), self.linear("z", "normalized_q8", "normalized", "w_z", H, GDN),
              self.linear("alpha", "normalized_q8", "normalized", "w_alpha", H, GATE), self.linear("beta", "normalized_q8", "normalized", "w_beta", H, GATE),
              f"  kernel.launch @qwen38_gdn_conv_prepare_decode(%epsilon, %qkv, %conv_w, %conv_history, %qkv_silu, %qk_inverse_norm) : (f32, buffer, {self.w['conv_w'][0]}, view<30720xf32>, buffer, buffer)",
              f"  kernel.launch @qwen38_gdn_recurrent_decode_x4(%qkv_silu, %qk_inverse_norm, %alpha, %beta, %ssm_a, %dt_bias, %state, %raw_gdn) : (buffer, buffer, buffer, buffer, {self.w['ssm_a'][0]}, {self.w['dt_bias'][0]}, view<786432xf32>, buffer)",
              f"  kernel.launch @qwen38_gdn_norm_gate_decode(%epsilon, %raw_gdn, %ssm_norm, %z, %gated_gdn) : (f32, buffer, {self.w['ssm_norm'][0]}, buffer, buffer)",
              self.quant("gated_gdn", "gated_gdn_q8", GDN),
              self.linear("attention_output", "gated_gdn_q8", "gated_gdn", "w_out", GDN, H),
              "  kernel.launch @qwen38_residual_add_f32_decode(%residual, %attention_output, %residual) : (buffer, buffer, buffer)"]
        return self.finish(o + self.ffn_tail(L))

    def attention_layer(self, L, ordinal):
        self.w = {}
        cap = self.a.cache_capacity
        cache_bytes = cap * CACHE_TOKEN_BYTES
        cache_ty = cache_view(cap)
        o = [f"// Full-attention layer {L} (cache slot {ordinal}, capacity {cap} tokens).",
             f"command.def public @manito_layer_decode_L{L}() launch(%parameters: buffer, %residual: buffer, %control: buffer, %gdn_state: buffer, %attention_cache: buffer{self.targ}) {{",
             "  %c0 = index.constant 0 : index", "  %c1 = index.constant 1 : index", self.consts([H, QG, KV, ATT, FFN]),
             "  %epsilon = scalar.constant 9.9999999999999995e-07 : f32"] + self.table_views()
        o += self.common_params(L)
        o += [self.param("w_q", f"blk.{L}.attn_q.weight", (H, QG)), self.param("w_k", f"blk.{L}.attn_k.weight", (H, KV)),
              self.param("w_v", f"blk.{L}.attn_v.weight", (H, KV)), self.param("w_o", f"blk.{L}.attn_output.weight", (ATT, H)),
              self.param("q_norm", f"blk.{L}.attn_q_norm.weight", (256,)), self.param("k_norm", f"blk.{L}.attn_k_norm.weight", (256,)),
              f"  %key_offset = index.constant {ordinal * 2 * cache_bytes} : offset",
              f"  %value_offset = index.constant {ordinal * 2 * cache_bytes + cache_bytes} : offset",
              f"  %key_cache = buffer.view %attention_cache[%key_offset] : buffer -> {cache_ty}",
              f"  %value_cache = buffer.view %attention_cache[%value_offset] : buffer -> {cache_ty}",
              self.alloca("normalized", H * 4), self.alloca("normalized_q8", q8_bytes(H)), self.alloca("query_gate", QG * 4), self.alloca("key", KV * 4),
              self.alloca("value", KV * 4), self.alloca("query", ATT * 4), self.alloca("gate", ATT * 4), self.alloca("partials", SPLITS * PARTIAL_BYTES),
              self.alloca("attention_output", ATT * 4), self.alloca("attention_output_q8", q8_bytes(ATT)), self.alloca("projected_attention", H * 4)] + ([self.alloca("gate_saved", ATT * 4)] if KV_ROT else []) + [
              self.rms("residual", "attn_norm", "normalized"), self.quant("normalized", "normalized_q8", H),
              self.linear("query_gate", "normalized_q8", "normalized", "w_q", H, QG), self.linear("key", "normalized_q8", "normalized", "w_k", H, KV),
              self.linear("value", "normalized_q8", "normalized", "w_v", H, KV),
              f"  kernel.launch @qwen38_attention_query_prepare_decode(%epsilon, %control, %query_gate, %q_norm, %query, %gate) : (f32, buffer, buffer, {self.w['q_norm'][0]}, buffer, buffer)"] + rot_before() + [
              f"  kernel.launch @qwen38_attention_kv_prepare_decode(%epsilon, %control, %key, %value, %k_norm, %key_cache, %value_cache) : (f32, buffer, buffer, buffer, {self.w['k_norm'][0]}, {cache_ty}, {cache_ty})",
              f"  kernel.launch @qwen38_attention_decode_split_matrix_partial(%c1, %c0, %c0, %control, %query, %key_cache, %value_cache, %partials) : (index, index, index, buffer, buffer, {cache_ty}, {cache_ty}, buffer)",
              "  kernel.launch @qwen38_attention_decode_split_reduce(%c1, %c0, %gate, %partials, %attention_output) : (index, index, buffer, buffer, buffer)"] + rot_after() + [
              self.quant("attention_output", "attention_output_q8", ATT),
              self.linear("projected_attention", "attention_output_q8", "attention_output", "w_o", ATT, H),
              "  kernel.launch @qwen38_residual_add_f32_decode(%residual, %projected_attention, %residual) : (buffer, buffer, buffer)"]
        return self.finish(o + self.ffn_tail(L))

    def header(self, title):
        return f"// GENERATED by engine/gen_model.py from {os.path.basename(MODEL)} - do not edit.\n// {title}\n\n"

    def build(self):
        a = self.a
        os.makedirs(a.out, exist_ok=True)
        self.fixed_decls()
        layers, n_gdn, n_att = [], 0, 0
        for L in range(a.layers):
            if is_attention(L):
                layers.append(self.attention_layer(L, n_att)); n_att += 1
            else:
                layers.append(self.gdn_layer(L, n_gdn)); n_gdn += 1
        open(f"{a.out}/manito_layers.loom", "w").write(self.header(f"{a.layers} decode layer commands ({n_gdn} Gated DeltaNet, {n_att} attention).")
                                                       + "\n\n".join(self.decls) + "\n\n" + "\n\n".join(layers) + "\n")
        # ---- model commands ----------------------------------------------------------------
        self.w = {}
        layer_decl = "\n\n".join(f"command.decl @manito_layer_decode_L{L}() launch(%parameters: buffer, %residual: buffer, %control: buffer, %gdn_state: buffer, %attention_cache: buffer{self.targ})" for L in range(a.layers))
        embd = self.param("token_embd", "token_embd.weight", (H, VOCAB))
        assert self.w["token_embd"][1] == "iq2_s", self.w["token_embd"]
        launches = "\n".join(f"  command.launch @manito_layer_decode_L{L}(%parameters, %residual, %control, %gdn_state, %attention_cache{self.tpass}) : (buffer, buffer, buffer, buffer, buffer{self.ttype})" for L in range(a.layers))
        embd_launch = self.finish([f"  kernel.launch @manito_embedding_iq2_s_one(%token_index, %token_capacity, %token_ids, %token_embd, %residual) : (index, index, buffer, {self.w['token_embd'][0]}, buffer)"])
        out_norm = self.param("output_norm", "output_norm.weight", (H,))
        out_w = self.param("w_output", "output.weight", (H, VOCAB))
        head_linear = self.linear("logits", "normalized_q8", "normalized", "w_output", H, VOCAB)
        head_decls = [d for d in self.decls if "manito_linear_" + self.w["w_output"][1] in d]
        model = (self.header("Per-token decode body and output head.")
                 + "kernel.decl @manito_embedding_iq2_s_one() launch(%token_index: index, %token_capacity: index, %token_ids: buffer, %weight: buffer, %output: buffer)\n\n"
                 + "kernel.decl @ggml_quantize_q8_1_x4_f32(%token_count0: index, %input_size0: index) launch(%token_count: index, %input_size: index, %input: buffer, %output: buffer)\n\n"
                 + "kernel.decl @qwen38_rmsnorm_f32_decode() launch(%epsilon: f32, %input: buffer, %weight: buffer, %output: buffer)\n\n"
                 + "\n\n".join(head_decls) + "\n\n" + layer_decl + f"""

// One token through the whole body: embedding lookup of token_ids[token_index], then every
// layer in order. `control` holds the token position; `gdn_state` and `attention_cache`
// persist across tokens of one sequence. The residual row is overwritten.
command.def public @manito_decode_token(%token_index: index, %token_capacity: index) launch(%parameters: buffer, %token_ids: buffer, %control: buffer, %gdn_state: buffer, %attention_cache: buffer, %residual: buffer{self.targ}) where [range(%token_index, 0, 4095), range(%token_capacity, 1, 4096)] {{
{embd}
{embd_launch}
{launches}
  command.return
}}

// Final RMS norm of the residual row into `normalized` (5120 F32).
command.def public @manito_output_norm() launch(%parameters: buffer, %residual: buffer, %normalized: buffer) {{
  %epsilon = scalar.constant 9.9999999999999995e-07 : f32
{out_norm}
  kernel.launch @qwen38_rmsnorm_f32_decode(%epsilon, %residual, %output_norm, %normalized) : (f32, buffer, {self.w['output_norm'][0]}, buffer)
  command.return
}}

// Vocabulary projection of one normalized row: {VOCAB} F32 logits.
command.def public @manito_output_head() launch(%parameters: buffer, %normalized: buffer, %logits: buffer) {{
  %c1 = index.constant 1 : index
  %c{H} = index.constant {H} : index
  %c{VOCAB} = index.constant {VOCAB} : index
{out_w}
{self.alloca("normalized_q8", q8_bytes(H))}
{self.quant("normalized", "normalized_q8", H)}
{head_linear}
  command.return
}}
""")
        open(f"{a.out}/manito_model.loom", "w").write(model)
        # ---- temporary verification wrapper ------------------------------------------------
        T = a.tokens
        gdn_bytes = max(n_gdn, 1) * GDN_LAYER_BYTES
        cache_bytes = max(n_att, 1) * 2 * a.cache_capacity * CACHE_TOKEN_BYTES
        dims = T * H + VOCAB
        per_token = ""
        for t in range(T):
            per_token += f"""  %t{t} = index.constant {t} : index
  kernel.launch @manito_set_control(%t{t}, %control) : (index, buffer)
  command.launch @manito_decode_token[%t{t}, %tokens](%parameters, %input, %control, %gdn_state, %attention_cache, %residual{self.tpass}) : [index, index](buffer, buffer, buffer, buffer, buffer, buffer{self.ttype})
  command.launch @manito_output_norm(%parameters, %residual, %normalized) : (buffer, buffer, buffer)
  %row{t} = index.constant {t * H} : index
  kernel.launch @manito_copy_f32[%c{H}](%c{H}, %row{t}, %dims, %normalized, %output) : [index](index, index, index, buffer, buffer)
"""
        tables_setup = (self.alloca("tables", TABLES_BYTES) + "\n  kernel.launch @manito_fill_tables(%tables) : (buffer)\n") if self.tb else ""
        if self.tb:
            blob = bytearray(TABLES_BYTES)
            for fmt, (off, size) in TABLES.items():
                data = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels", "tables", f"{fmt}.bin"), "rb").read()
                assert len(data) == size, (fmt, len(data)); blob[off:off + size] = data
            open(f"{a.out}/manito_tables.loom", "w").write(self.header("Lookup tables of the fast formats, written once into a device buffer.") + f"""// Copies the {TABLES_BYTES}-byte packed table image ({", ".join(f"{k} at {v[0]}" for k, v in TABLES.items())}) into `tables`.
// The linear kernels then address their table through a kernel argument (one instruction)
// instead of a code-embedded constant. A chat server fills this once at start-up.
kernel.def export("manito_fill_tables") @manito_fill_tables() {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tables: buffer) {{
  %origin = index.constant 0 : offset
  %c16 = index.constant 16 : index
  %image = buffer.constant align(16) bytes("{blob.hex()}") : buffer
  %source = buffer.view %image[%origin] : buffer -> view<{TABLES_BYTES}xi8>
  %target = buffer.view %tables[%origin] : buffer -> view<{TABLES_BYTES}xi8>
  %item = kernel.workitem.id<x> : index
  %first = index.mul %item, %c16 : index
  %values = vector.load %source[%first] : view<{TABLES_BYTES}xi8> -> vector<16xi8>
  vector.store %values, %target[%first] : vector<16xi8>, view<{TABLES_BYTES}xi8>
  kernel.return
}}
""")
        check = (self.header(f"TEMPORARY verification wrapper: {T} tokens in one command for the finite check service.")
                 + "kernel.decl @manito_zero_f32(%count: index) launch(%count_l: index, %storage: buffer)\n\n"
                 + "kernel.decl @manito_set_control() launch(%position: index, %control: buffer)\n\n"
                 + "kernel.decl @manito_copy_f32(%count: index) launch(%count_l: index, %target_first: index, %target_capacity: index, %source: buffer, %target: buffer)\n\n"
                 + f"command.decl @manito_decode_token(%token_index: index, %token_capacity: index) launch(%parameters: buffer, %token_ids: buffer, %control: buffer, %gdn_state: buffer, %attention_cache: buffer, %residual: buffer{self.targ}) where [range(%token_index, 0, 4095), range(%token_capacity, 1, 4096)]\n\n"
                 + ("kernel.decl @manito_fill_tables() launch(%tables: buffer)\n\n" if self.tb else "")
                 + "command.decl @manito_output_norm() launch(%parameters: buffer, %residual: buffer, %normalized: buffer)\n\n"
                 + "command.decl @manito_output_head() launch(%parameters: buffer, %normalized: buffer, %logits: buffer)\n\n"
                 + f"""// input: {T} I32 token ids. output: {T} x {H} F32 (final normalized hidden state of every
// token, in order) followed by {VOCAB} F32 logits of the last token = {dims} F32.
// Recurrent state starts at zero on every request (no session); positions are 0..{T - 1}.
command.def public @manito_check() launch(%parameters: buffer, %input: buffer, %output: buffer) {{
  %tokens = index.constant {T} : index
  %dims = index.constant {dims} : index
  %c{H} = index.constant {H} : index
  %c{VOCAB} = index.constant {VOCAB} : index
  %gdn_words = index.constant {gdn_bytes // 4} : index
{self.alloca("gdn_state", gdn_bytes)}
{self.alloca("attention_cache", cache_bytes)}
{self.alloca("control", 256)}
{self.alloca("residual", H * 4)}
{self.alloca("normalized", H * 4)}
{self.alloca("logits", VOCAB * 4)}
{tables_setup}  kernel.launch @manito_zero_f32[%gdn_words](%gdn_words, %gdn_state) : [index](index, buffer)
{per_token}  command.launch @manito_output_head(%parameters, %normalized, %logits) : (buffer, buffer, buffer)
  %logit_row = index.constant {T * H} : index
  kernel.launch @manito_copy_f32[%c{VOCAB}](%c{VOCAB}, %logit_row, %dims, %logits, %output) : [index](index, index, index, buffer, buffer)
  command.return
}}
""")
        open(f"{a.out}/manito_check.loom", "w").write(check)
        fmts = sorted(self.used_formats)
        weights_bytes = sum(r["bytes"] for r in {r["tensor"]: r for r in self.table}.values())
        json.dump({"layers": a.layers, "gdn_layers": n_gdn, "attention_layers": n_att, "tokens": T, "dims": dims, "cache_capacity": a.cache_capacity, "rows": a.rows, "kernels": a.kernels, "bf16_kernel": a.bf16_kernel, "skip": a.skip, "linear_roles": a.linear_roles,
                   "formats": fmts, "gdn_state_bytes": gdn_bytes, "attention_cache_bytes": cache_bytes, "referenced_weight_bytes": weights_bytes,
                   "tensors": self.table}, open(f"{a.out}/manifest.json", "w"), indent=1)
        print(f"{a.layers} layers ({n_gdn} GDN + {n_att} attention), {T} tokens, {dims} outputs; formats {fmts}")
        print(f"referenced weights {weights_bytes / 1e9:.2f} GB, GDN state {gdn_bytes / 1e6:.0f} MB, attention cache {cache_bytes / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=64, help="number of leading layers (64 = whole model)")
    ap.add_argument("--tokens", type=int, default=4, help="tokens per request in the temporary check wrapper")
    ap.add_argument("--cache-capacity", type=int, default=256, help="attention cache capacity in tokens")
    ap.add_argument("--rows", type=int, default=1, choices=[1, 2, 3, 4, 5, 6, 8],
                    help="TIMING ONLY when > 1 (use with --kernels tb and --skip of everything but linear/quant): every projection "
                         "and Q8 conversion runs on N activation rows at once (MTP verify shape) with the stage-2 multi-token kernels")
    ap.add_argument("--linear-roles", default="", help="TIMING ABLATION ONLY: keep only the projections whose tensor role is listed "
                                                       "(e.g. ffn_gate,ffn_up,ffn_down); others are left out")
    ap.add_argument("--kernels", choices=["m1", "tb", "probe"], default="m1",
                    help="m1 = verified baseline (lookup table embedded in the code); tb = same schedule with the table passed "
                         "as a buffer (stage-2 best for 1 token) for iq4_xs/iq3_s/iq3_xxs; probe = TIMING ONLY, every "
                         "projection replaced by a plain streaming read of its weight bytes (kernels/probe/read_probe.loom)")
    ap.add_argument("--bf16-kernel", choices=["scalar", "v16"], default="v16",
                    help="BF16 projections (ssm_alpha/beta): v16 = 16 elements per lane per step (verified 2026-11-19, 9 percent faster whole model); "
                         "scalar = first verified version (tag m3-whole-model-verified-2026-11-19)")
    ap.add_argument("--skip", default="", help="TIMING ABLATION ONLY (wrong values): comma list of kernel classes to leave out: "
                                               + ",".join(SKIP_CLASSES))
    a = ap.parse_args()
    Gen.ROWS = a.rows
    a.skip = [x for x in a.skip.split(",") if x]
    a.linear_roles = [x for x in a.linear_roles.split(",") if x]
    assert all(x in SKIP_CLASSES for x in a.skip), a.skip
    Gen(a).build()


if __name__ == "__main__":
    main()
