#!/usr/bin/env python3
"""Generate the N-row pass of our model: one traversal of all weights for N consecutive tokens.

This is the shape MTP verification and short prefill need. The structure mirrors the small-batch
("cohort") path of hrx-loom-library model/Qwen/Qwen3.8-27B/program/{gdn,attention}_layer_prefill.loom:
F32 residual rows, Q8_1 x4 activations, integer linear kernels, and Loom's own row-parallel
state kernels (convolution, recurrence, normalization, attention preparation, per-row split
attention). Only the projections differ: every tensor uses OUR multi-token kernel for its
GGUF format (stage-2 kernels: _mN_tb / _mN_r4_tb for iq4_xs/iq3_s/iq3_xxs, _mN otherwise).
engine/gen_model.py (the verified one-token generator) is imported, not modified.

REUSABLE: <out>/manito_layers.loom (@manito_layer_rows_L<n>), <out>/manito_model.loom
          (@manito_decode_rows[token_first], @manito_output_norm_rows, @manito_output_head_rows)
TEMPORARY: <out>/manito_check.loom (@manito_check for the finite check service): TOKENS tokens in
          TOKENS/N passes; same response layout as the one-token wrapper, so tools/compare_check.py
          and the llama.cpp references apply unchanged.

  python3 -I engine/gen_rows.py --out build/x/src --tokens 4 --rows 4 [--head last|every|none] [--skip classes]
"""
import argparse, json, os, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_model as G  # noqa: E402
from gen_model import (H, QKV, GDN, GATE, FFN, QG, KV, ATT, VOCAB, SPLITS, PARTIAL_BYTES, GDN_STATE_BYTES, CONV_BYTES,  # noqa: E402
                       GDN_LAYER_BYTES, TABLES, TABLES_BYTES, SKIP_CLASSES, q8_bytes, is_attention)

BUF5, BUF7 = ", ".join(["buffer"] * 5), ", ".join(["buffer"] * 7)
TRANSITION_BYTES = 165376  # per Gated DeltaNet layer: 4 rows x (10240 qkv + 48 alpha + 48 beta) F32
TRACE_SLOTS = 129   # embedding + (after mixer, after layer) x 64
LAYER_ARGS = "%parameters: buffer, %residual: buffer, %control: buffer, %gdn_state: buffer, %attention_cache: buffer, %tables: buffer"


class RowsGen(G.Gen):
    def __init__(self, a):
        G.Gen.ROWS = 1
        super().__init__(a)
        self.N = a.rows
        # tag: part of the command names, so that passes of different row counts can live in one package
        self.tag = getattr(a, "tag", "rows")
        # verify = MTP verification traversal: the recurrent state is read but not advanced, and each
        # Gated DeltaNet layer records its 4-row transition inputs (qkv, alpha, beta) into `capture`
        # (hrx-loom-library layout: 41344 F32 per layer) for the accepted-prefix commit afterwards.
        self.verify = getattr(a, "verify", False)
        # 4 rows use the official capture kernel (the verified window). Other row counts (WIDE windows, engine/gen_serve.py
        # --wide-rows) record the same three inputs with plain copies, in the same order: N x (qkv, alpha, beta).
        assert not self.verify or self.N in (4, 8, 16, 32, 64)
        self.transition_bytes = self.N * (QKV + 2 * GATE) * 4
        assert self.N != 4 or self.transition_bytes == TRANSITION_BYTES
        # trace (VERIFICATION ONLY, accuracy analysis): row a.trace_row (default 0) of the residual stream is copied into `trace` after the
        # embedding (slot 0), after every layer's mixer (slot 1 + 2 L) and after every layer (slot 2 + 2 L);
        # TRACE_SLOTS x H F32. Costs time; never part of a production package.
        self.trace = getattr(a, "trace", False)
        self.trace_slot = 0
        self.trace_row = getattr(a, "trace_row", 0)
        self.layer_args = LAYER_ARGS + (", %capture: buffer" if self.verify else "") + (", %trace: buffer" if self.trace else "")
        self.layer_pass = "%parameters, %residual, %control, %gdn_state, %attention_cache, %tables" + (", %capture" if self.verify else "") + (", %trace" if self.trace else "")
        self.layer_types = ", ".join(["buffer"] * ((7 if self.verify else 6) + (1 if self.trace else 0)))

    def rows_decls(self):
        for d in (
            "kernel.decl @qwen38_rmsnorm_f32_prefill(%token_count: index) launch(%token_count_l: index, %epsilon: f32, %input: buffer, %weight: buffer, %output: buffer)",
            "kernel.decl @qwen38_residual_add_f32_prefill(%token_count: index) launch(%token_count_l: index, %lhs: buffer, %rhs: buffer, %output: buffer)",
            "kernel.decl @qwen38_swiglu_f32_prefill(%token_count: index) launch(%token_count_l: index, %gate: buffer, %up: buffer, %output: buffer)",
            "kernel.decl @qwen38_gdn_snapshot_history() launch(%history: buffer, %snapshot: buffer)",
            "kernel.decl @qwen38_gdn_conv_prepare_prefill_parallel(%token_count: index) launch(%token_count_data: buffer, %l2_epsilon: f32, %qkv_input: buffer, %conv_weight: buffer, %prior_history: buffer, %conv_history: buffer, %qkv_silu: buffer, %qk_inverse_norm: buffer)",
            "kernel.decl @qwen38_gdn_recurrent_prefill(%token_count: index) launch(%token_count_data: buffer, %qkv_silu: buffer, %qk_inverse_norm: buffer, %alpha: buffer, %beta: buffer, %ssm_a: buffer, %dt_bias: buffer, %state: buffer, %raw_output: buffer)",
            "kernel.decl @qwen38_gdn_norm_gate_prefill(%live_rows: index) launch(%token_capacity: index, %control: buffer, %rms_epsilon: f32, %raw_output: buffer, %norm_weight: buffer, %z: buffer, %output: buffer)",
            "kernel.decl @qwen38_attention_query_prepare_prefill(%token_count: index) launch(%control: buffer, %epsilon: f32, %query_gate_projection: buffer, %norm_weight: buffer, %query: buffer, %gate: buffer)",
            "kernel.decl @qwen38_attention_kv_prepare_prefill(%token_count: index) launch(%control: buffer, %epsilon: f32, %key_projection: buffer, %value_projection: buffer, %norm_weight: buffer, %key_cache: buffer, %value_cache: buffer)",
            "kernel.decl @qwen38_attention_decode_split_matrix_partial() launch(%token_count_data: index, %token_ordinal_data: index, %control_position_index_data: index, %control: buffer, %query: buffer, %key_cache: buffer, %value_cache: buffer, %partials: buffer)",
            "kernel.decl @qwen38_attention_decode_split_reduce() launch(%token_count_data: index, %token_ordinal_data: index, %gate: buffer, %partials: buffer, %output: buffer)",
            "kernel.decl @ggml_quantize_q8_1_x4_f32(%token_count0: index, %input_size0: index) launch(%token_count: index, %input_size: index, %input: buffer, %output: buffer)",
        ):
            self.decl(d)
        if G.KV_ROT:
            for d in G.ROT_DECLS: self.decl(d)
        if self.trace or (self.verify and self.N != 4):
            self.decl("kernel.decl @manito_copy_f32(%count: index) launch(%count_l: index, %target_first: index, %target_capacity: index, %source: buffer, %target: buffer)")
        if self.verify:
            for d in (
                "kernel.decl @qwen38_gdn_conv_prepare_prefill_parallel_read_only(%token_count: index) launch(%token_count_data: buffer, %l2_epsilon: f32, %qkv_input: buffer, %conv_weight: buffer, %conv_history: buffer, %qkv_silu: buffer, %qk_inverse_norm: buffer)",
                "kernel.decl @qwen38_gdn_recurrent_prefill_read_only(%token_count: index) launch(%token_count_data: buffer, %qkv_silu: buffer, %qk_inverse_norm: buffer, %alpha: buffer, %beta: buffer, %ssm_a: buffer, %dt_bias: buffer, %state: buffer, %raw_output: buffer)",
                "kernel.decl @qwen38_gdn_capture_transition_depth4() launch(%qkv: buffer, %alpha: buffer, %beta: buffer, %transition: buffer)",
            ):
                self.decl(d)

    # BF16 projections (alpha/beta): our kernel handles one row; launch it per row on row views.
    def linear(self, out, in_q8, in_f32, wvar, k, n):
        ty, fmt = self.w[wvar]
        if fmt != "bf16" and getattr(self.a, "wide", False) and (self.N in (16, 32) or self.N in (64, 128, 256) and self.a.wide == 2) and n % 64 == 0 and k % 256 == 0 and n <= 32768:
            # WIDE kernels (kernels/gen_wide.py): 16 or 32 rows through F16 matrix instructions, F32 activations in.
            self.used_formats.add(fmt)
            if self.a.wide == 2 and n % 256 == 0:
                # second structure: 256 channels per workgroup, activations as F16 from a buffer converted once per input
                if getattr(self, "_f16_for", None) is not self.w:
                    self._f16_for, self._f16 = self.w, set()
                pre = ""
                if in_f32 not in self._f16:
                    self._f16.add(in_f32)
                    conv = "manito_f32_to_f16" if self.N * k <= 4194304 else "manito_f32_to_f16_big"   # kernels/util_wide.loom: the same kernel with a larger limit
                    self.decl(f"kernel.decl @{conv}(%count: index) launch(%count_l: index, %source: buffer, %target: buffer)")
                    pre = (G.Gen.alloca(f"{in_f32}_f16", self.N * k * 2) + f"\n  %{in_f32}_f16_count = index.constant {self.N * k} : index\n"
                           f"  kernel.launch @{conv}[%{in_f32}_f16_count](%{in_f32}_f16_count, %{in_f32}, %{in_f32}_f16) : [index](index, buffer, buffer)\n")
                kern = f"manito_linear_{fmt}_f16_tile{self.N}"
                table = fmt in TABLES
                self.decl(f"kernel.decl @{kern}(%input_size: index, %output_size: index) launch(%input_size_l: index, %output_size_l: index, %input_f16: buffer, %weight: buffer, %output: buffer" + (", %table: buffer)" if table else ")"))
                if table:
                    self.tables_used.add(fmt)
                    return pre + f"  kernel.launch @{kern}[%c{k}, %c{n}](%c{k}, %c{n}, %{in_f32}_f16, %{wvar}, %{out}, %table_{fmt}) : [index, index](index, index, buffer, {ty}, buffer, view<{TABLES[fmt][1]}xi8>)"
                return pre + f"  kernel.launch @{kern}[%c{k}, %c{n}](%c{k}, %c{n}, %{in_f32}_f16, %{wvar}, %{out}) : [index, index](index, index, buffer, {ty}, buffer)"
            kern = f"manito_linear_{fmt}_f16_wide{self.N}"
            table = fmt in TABLES
            self.decl(f"kernel.decl @{kern}(%input_size: index, %output_size: index) launch(%input_size_l: index, %output_size_l: index, %input: buffer, %weight: buffer, %output: buffer" + (", %table: buffer)" if table else ")"))
            if table:
                self.tables_used.add(fmt)
                return f"  kernel.launch @{kern}[%c{k}, %c{n}](%c{k}, %c{n}, %{in_f32}, %{wvar}, %{out}, %table_{fmt}) : [index, index](index, index, buffer, {ty}, buffer, view<{TABLES[fmt][1]}xi8>)"
            return f"  kernel.launch @{kern}[%c{k}, %c{n}](%c{k}, %c{n}, %{in_f32}, %{wvar}, %{out}) : [index, index](index, index, buffer, {ty}, buffer)"
        if fmt != "bf16" and self.N > 16:
            return f"  // no {self.N}-row kernel for this projection ({wvar}: {k} -> {n}); the command that holds it is not launched in wide passes"
        if fmt != "bf16":
            return super().linear(out, in_q8, in_f32, wvar, k, n)
        if getattr(self.a, "bf16_rows", False):
            # one launch for all rows (kernels/linear/bf16_f32_rows.loom; bit-identical per row to the per-row launches below)
            self.decl("kernel.decl @manito_linear_bf16_f32_rows(%rows: index, %input_size: index, %output_size: index) launch(%rows_l: index, %input_size_l: index, %output_size_l: index, %input: buffer, %weight: buffer, %output: buffer)")
            return f"  kernel.launch @manito_linear_bf16_f32_rows[%cN, %c{k}, %c{n}](%cN, %c{k}, %c{n}, %{in_f32}, %{wvar}, %{out}) : [index, index, index](index, index, index, buffer, {ty}, buffer)"
        self.decl("kernel.decl @manito_linear_bf16_f32_v16(%input_size: index, %output_size: index) launch(%input_size_l: index, %output_size_l: index, %input: buffer, %weight: buffer, %output: buffer)")
        o = []
        for r in range(self.N):
            o += [f"  %{out}_in{r}_offset = index.constant {r * k * 4} : offset",
                  f"  %{out}_in{r} = buffer.view %{in_f32}[%{out}_in{r}_offset] : buffer -> view<{k}xf32>",
                  f"  %{out}_out{r}_offset = index.constant {r * n * 4} : offset",
                  f"  %{out}_out{r} = buffer.view %{out}[%{out}_out{r}_offset] : buffer -> view<{n}xf32>",
                  f"  kernel.launch @manito_linear_bf16_f32_v16[%c{k}, %c{n}](%c{k}, %c{n}, %{out}_in{r}, %{wvar}, %{out}_out{r}) : [index, index](index, index, view<{k}xf32>, {ty}, view<{n}xf32>)"]
        return "\n".join(o)

    def al(self, var, per_row):
        return G.Gen.alloca(var, per_row * self.N)

    def rms_rows(self, src, wvar, dst):
        return f"  kernel.launch @qwen38_rmsnorm_f32_prefill[%cN](%cN, %epsilon, %{src}, %{wvar}, %{dst}) : [index](index, f32, buffer, {self.w[wvar][0]}, buffer)"

    def add_rows(self, x):
        add = f"  kernel.launch @qwen38_residual_add_f32_prefill[%cN](%cN, %residual, %{x}, %residual) : [index](index, buffer, buffer, buffer)"
        if not self.trace:
            return add
        self.trace_slot += 1
        return add + "\n" + self.trace_copy(self.trace_slot)

    def trace_copy(self, slot):
        source, source_ty, view = "%residual", "buffer", ""
        if self.trace_row:
            source, source_ty = f"%trace_source{slot}", f"view<{H}xf32>"
            view = f"  %trace_source_offset{slot} = index.constant {self.trace_row * H * 4} : offset\n  {source} = buffer.view %residual[%trace_source_offset{slot}] : buffer -> {source_ty}\n"
        return (f"  %trace_first{slot} = index.constant {slot * H} : index\n  %trace_count{slot} = index.constant {H} : index\n  %trace_capacity{slot} = index.constant {TRACE_SLOTS * H} : index\n" + view
                + f"  kernel.launch @manito_copy_f32[%trace_count{slot}](%trace_count{slot}, %trace_first{slot}, %trace_capacity{slot}, {source}, %trace) : [index](index, index, index, {source_ty}, buffer)")

    def ffn_tail_rows(self):
        return [self.al("post_normalized", H * 4), self.al("post_normalized_q8", q8_bytes(H)), self.al("ffn_gate", FFN * 4), self.al("ffn_up", FFN * 4),
                self.al("swiglu", FFN * 4), self.al("swiglu_q8", q8_bytes(FFN)), self.al("ffn_output", H * 4),
                self.rms_rows("residual", "post_norm", "post_normalized"), self.quant("post_normalized", "post_normalized_q8", H),
                self.linear("ffn_gate", "post_normalized_q8", "post_normalized", "w_gate", H, FFN),
                self.linear("ffn_up", "post_normalized_q8", "post_normalized", "w_up", H, FFN),
                "  kernel.launch @qwen38_swiglu_f32_prefill[%cN](%cN, %ffn_gate, %ffn_up, %swiglu) : [index](index, buffer, buffer, buffer)",
                self.quant("swiglu", "swiglu_q8", FFN), self.linear("ffn_output", "swiglu_q8", "swiglu", "w_down", FFN, H),
                self.add_rows("ffn_output"), "  command.return", "}"]

    def head_lines(self, title, L, extra_consts):
        self.trace_slot = 2 * L
        return [f"// {title}", f"command.def public @manito_layer_{self.tag}_L{L}() launch({self.layer_args}) {{",
                "  %c0 = index.constant 0 : index", "  %c1 = index.constant 1 : index", f"  %cN = index.constant {self.N} : index",
                self.consts(extra_consts), "  %epsilon = scalar.constant 9.9999999999999995e-07 : f32"] + self.table_views()

    def gdn_layer_rows(self, L, ordinal):
        self.w = {}
        o = self.head_lines(f"Gated DeltaNet layer {L} (recurrent slot {ordinal}), {self.N} consecutive tokens.", L, [H, QKV, GDN, GATE, FFN])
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
              self.al("normalized", H * 4), self.al("normalized_q8", q8_bytes(H)), self.al("qkv", QKV * 4), self.al("z", GDN * 4),
              self.al("alpha", GATE * 4), self.al("beta", GATE * 4), G.Gen.alloca("prior_history", CONV_BYTES), self.al("qkv_silu", QKV * 4),
              G.Gen.alloca("qk_inverse_norm", 65536), self.al("raw_gdn", GDN * 4), self.al("gated_gdn", GDN * 4),
              self.al("gated_gdn_q8", q8_bytes(GDN)), self.al("attention_output", H * 4),
              self.rms_rows("residual", "attn_norm", "normalized"), self.quant("normalized", "normalized_q8", H),
              self.linear("qkv", "normalized_q8", "normalized", "w_qkv", H, QKV), self.linear("z", "normalized_q8", "normalized", "w_z", H, GDN),
              self.linear("alpha", "normalized_q8", "normalized", "w_alpha", H, GATE), self.linear("beta", "normalized_q8", "normalized", "w_beta", H, GATE),
              *self.state_lines(ordinal),
              f"  kernel.launch @qwen38_gdn_norm_gate_prefill[%cN](%cN, %control, %epsilon, %raw_gdn, %ssm_norm, %z, %gated_gdn) : [index](index, buffer, f32, buffer, {self.w['ssm_norm'][0]}, buffer, buffer)",
              self.quant("gated_gdn", "gated_gdn_q8", GDN),
              self.linear("attention_output", "gated_gdn_q8", "gated_gdn", "w_out", GDN, H), self.add_rows("attention_output")]
        return self.finish(o + self.ffn_tail_rows())

    def state_lines(self, ordinal):
        conv_ty, a_ty, dt_ty = self.w['conv_w'][0], self.w['ssm_a'][0], self.w['dt_bias'][0]
        if not self.verify:
            return ["  kernel.launch @qwen38_gdn_snapshot_history(%conv_history, %prior_history) : (view<30720xf32>, buffer)",
                    f"  kernel.launch @qwen38_gdn_conv_prepare_prefill_parallel[%cN](%control, %epsilon, %qkv, %conv_w, %prior_history, %conv_history, %qkv_silu, %qk_inverse_norm) : [index](buffer, f32, buffer, {conv_ty}, buffer, view<30720xf32>, buffer, buffer)",
                    f"  kernel.launch @qwen38_gdn_recurrent_prefill[%cN](%control, %qkv_silu, %qk_inverse_norm, %alpha, %beta, %ssm_a, %dt_bias, %state, %raw_gdn) : [index](buffer, buffer, buffer, buffer, buffer, {a_ty}, {dt_ty}, view<786432xf32>, buffer)"]
        if self.N != 4:
            N, per = self.N, self.N * (QKV + 2 * GATE)
            return [f"  %capture_qkv_count = index.constant {N * QKV} : index", f"  %capture_gate_count = index.constant {N * GATE} : index",
                    f"  %capture_total = index.constant {48 * per} : index", f"  %capture_qkv_first = index.constant {ordinal * per} : index",
                    f"  %capture_alpha_first = index.constant {ordinal * per + N * QKV} : index", f"  %capture_beta_first = index.constant {ordinal * per + N * QKV + N * GATE} : index",
                    "  kernel.launch @manito_copy_f32[%capture_qkv_count](%capture_qkv_count, %capture_qkv_first, %capture_total, %qkv, %capture) : [index](index, index, index, buffer, buffer)",
                    "  kernel.launch @manito_copy_f32[%capture_gate_count](%capture_gate_count, %capture_alpha_first, %capture_total, %alpha, %capture) : [index](index, index, index, buffer, buffer)",
                    "  kernel.launch @manito_copy_f32[%capture_gate_count](%capture_gate_count, %capture_beta_first, %capture_total, %beta, %capture) : [index](index, index, index, buffer, buffer)",
                    f"  kernel.launch @qwen38_gdn_conv_prepare_prefill_parallel_read_only[%cN](%control, %epsilon, %qkv, %conv_w, %conv_history, %qkv_silu, %qk_inverse_norm) : [index](buffer, f32, buffer, {conv_ty}, view<30720xf32>, buffer, buffer)",
                    f"  kernel.launch @qwen38_gdn_recurrent_prefill_read_only[%cN](%control, %qkv_silu, %qk_inverse_norm, %alpha, %beta, %ssm_a, %dt_bias, %state, %raw_gdn) : [index](buffer, buffer, buffer, buffer, buffer, {a_ty}, {dt_ty}, view<786432xf32>, buffer)"]
        return [f"  %transition_offset = index.constant {ordinal * TRANSITION_BYTES} : offset",
                "  %transition = buffer.view %capture[%transition_offset] : buffer -> view<41344xf32>",
                "  kernel.launch @qwen38_gdn_capture_transition_depth4(%qkv, %alpha, %beta, %transition) : (buffer, buffer, buffer, view<41344xf32>)",
                f"  kernel.launch @qwen38_gdn_conv_prepare_prefill_parallel_read_only[%cN](%control, %epsilon, %qkv, %conv_w, %conv_history, %qkv_silu, %qk_inverse_norm) : [index](buffer, f32, buffer, {conv_ty}, view<30720xf32>, buffer, buffer)",
                f"  kernel.launch @qwen38_gdn_recurrent_prefill_read_only[%cN](%control, %qkv_silu, %qk_inverse_norm, %alpha, %beta, %ssm_a, %dt_bias, %state, %raw_gdn) : [index](buffer, buffer, buffer, buffer, buffer, {a_ty}, {dt_ty}, view<786432xf32>, buffer)"]

    def commit_command(self):
        """Advance the recurrent state by the accepted rows only: replay convolution and recurrence
        from the captured transition inputs; the row count comes from the control record on the device.
        With a.gated_commit (engine/gen_serve.py) the launches use kernels/commit_gated.loom: a record with
        0 rows dispatches nothing. The default uses the official kernels (count must be 1..4)."""
        gated = getattr(self.a, "gated_commit", False)
        N = self.N                       # rows of the verification pass (4 = the verified window; 8 / 16 = wide windows)
        wide = "" if N == 4 else "_wide"   # kernels/window.loom: the same gated kernels with a row limit of 64
        assert N == 4 or gated
        conv, recurrent, count, count_ty = ((f"manito_gdn_conv_commit_gated{wide}", f"manito_gdn_recurrent_commit_gated{wide}", "%control", "buffer") if gated
                                            else ("qwen38_gdn_conv_prepare_prefill_parallel", "qwen38_gdn_recurrent_prefill", "%cN", "index"))
        name = "manito_gdn_commit" if self.tag == "rows" else f"manito_gdn_commit_{self.tag}"
        o = ["// Accepted-prefix commit of the Gated DeltaNet state after an MTP verification traversal.",
             "// `control` = {accepted rows, position, EOS}; rows beyond the count leave the state untouched.",
             f"command.def public @{name}() launch(%parameters: buffer, %capture: buffer, %control: buffer, %gdn_state: buffer) {{",
             f"  %cN = index.constant {N} : index", "  %epsilon = scalar.constant 9.9999999999999995e-07 : f32",
             G.Gen.alloca("prior_history", CONV_BYTES), G.Gen.alloca("qkv_silu", N * QKV * 4), G.Gen.alloca("qk_inverse_norm", 65536), G.Gen.alloca("raw_gdn", N * GDN * 4)]
        ordinal = 0
        for L in range(self.a.layers):
            if is_attention(L):
                continue
            self.w = {}
            k = ordinal
            p = [self.param(f"conv_w{k}", f"blk.{L}.ssm_conv1d.weight", (4, QKV)), self.param(f"ssm_a{k}", f"blk.{L}.ssm_a", (GATE,)),
                 self.param(f"dt_bias{k}", f"blk.{L}.ssm_dt.bias", (GATE,))]
            base = k * self.transition_bytes
            o += p + [f"  %state_offset{k} = index.constant {k * GDN_LAYER_BYTES} : offset",
                      f"  %conv_offset{k} = index.constant {k * GDN_LAYER_BYTES + GDN_STATE_BYTES} : offset",
                      f"  %state{k} = buffer.view %gdn_state[%state_offset{k}] : buffer -> view<786432xf32>",
                      f"  %conv_history{k} = buffer.view %gdn_state[%conv_offset{k}] : buffer -> view<30720xf32>",
                      f"  %qkv_offset{k} = index.constant {base} : offset", f"  %alpha_offset{k} = index.constant {base + N * QKV * 4} : offset",
                      f"  %beta_offset{k} = index.constant {base + (N * QKV + N * GATE) * 4} : offset",
                      f"  %qkv{k} = buffer.view %capture[%qkv_offset{k}] : buffer -> view<{N * QKV}xf32>",
                      f"  %alpha{k} = buffer.view %capture[%alpha_offset{k}] : buffer -> view<{N * GATE}xf32>",
                      f"  %beta{k} = buffer.view %capture[%beta_offset{k}] : buffer -> view<{N * GATE}xf32>",
                      f"  kernel.launch @qwen38_gdn_snapshot_history(%conv_history{k}, %prior_history) : (view<30720xf32>, buffer)",
                      f"  kernel.launch @{conv}[{count}](%control, %epsilon, %qkv{k}, %conv_w{k}, %prior_history, %conv_history{k}, %qkv_silu, %qk_inverse_norm) : [{count_ty}](buffer, f32, view<{N * QKV}xf32>, {self.w[f'conv_w{k}'][0]}, buffer, view<30720xf32>, buffer, buffer)",
                      f"  kernel.launch @{recurrent}[{count}](%control, %qkv_silu, %qk_inverse_norm, %alpha{k}, %beta{k}, %ssm_a{k}, %dt_bias{k}, %state{k}, %raw_gdn) : [{count_ty}](buffer, buffer, buffer, view<{N * GATE}xf32>, view<{N * GATE}xf32>, {self.w[f'ssm_a{k}'][0]}, {self.w[f'dt_bias{k}'][0]}, view<786432xf32>, buffer)"]
            ordinal += 1
        return "\n".join(o + ["  command.return", "}"]) + "\n"

    def attention_layer_rows(self, L, ordinal):
        self.w = {}
        cap = self.a.cache_capacity
        cache_bytes = cap * G.CACHE_TOKEN_BYTES
        cache_ty = G.cache_view(cap)
        o = self.head_lines(f"Full-attention layer {L} (cache slot {ordinal}, capacity {cap} tokens), {self.N} consecutive tokens.", L, [H, QG, KV, ATT, FFN])
        o += self.common_params(L)
        o += [self.param("w_q", f"blk.{L}.attn_q.weight", (H, QG)), self.param("w_k", f"blk.{L}.attn_k.weight", (H, KV)),
              self.param("w_v", f"blk.{L}.attn_v.weight", (H, KV)), self.param("w_o", f"blk.{L}.attn_output.weight", (ATT, H)),
              self.param("q_norm", f"blk.{L}.attn_q_norm.weight", (256,)), self.param("k_norm", f"blk.{L}.attn_k_norm.weight", (256,)),
              f"  %key_offset = index.constant {ordinal * 2 * cache_bytes} : offset",
              f"  %value_offset = index.constant {ordinal * 2 * cache_bytes + cache_bytes} : offset",
              f"  %key_cache = buffer.view %attention_cache[%key_offset] : buffer -> {cache_ty}",
              f"  %value_cache = buffer.view %attention_cache[%value_offset] : buffer -> {cache_ty}",
              self.al("normalized", H * 4), self.al("normalized_q8", q8_bytes(H)), self.al("query_gate", QG * 4), self.al("key", KV * 4),
              self.al("value", KV * 4), self.al("query", ATT * 4), self.al("gate", ATT * 4), self.al("partials", SPLITS * PARTIAL_BYTES),
              self.al("attention_output", ATT * 4), self.al("attention_output_q8", q8_bytes(ATT)), self.al("projected_attention", H * 4)] + ([self.al("gate_saved", ATT * 4)] if G.KV_ROT else []) + [
              self.rms_rows("residual", "attn_norm", "normalized"), self.quant("normalized", "normalized_q8", H),
              self.linear("query_gate", "normalized_q8", "normalized", "w_q", H, QG), self.linear("key", "normalized_q8", "normalized", "w_k", H, KV),
              self.linear("value", "normalized_q8", "normalized", "w_v", H, KV),
              f"  kernel.launch @qwen38_attention_query_prepare_prefill[%cN](%control, %epsilon, %query_gate, %q_norm, %query, %gate) : [index](buffer, f32, buffer, {self.w['q_norm'][0]}, buffer, buffer)"] + G.rot_before("%cN") + [
              f"  kernel.launch @qwen38_attention_kv_prepare_prefill[%cN](%control, %epsilon, %key, %value, %k_norm, %key_cache, %value_cache) : [index](buffer, f32, buffer, buffer, {self.w['k_norm'][0]}, {cache_ty}, {cache_ty})"]
        # Each row attends to the cache up to its own position (control word 1 = position base), exactly as
        # the official isolated-verification path does with the one-token split attention kernels.
        if getattr(self.a, "attention", "rows") == "matrix":
            # Loom's tiled causal prefill attention: all rows of the pass in one launch (16 query rows per workgroup
            # and head, F16 matrix fragments), so the K/V history is read once per 16 rows instead of once per row.
            self.decl("kernel.decl @qwen38_attention_prefill_f16_matrix(%token_count: index) launch(%control: buffer, %query: buffer, %gate: buffer, %key_cache: buffer, %value_cache: buffer, %output: buffer)")
            o += [f"  kernel.launch @qwen38_attention_prefill_f16_matrix[%cN](%control, %query, %gate, %key_cache, %value_cache, %attention_output) : [index](buffer, buffer, buffer, {cache_ty}, {cache_ty}, buffer)"]
        elif self.N <= 4:
            for r in range(self.N):
                o += [f"  %row{r} = index.constant {r} : index"]
                if G.KV_PAIR and r % (4 if G.KV_QUAD else 2): continue          # the pair kernel serves rows r and r + 1 in one traversal, the quad kernel rows r .. r + 3
                o += [f"  kernel.launch @qwen38_attention_decode_split_matrix_partial(%cN, %row{r}, %c1, %control, %query, %key_cache, %value_cache, %partials) : (index, index, index, buffer, buffer, {cache_ty}, {cache_ty}, buffer)"]
            for r in range(self.N):
                o += [f"  kernel.launch @qwen38_attention_decode_split_reduce(%cN, %row{r}, %gate, %partials, %attention_output) : (index, index, buffer, buffer, buffer)"]
        else:
            # The official per-row kernel takes at most four rows per record: run the rows in groups of four,
            # each with its own record {4, position base + 4 g, EOS} and its own slices of the row buffers.
            # All K/V of the pass are already in the cache (kv_prepare above); a row attends up to its own position.
            assert self.N % 4 == 0
            groups = self.N // 4
            self.decl("kernel.decl @manito_group_controls() launch(%group_count: index, %control: buffer, %groups: buffer)")
            o += [G.Gen.alloca("group_controls", groups * 4096), f"  %group_count = index.constant {groups} : index", "  %c4 = index.constant 4 : index",
                  "  kernel.launch @manito_group_controls(%group_count, %control, %group_controls) : (index, buffer, buffer)"]
            o += [f"  %row{r} = index.constant {r} : index" for r in range(4)]
            for g in range(groups):
                o += [f"  %group_offset{g} = index.constant {g * 4096} : offset", f"  %group_control{g} = buffer.view %group_controls[%group_offset{g}] : buffer -> view<4096xi8>"]
                for name, per_row in (("query", ATT * 4), ("gate", ATT * 4), ("partials", SPLITS * PARTIAL_BYTES), ("attention_output", ATT * 4)):
                    o += [f"  %{name}_offset{g} = index.constant {g * 4 * per_row} : offset", f"  %{name}{g} = buffer.view %{name}[%{name}_offset{g}] : buffer -> view<{4 * per_row}xi8>"]
            for g in range(groups):
                for r in range(0, 4, 4 if G.KV_QUAD else 2 if G.KV_PAIR else 1):
                    o += [f"  kernel.launch @qwen38_attention_decode_split_matrix_partial(%c4, %row{r}, %c1, %group_control{g}, %query{g}, %key_cache, %value_cache, %partials{g}) : (index, index, index, view<4096xi8>, view<{4 * ATT * 4}xi8>, {cache_ty}, {cache_ty}, view<{4 * SPLITS * PARTIAL_BYTES}xi8>)"]
            for g in range(groups):
                for r in range(4):
                    o += [f"  kernel.launch @qwen38_attention_decode_split_reduce(%c4, %row{r}, %gate{g}, %partials{g}, %attention_output{g}) : (index, index, view<{4 * ATT * 4}xi8>, view<{4 * SPLITS * PARTIAL_BYTES}xi8>, view<{4 * ATT * 4}xi8>)"]
        o += G.rot_after("%cN")
        o += [self.quant("attention_output", "attention_output_q8", ATT),
              self.linear("projected_attention", "attention_output_q8", "attention_output", "w_o", ATT, H), self.add_rows("projected_attention")]
        return self.finish(o + self.ffn_tail_rows())

    def build(self):
        a, N = self.a, self.N
        os.makedirs(a.out, exist_ok=True)
        assert a.tokens % N == 0, "tokens must be a multiple of rows"
        self.rows_decls()
        layers, n_gdn, n_att = [], 0, 0
        for L in range(a.layers):
            if is_attention(L):
                layers.append(self.attention_layer_rows(L, n_att)); n_att += 1
            else:
                layers.append(self.gdn_layer_rows(L, n_gdn)); n_gdn += 1
        # ---- model commands ----------------------------------------------------------------
        self.w = {}
        embd = self.param("token_embd", "token_embd.weight", (H, VOCAB))
        assert self.w["token_embd"][1] == "iq2_s"
        out_norm = self.param("output_norm", "output_norm.weight", (H,))
        out_w = self.param("w_output", "output.weight", (H, VOCAB))
        head_quant = self.quant("normalized", "normalized_q8", H)
        head_linear = self.linear("logits", "normalized_q8", "normalized", "w_output", H, VOCAB)
        if N > 16 and a.head != "none":
            # No output-head kernel for more than 16 rows: run the 16-row integer kernel on 16-row slices of the
            # normalized rows and of the logits (BIG verification windows, engine/gen_serve.py --wide-rows2).
            assert N % 16 == 0
            keep = (self.N, self.a.rows); self.N = self.a.rows = 16
            line16 = self.linear("logits", "normalized_q8", "normalized", "w_output", H, VOCAB)
            self.N, self.a.rows = keep
            assert line16.count("%logits)") == 1 and line16.rstrip().endswith(", buffer)") and "\n" not in line16.strip(), line16
            parts = ["  %head_rows = index.constant 16 : index"]
            for c in range(N // 16):
                nty, lty = f"view<{16 * H}xf32>", f"view<{16 * VOCAB}xf32>"
                parts += [f"  %normalized_offset{c} = index.constant {c * 16 * H * 4} : offset", f"  %normalized{c} = buffer.view %normalized[%normalized_offset{c}] : buffer -> {nty}",
                          f"  %logits_offset{c} = index.constant {c * 16 * VOCAB * 4} : offset", f"  %logits{c} = buffer.view %logits[%logits_offset{c}] : buffer -> {lty}",
                          f"  kernel.launch @ggml_quantize_q8_1_x4_f32[%head_rows, %c{H}](%head_rows, %c{H}, %normalized{c}, %normalized_q8) : [index, index](index, index, {nty}, buffer)",
                          line16.rstrip()[:-len(", buffer)")].replace("%logits)", f"%logits{c})") + f", {lty})"]
            head_quant, head_linear = "\n".join(parts), ""
        for d in ("kernel.decl @manito_embedding_iq2_s(%token_count: index) launch(%token_count_l: index, %token_ids: buffer, %weight: buffer, %output: buffer)",
                  "kernel.decl @qwen38_greedy_argmax_rows_f32(%token_count0: index, %output_size: index) launch(%token_count: index, %output_size_l: index, %logits: buffer, %token_ids: buffer)"):
            self.decl(d)
        decls = "\n\n".join(self.decls) + "\n\n"
        open(f"{a.out}/manito_layers.loom", "w").write(self.header(f"{a.layers} layer commands for {N}-row passes ({n_gdn} Gated DeltaNet, {n_att} attention).")
                                                       + decls + "\n\n".join(layers) + "\n")
        layer_decl = "\n\n".join(f"command.decl @manito_layer_{self.tag}_L{L}() launch({self.layer_args})" for L in range(a.layers))
        launches = "\n".join(f"  command.launch @manito_layer_{self.tag}_L{L}({self.layer_pass}) : ({self.layer_types})" for L in range(a.layers))
        rows_extra = (", %capture: buffer" if self.verify else "") + (", %trace: buffer" if self.trace else "")
        embd_launch = self.finish([f"  kernel.launch @manito_embedding_iq2_s[%cN](%cN, %ids, %token_embd, %residual) : [index](index, view<{N}xi32>, {self.w['token_embd'][0]}, buffer)"])
        model = (self.header(f"{N}-row pass body, output norm and output head.") + decls + layer_decl + f"""

// {N} consecutive tokens, token_ids[token_first .. token_first + {N - 1}], through the whole body in one
// traversal of the weights. `control` holds the prefill record {{token count, position base, EOS}};
// recurrent state and attention cache advance by {N} tokens. The residual holds {N} rows.
command.def public @manito_decode_{self.tag}(%token_first: index) launch(%parameters: buffer, %token_ids: buffer, %control: buffer, %gdn_state: buffer, %attention_cache: buffer, %residual: buffer, %tables: buffer{rows_extra}) where [range(%token_first, 0, 4095)] {{
  %cN = index.constant {N} : index
  %id_bytes = index.constant 4 : offset
  %ids_offset = index.scale %token_first, %id_bytes : index, offset -> offset
  %ids = buffer.view %token_ids[%ids_offset] : buffer -> view<{N}xi32>
{embd}
{embd_launch}{chr(10) + self.trace_copy(0) if self.trace else ""}
{launches}
  command.return
}}

// Final RMS norm of {N} residual rows.
command.def public @manito_output_norm_{self.tag}() launch(%parameters: buffer, %residual: buffer, %normalized: buffer) {{
  %cN = index.constant {N} : index
  %epsilon = scalar.constant 9.9999999999999995e-07 : f32
{out_norm}
  kernel.launch @qwen38_rmsnorm_f32_prefill[%cN](%cN, %epsilon, %residual, %output_norm, %normalized) : [index](index, f32, buffer, {self.w['output_norm'][0]}, buffer)
  command.return
}}

// Vocabulary projection of {N} normalized rows in one read of the output weights ({N} x {VOCAB} F32
// logits) and the greedy token of every row ({N} I32).
command.def public @manito_output_head_{self.tag}() launch(%parameters: buffer, %normalized: buffer, %logits: buffer, %token_ids: buffer) {{
  %c1 = index.constant 1 : index
  %cN = index.constant {N} : index
  %c{H} = index.constant {H} : index
  %c{VOCAB} = index.constant {VOCAB} : index
{out_w}
{self.al("normalized_q8", q8_bytes(H))}
{head_quant}
{head_linear}
  kernel.launch @qwen38_greedy_argmax_rows_f32[%cN, %c{VOCAB}](%cN, %c{VOCAB}, %logits, %token_ids) : [index, index](index, index, buffer, buffer)
  command.return
}}
""")
        open(f"{a.out}/manito_model.loom", "w").write(model)
        if self.verify:   # the MTP generator (engine/gen_mtp.py) supplies the wrapper and tables
            self.decls = {}
            self.rows_decls()
            if getattr(a, "gated_commit", False):
                wide = "" if N == 4 else "_wide"
                self.decls[f"kernel.decl @manito_gdn_conv_commit_gated{wide}(%gate: buffer) launch(%token_count_data: buffer, %l2_epsilon: f32, %qkv_input: buffer, %conv_weight: buffer, %prior_history: buffer, %conv_history: buffer, %qkv_silu: buffer, %qk_inverse_norm: buffer)"] = True
                self.decls[f"kernel.decl @manito_gdn_recurrent_commit_gated{wide}(%gate: buffer) launch(%token_count_data: buffer, %qkv_silu: buffer, %qk_inverse_norm: buffer, %alpha: buffer, %beta: buffer, %ssm_a: buffer, %dt_bias: buffer, %state: buffer, %raw_output: buffer)"] = True
            commit = self.commit_command()
            open(f"{a.out}/manito_commit.loom", "w").write(self.header("Recurrent-state commit after MTP verification.") + "\n\n".join(self.decls) + "\n\n" + commit)
            return
        # ---- temporary verification wrapper ------------------------------------------------
        T = a.tokens
        gdn_bytes = n_gdn * GDN_LAYER_BYTES if n_gdn else GDN_LAYER_BYTES
        cache_bytes = max(n_att, 1) * 2 * a.cache_capacity * G.CACHE_TOKEN_BYTES
        dims = T * H + VOCAB
        head_call = f"  command.launch @manito_output_head_rows(%parameters, %normalized, %logits, %predictions) : (buffer, buffer, buffer, buffer)\n"
        passes = ""
        for p in range(T // N):
            passes += f"""  %first{p} = index.constant {p * N} : index
  kernel.launch @manito_set_control3(%cN, %first{p}, %control) : (index, index, buffer)
  command.launch @manito_decode_rows[%first{p}](%parameters, %input, %control, %gdn_state, %attention_cache, %residual, %tables) : [index]({BUF7})
  command.launch @manito_output_norm_rows(%parameters, %residual, %normalized) : (buffer, buffer, buffer)
  %row{p} = index.constant {p * N * H} : index
  kernel.launch @manito_copy_f32[%cNH](%cNH, %row{p}, %dims, %normalized, %output) : [index](index, index, index, buffer, buffer)
"""
            if a.head == "every" or (a.head == "last" and p == T // N - 1):
                passes += head_call
        blob = bytearray(TABLES_BYTES)
        for fmt, (off, size) in TABLES.items():
            data = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels", "tables", f"{fmt}.bin"), "rb").read()
            assert len(data) == size; blob[off:off + size] = data
        open(f"{a.out}/manito_tables.loom", "w").write(self.header("Lookup tables of the fast formats, written once into a device buffer.") + f"""kernel.def export("manito_fill_tables") @manito_fill_tables() {{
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
        last_logits = "" if a.head == "none" else f"""  %last_offset = index.constant {(N - 1) * VOCAB * 4} : offset
  %last_logits = buffer.view %logits[%last_offset] : buffer -> view<{VOCAB}xf32>
  %logit_row = index.constant {T * H} : index
  kernel.launch @manito_copy_f32[%c{VOCAB}](%c{VOCAB}, %logit_row, %dims, %last_logits, %output) : [index](index, index, index, view<{VOCAB}xf32>, buffer)
"""
        check = (self.header(f"TEMPORARY verification wrapper: {T} tokens in {T // N} passes of {N} rows for the finite check service.")
                 + "kernel.decl @manito_zero_f32(%count: index) launch(%count_l: index, %storage: buffer)\n\n"
                 + "kernel.decl @manito_set_control3() launch(%first: index, %second: index, %control: buffer)\n\n"
                 + "kernel.decl @manito_fill_tables() launch(%tables: buffer)\n\n"
                 + "kernel.decl @manito_copy_f32(%count: index) launch(%count_l: index, %target_first: index, %target_capacity: index, %source: buffer, %target: buffer)\n\n"
                 + "command.decl @manito_decode_rows(%token_first: index) launch(%parameters: buffer, %token_ids: buffer, %control: buffer, %gdn_state: buffer, %attention_cache: buffer, %residual: buffer, %tables: buffer) where [range(%token_first, 0, 4095)]\n\n"
                 + "command.decl @manito_output_norm_rows() launch(%parameters: buffer, %residual: buffer, %normalized: buffer)\n\n"
                 + "command.decl @manito_output_head_rows() launch(%parameters: buffer, %normalized: buffer, %logits: buffer, %token_ids: buffer)\n\n"
                 + f"""// input: {T} I32 token ids. output: {T} x {H} F32 (final normalized hidden state of every token)
// followed by {VOCAB} F32 logits of the last token = {dims} F32 (zeros when the head is left out).
// Recurrent state starts at zero on every request; positions are 0..{T - 1}.
command.def public @manito_check() launch(%parameters: buffer, %input: buffer, %output: buffer) {{
  %cN = index.constant {N} : index
  %cNH = index.constant {N * H} : index
  %dims = index.constant {dims} : index
  %c{VOCAB} = index.constant {VOCAB} : index
  %gdn_words = index.constant {gdn_bytes // 4} : index
{G.Gen.alloca("gdn_state", gdn_bytes)}
{G.Gen.alloca("attention_cache", cache_bytes)}
{G.Gen.alloca("control", 256)}
{G.Gen.alloca("residual", N * H * 4)}
{G.Gen.alloca("normalized", N * H * 4)}
{G.Gen.alloca("logits", N * VOCAB * 4)}
{G.Gen.alloca("predictions", 256)}
{G.Gen.alloca("tables", TABLES_BYTES)}
  kernel.launch @manito_fill_tables(%tables) : (buffer)
  kernel.launch @manito_zero_f32[%gdn_words](%gdn_words, %gdn_state) : [index](index, buffer)
{passes}{last_logits}  command.return
}}
""")
        open(f"{a.out}/manito_check.loom", "w").write(check)
        fmts = sorted(self.used_formats)
        json.dump({"layers": a.layers, "gdn_layers": n_gdn, "attention_layers": n_att, "tokens": T, "dims": dims, "cache_capacity": a.cache_capacity,
                   "pass_rows": N, "head": a.head, "rows": 1, "kernels": "tb", "bf16_kernel": "v16", "skip": a.skip, "linear_roles": [], "formats": fmts,
                   "gdn_state_bytes": gdn_bytes, "attention_cache_bytes": cache_bytes, "tensors": self.table}, open(f"{a.out}/manifest.json", "w"), indent=1)
        print(f"{a.layers} layers ({n_gdn} GDN + {n_att} attention), {T} tokens in {T // N} passes of {N} rows, head={a.head}, {dims} outputs; formats {fmts}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=64)
    ap.add_argument("--tokens", type=int, default=4)
    ap.add_argument("--rows", type=int, default=4, choices=[2, 3, 4, 5], help="tokens per pass")
    ap.add_argument("--cache-capacity", type=int, default=256)
    ap.add_argument("--head", choices=["last", "every", "none"], default="last",
                    help="N-row output head + greedy token after the last pass, after every pass (the MTP verify shape), or never (timing)")
    ap.add_argument("--skip", default="", help="TIMING ABLATION ONLY: kernel classes to leave out: " + ",".join(SKIP_CLASSES))
    x = ap.parse_args()
    skip = [s for s in x.skip.split(",") if s]
    assert all(s in SKIP_CLASSES for s in skip), skip
    a = types.SimpleNamespace(out=x.out, layers=x.layers, tokens=x.tokens, rows=x.rows, cache_capacity=x.cache_capacity, head=x.head,
                              kernels="tb", bf16_kernel="v16", skip=skip, linear_roles=[])
    RowsGen(a).build()


if __name__ == "__main__":
    main()
