#!/usr/bin/env python3
"""Continuous greedy generation on the device, for the finite check service (TEMPORARY wrapper):

  --mode ar   one token per traversal: prompt, then GENERATE tokens (trunk decode + output head + greedy
              token, the token fed back on the device). This is the reference our MTP output must equal.
  --mode mtp  MTP speculative decoding, WINDOWS windows of 4 rows (1 committed + 3 drafts):
                draft   3 chained steps of the model's NextN block (blk.64): step 0 pairs the newest
                        committed token with the trunk hidden state of the position before it
                verify  one 4-row traversal of the trunk (recurrent state read-only, transitions captured)
                head    4-row output projection + greedy token per row
                accept  on the device: longest matching draft prefix + bonus token; next window's inputs
                commit  recurrent state advanced by the accepted rows only (replay from the capture)
              Attention K/V of rejected rows stay beyond the accepted frontier and are overwritten.

Pieces: engine/gen_model.py (verified one-token commands, also used for the MTP block's attention layer),
engine/gen_rows.py --verify variant (4-row trunk, commit), kernels/mtp.loom (accept, gather, emit).
Response: F32 [0]=emitted tokens, [1]=windows, [2..5]=windows that accepted 0/1/2/3 drafts, [8..]=token ids.
NextN cache policy: every position gets the true pairing (token, trunk hidden of the previous position): prompt
positions during the prompt, rows 1..3 of each window right after verification (llama.cpp's catch-up).

  python3 -I engine/gen_mtp.py --out build/x/src --mode mtp --tokens 4 --windows 12 [--corrupt 1]
"""
import argparse, json, os, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_model as G  # noqa: E402
import gen_rows as R  # noqa: E402
from gen_model import H, KV, VOCAB, GDN_LAYER_BYTES, q8_bytes  # noqa: E402

TOKEN_DECL = "command.decl @manito_decode_token(%token_index: index, %token_capacity: index) launch(%parameters: buffer, %token_ids: buffer, %control: buffer, %gdn_state: buffer, %attention_cache: buffer, %residual: buffer, %tables: buffer) where [range(%token_index, 0, 4095), range(%token_capacity, 1, 4096)]"
STEP_SIG = "(%token_index: index, %token_capacity: index, %out_slot: index) launch(%parameters: buffer, %token_ids: buffer, %hidden: buffer, %control: buffer, %mtp_cache: buffer, %tables: buffer, %hidden_out: buffer) where [range(%token_index, 0, 4095), range(%token_capacity, 1, 4096), range(%out_slot, 0, 4095)]"
FILL_SIG = "(%token_index: index, %token_capacity: index, %hidden_row: index) launch(%parameters: buffer, %token_ids: buffer, %hidden: buffer, %control: buffer, %mtp_cache: buffer, %tables: buffer) where [range(%token_index, 0, 4095), range(%token_capacity, 1, 4096), range(%hidden_row, 0, 3)]"
ROWS_DECL = "command.decl @manito_decode_rows(%token_first: index) launch(%parameters: buffer, %token_ids: buffer, %control: buffer, %gdn_state: buffer, %attention_cache: buffer, %residual: buffer, %tables: buffer, %capture: buffer) where [range(%token_first, 0, 4095)]"
B = lambda n: ", ".join(["buffer"] * n)  # noqa: E731
DROPS = ("drafts", "draft_head", "verify", "verify_head", "accept", "commit")


def step_sig(vocab_rows):
    return STEP_SIG if not vocab_rows else STEP_SIG.replace("%hidden_out: buffer)", "%hidden_out: buffer, %draft_ids: buffer, %draft_weight: buffer)")


def draft_head_lines(one, vocab_rows):
    """Greedy draft token from the head's normalized state: full output head, or the reduced draft vocabulary
    (same Q4_K kernel on the gathered rows, then row number -> token id)."""
    tail = ["  %slot_bytes = index.constant 4 : offset", "  %out_offset = index.scale %out_slot, %slot_bytes : index, offset -> offset",
            "  %next = buffer.view %token_ids[%out_offset] : buffer -> view<1xi32>"]
    if not vocab_rows:
        return ["  command.launch @manito_output_head(%parameters, %hidden_out, %logits) : (buffer, buffer, buffer)"] + tail + [
            f"  kernel.launch @qwen38_greedy_argmax_rows_f32[%c1, %c{VOCAB}](%c1, %c{VOCAB}, %logits, %next) : [index, index](index, index, buffer, view<1xi32>)"]
    one.decl("kernel.decl @manito_linear_q4_k_q8_1_x4_m1(%input_size: index, %output_size: index) launch(%input_size_l: index, %output_size_l: index, %q8_input: buffer, %weight: buffer, %output: buffer)")
    one.decl("kernel.decl @manito_map_draft_token() launch(%rows: index, %row: buffer, %ids: buffer, %token: buffer)")
    return [f"  %draft_rows = index.constant {vocab_rows} : index", G.Gen.alloca("head_q8", q8_bytes(H)), G.Gen.alloca("draft_row", 256),
            one.quant("hidden_out", "head_q8", H),
            f"  kernel.launch @manito_linear_q4_k_q8_1_x4_m1[%c{H}, %draft_rows](%c{H}, %draft_rows, %head_q8, %draft_weight, %logits) : [index, index](index, index, buffer, buffer, buffer)",
            "  kernel.launch @qwen38_greedy_argmax_rows_f32[%c1, %draft_rows](%c1, %draft_rows, %logits, %draft_row) : [index, index](index, index, buffer, buffer)"] + tail + [
            "  kernel.launch @manito_map_draft_token(%draft_rows, %draft_row, %draft_ids, %next) : (index, buffer, buffer, view<1xi32>)"]


def draft_vocab_files(ids, out_w_ty):
    """Id table (kernel constant copied to a device buffer once) and the command that gathers the selected rows."""
    import struct
    n = len(ids); blob = struct.pack(f"<{n}i", *ids)
    return f"""kernel.def export("manito_fill_draft_ids") @manito_fill_draft_ids() {{
  %c1 = index.constant 1 : index
  %groups = index.constant {(n * 4 // 16 + 255) // 256} : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%ids: buffer) {{
  %origin = index.constant 0 : offset
  %c16 = index.constant 16 : index
  %c256 = index.constant 256 : index
  %bytes = index.constant {n * 4} : index
  %image = buffer.constant align(16) bytes("{blob.hex()}") : buffer
  %source = buffer.view %image[%origin] : buffer -> view<{n * 4}xi8>
  %target = buffer.view %ids[%origin] : buffer -> view<{n * 4}xi8>
  %group = kernel.workgroup.id<x> : index
  %item = kernel.workitem.id<x> : index
  %slot = index.madd %group, %c256, %item : index
  %first = index.mul %slot, %c16 : index
  %limit = index.add %first, %c16 : index
  %fits = index.cmp ule, %limit, %bytes : index
  scf.if %fits {{
    %values = vector.load %source[%first] : view<{n * 4}xi8> -> vector<16xi8>
    vector.store %values, %target[%first] : vector<16xi8>, view<{n * 4}xi8>
  }}
  kernel.return
}}

kernel.decl @manito_gather_vocab_rows(%rows: index) launch(%rows_l: index, %ids: buffer, %weight: buffer, %target: buffer)

// Builds the reduced draft head once: the id table, then the {n} selected output.weight rows ({n * 2880} bytes).
command.def public @manito_draft_vocab_build() launch(%parameters: buffer, %draft_ids: buffer, %draft_weight: buffer) {{
  %rows = index.constant {n} : index
  %w_output = command.parameter %parameters, "output.weight" : {out_w_ty}
  kernel.launch @manito_fill_draft_ids(%draft_ids) : (buffer)
  kernel.launch @manito_gather_vocab_rows[%rows](%rows, %draft_ids, %w_output, %draft_weight) : [index](index, buffer, {out_w_ty}, buffer)
  command.return
}}
"""


def mtp_head(one, cap, draft_head=True, vocab_rows=0):
    """NextN block commands built from the one-token generator's pieces (all 1-row verified kernel families)."""
    one.w = {}
    layer64 = one.attention_layer(64, 0)          # @manito_layer_decode_L64: attention + FFN of blk.64
    one.w = {}
    front_params = [one.param("token_embd", "token_embd.weight", (H, VOCAB)), one.param("enorm", "blk.64.nextn.enorm.weight", (H,)),
                    one.param("hnorm", "blk.64.nextn.hnorm.weight", (H,)), one.param("w_eh", "blk.64.nextn.eh_proj.weight", (2 * H, H))]
    front = front_params + [
        G.Gen.alloca("embedding", H * 4), G.Gen.alloca("concat", 2 * H * 4), G.Gen.alloca("concat_q8", q8_bytes(2 * H)), G.Gen.alloca("residual", H * 4),
        "  %origin = index.constant 0 : offset", f"  %hidden_half = index.constant {H * 4} : offset",
        f"  %concat_embedding = buffer.view %concat[%origin] : buffer -> view<{H}xf32>",
        f"  %concat_hidden = buffer.view %concat[%hidden_half] : buffer -> view<{H}xf32>",
        f"  kernel.launch @manito_embedding_iq2_s_one(%token_index, %token_capacity, %token_ids, %token_embd, %embedding) : (index, index, buffer, {one.w['token_embd'][0]}, buffer)",
        f"  kernel.launch @qwen38_rmsnorm_f32_decode(%epsilon, %embedding, %enorm, %concat_embedding) : (f32, buffer, {one.w['enorm'][0]}, view<{H}xf32>)",
        f"  kernel.launch @qwen38_rmsnorm_f32_decode(%epsilon, %hidden, %hnorm, %concat_hidden) : (f32, buffer, {one.w['hnorm'][0]}, view<{H}xf32>)",
        one.quant("concat", "concat_q8", 2 * H), one.linear("residual", "concat_q8", "concat", "w_eh", 2 * H, H)]
    consts = ["  %c1 = index.constant 1 : index", one.consts([H, 2 * H, KV, VOCAB]), "  %epsilon = scalar.constant 9.9999999999999995e-07 : f32"] + one.table_views()
    head_norm = one.param("head_norm", "blk.64.nextn.shared_head_norm.weight", (H,))
    step = [f"// One draft step of the NextN block at the head position in `control`: token_ids[token_index] paired with",
            "// `hidden` -> `hidden_out` (the head's own normalized state, input of the next chained step) and the greedy",
            "// draft token, stored at token_ids[out_slot].",
            f"command.def public @manito_mtp_step{step_sig(vocab_rows)} {{"] + consts + front + [
        head_norm, G.Gen.alloca("unused_state", 256), G.Gen.alloca("logits", (vocab_rows or VOCAB) * 4),
        f"  command.launch @manito_layer_decode_L64(%parameters, %residual, %control, %unused_state, %mtp_cache, %tables) : ({B(6)})",
        f"  kernel.launch @qwen38_rmsnorm_f32_decode(%epsilon, %residual, %head_norm, %hidden_out) : (f32, buffer, {one.w['head_norm'][0]}, buffer)",
        *(draft_head_lines(one, vocab_rows) if draft_head else []),
        "  command.return", "}"]
    step_text = one.finish(step)
    hnorm_ty = one.w['hnorm'][0]
    one.w = {}
    hidden_line = f"  kernel.launch @qwen38_rmsnorm_f32_decode(%epsilon, %hidden, %hnorm, %concat_hidden) : (f32, buffer, {hnorm_ty}, view<{H}xf32>)"
    assert hidden_line in front
    row_lines = [f"  %hidden_row_bytes = index.constant {H * 4} : offset", "  %hidden_offset = index.scale %hidden_row, %hidden_row_bytes : index, offset -> offset",
                 f"  %hidden_view = buffer.view %hidden[%hidden_offset] : buffer -> view<{H}xf32>",
                 f"  kernel.launch @qwen38_rmsnorm_f32_decode(%epsilon, %hidden_view, %hnorm, %concat_hidden) : (f32, view<{H}xf32>, {hnorm_ty}, view<{H}xf32>)"]
    tail = front[len(front_params):]
    k = tail.index(hidden_line)
    front2 = [one.param("token_embd", "token_embd.weight", (H, VOCAB)), one.param("enorm", "blk.64.nextn.enorm.weight", (H,)),
              one.param("hnorm", "blk.64.nextn.hnorm.weight", (H,)), one.param("w_eh", "blk.64.nextn.eh_proj.weight", (2 * H, H))] + tail[:k] + row_lines + tail[k + 1:]
    cache_bytes = cap * G.CACHE_TOKEN_BYTES
    cache_ty = G.cache_view(cap)
    fill = ["// Cache fill of the NextN block for one position: token_ids[token_index] paired with row `hidden_row` of `hidden`",
            "// (the trunk hidden state of the position before it); only the K/V path (no query, attention output or FFN).",
            f"command.def public @manito_mtp_fill{FILL_SIG} {{"] + consts + front2 + [
        one.param("attn_norm", "blk.64.attn_norm.weight", (H,)), one.param("w_k", "blk.64.attn_k.weight", (H, KV)),
        one.param("w_v", "blk.64.attn_v.weight", (H, KV)), one.param("k_norm", "blk.64.attn_k_norm.weight", (256,)),
        f"  %value_offset = index.constant {cache_bytes} : offset",
        f"  %key_cache = buffer.view %mtp_cache[%origin] : buffer -> {cache_ty}", f"  %value_cache = buffer.view %mtp_cache[%value_offset] : buffer -> {cache_ty}",
        G.Gen.alloca("normalized", H * 4), G.Gen.alloca("normalized_q8", q8_bytes(H)), G.Gen.alloca("key", KV * 4), G.Gen.alloca("value", KV * 4),
        one.rms("residual", "attn_norm", "normalized"), one.quant("normalized", "normalized_q8", H),
        one.linear("key", "normalized_q8", "normalized", "w_k", H, KV), one.linear("value", "normalized_q8", "normalized", "w_v", H, KV),
        f"  kernel.launch @qwen38_attention_kv_prepare_decode(%epsilon, %control, %key, %value, %k_norm, %key_cache, %value_cache) : (f32, buffer, buffer, buffer, {one.w['k_norm'][0]}, {cache_ty}, {cache_ty})",
        "  command.return", "}"]
    fill_text = one.finish(fill)
    one.decl("kernel.decl @manito_embedding_iq2_s_one() launch(%token_index: index, %token_capacity: index, %token_ids: buffer, %weight: buffer, %output: buffer)")
    one.decl("kernel.decl @qwen38_greedy_argmax_rows_f32(%token_count0: index, %output_size: index) launch(%token_count: index, %output_size_l: index, %logits: buffer, %token_ids: buffer)")
    one.decl("command.decl @manito_output_head() launch(%parameters: buffer, %normalized: buffer, %logits: buffer)")
    return "\n\n".join(one.decls) + "\n\n" + layer64 + "\n\n" + step_text + "\n\n" + fill_text + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["ar", "mtp"], required=True)
    ap.add_argument("--tokens", type=int, required=True, help="prompt length L (the request sends exactly L token ids)")
    ap.add_argument("--generate", type=int, default=32, help="ar: tokens to generate")
    ap.add_argument("--windows", type=int, default=12, help="mtp: verify windows to run")
    ap.add_argument("--corrupt", type=int, default=0, choices=[0, 1, 2, 3], help="mtp TEST HOOK: replace draft j by a wrong token in every window")
    ap.add_argument("--no-refresh", action="store_true", help="mtp: skip the NextN cache refresh after verification (leaves an unwritten cache slot after a fully accepted window)")
    ap.add_argument("--draft-vocab", default="", help="mtp: reduced draft vocabulary, a list from engine/draft_vocab/<name>.json (tools/make_draft_vocab.py); the trunk keeps the full vocabulary")
    ap.add_argument("--drop", default="", help="mtp TIMING ONLY (wrong tokens): comma list of window parts to leave out: " + ",".join(DROPS))
    ap.add_argument("--layers", type=int, default=64)
    ap.add_argument("--cache-capacity", type=int, default=256)
    x = ap.parse_args()
    L, Gn, W, cap = x.tokens, x.generate, x.windows, x.cache_capacity
    drop = [d for d in x.drop.split(",") if d]
    assert all(d in DROPS for d in drop), drop
    assert L >= 2 and x.layers == 64
    ns = types.SimpleNamespace
    G.Gen.ROWS = 1
    one = G.Gen(ns(out=f"{x.out}/one", layers=64, tokens=4, cache_capacity=cap, kernels="tb", rows=1, bf16_kernel="v16", skip=[], linear_roles=[]))
    one.build()
    n_gdn = 48
    gdn_bytes, cache_bytes = n_gdn * GDN_LAYER_BYTES, 16 * 2 * cap * G.CACHE_TOKEN_BYTES
    os.makedirs(f"{x.out}/mtp", exist_ok=True)
    al = G.Gen.alloca
    common = ("kernel.decl @manito_zero_f32(%count: index) launch(%count_l: index, %storage: buffer)\n\n"
              "kernel.decl @manito_set_control() launch(%position: index, %control: buffer)\n\n"
              "kernel.decl @manito_set_control3() launch(%first: index, %second: index, %control: buffer)\n\n"
              "kernel.decl @manito_fill_tables() launch(%tables: buffer)\n\n"
              "kernel.decl @manito_copy_f32(%count: index) launch(%count_l: index, %target_first: index, %target_capacity: index, %source: buffer, %target: buffer)\n\n"
              "kernel.decl @manito_token_emit() launch(%slot: index, %token_capacity: index, %out_index: index, %output_capacity: index, %prediction: buffer, %tokens: buffer, %output: buffer)\n\n"
              "kernel.decl @manito_poke_i32() launch(%slot: index, %capacity: index, %value: index, %storage: buffer)\n\n"
              "kernel.decl @manito_move_i32() launch(%source_slot: index, %source_capacity: index, %target_slot: index, %target_capacity: index, %source: buffer, %target: buffer)\n\n"
              "kernel.decl @manito_mtp_accept() launch(%output_capacity: index, %tokens: buffer, %predictions: buffer, %state: buffer, %verify_control: buffer, %commit_control: buffer, %head_control0: buffer, %head_control1: buffer, %head_control2: buffer, %head_control3: buffer, %output: buffer)\n\n"
              "kernel.decl @manito_gather_row() launch(%state: buffer, %rows: buffer, %target: buffer)\n\n"
              "kernel.decl @qwen38_greedy_argmax_rows_f32(%token_count0: index, %output_size: index) launch(%token_count: index, %output_size_l: index, %logits: buffer, %token_ids: buffer)\n\n"
              + TOKEN_DECL + "\n\n"
              "command.decl @manito_output_norm() launch(%parameters: buffer, %residual: buffer, %normalized: buffer)\n\n"
              "command.decl @manito_output_head() launch(%parameters: buffer, %normalized: buffer, %logits: buffer)\n\n")
    head = lambda t: f"// GENERATED by engine/gen_mtp.py - do not edit.\n// {t}\n\n"  # noqa: E731
    token = lambda idx, capn, ids: f"  command.launch @manito_decode_token[{idx}, {capn}](%parameters, {ids}, %control, %gdn_state, %attention_cache, %residual, %tables) : [index, index]({B(7)})\n"  # noqa: E731
    setup = f"""  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c64 = index.constant 64 : index
  %cL = index.constant {L} : index
  %last = index.constant {L - 1} : index
  %c{H} = index.constant {H} : index
  %c{VOCAB} = index.constant {VOCAB} : index
  %gdn_words = index.constant {gdn_bytes // 4} : index
{al("gdn_state", gdn_bytes)}
{al("attention_cache", cache_bytes)}
{al("control", 256)}
{al("residual", H * 4)}
{al("normalized", H * 4)}
{al("tables", 4096)}
  kernel.launch @manito_fill_tables(%tables) : (buffer)
  kernel.launch @manito_zero_f32[%gdn_words](%gdn_words, %gdn_state) : [index](index, buffer)
  kernel.launch @manito_zero_f32[%dims](%dims, %output) : [index](index, buffer)
"""
    if x.mode == "ar":
        dims = 8 + Gn
        body = ""
        for q in range(L - 1):
            body += f"  %p{q} = index.constant {q} : index\n  kernel.launch @manito_set_control(%p{q}, %control) : (index, buffer)\n" + token(f"%p{q}", "%cL", "%input")
        for i in range(Gn):
            body += f"  %pos{i} = index.constant {L - 1 + i} : index\n  kernel.launch @manito_set_control(%pos{i}, %control) : (index, buffer)\n"
            body += token("%last", "%cL", "%input") if i == 0 else f"  %g{i} = index.constant {i - 1} : index\n" + token(f"%g{i}", "%cG", "%gen_tokens")
            body += f"""  command.launch @manito_output_norm(%parameters, %residual, %normalized) : (buffer, buffer, buffer)
  command.launch @manito_output_head(%parameters, %normalized, %logits) : (buffer, buffer, buffer)
  kernel.launch @qwen38_greedy_argmax_rows_f32[%c1, %c{VOCAB}](%c1, %c{VOCAB}, %logits, %prediction) : [index, index](index, index, buffer, buffer)
  %slot{i} = index.constant {i} : index
  %out{i} = index.constant {8 + i} : index
  kernel.launch @manito_token_emit(%slot{i}, %cG, %out{i}, %dims, %prediction, %gen_tokens, %output) : (index, index, index, index, buffer, buffer, buffer)
"""
        check = (head(f"TEMPORARY wrapper: prompt of {L} tokens, then {Gn} greedy tokens, one token per traversal.") + common
                 + f"// input: {L} I32 prompt token ids. output: {dims} F32, generated token ids at [8..{8 + Gn - 1}].\n"
                 + f"command.def public @manito_check() launch(%parameters: buffer, %input: buffer, %output: buffer) {{\n  %dims = index.constant {dims} : index\n  %cG = index.constant {Gn} : index\n"
                 + setup + al("logits", VOCAB * 4) + "\n" + al("prediction", 256) + "\n" + al("gen_tokens", max(256, Gn * 4)) + "\n" + body + "  command.return\n}\n")
        open(f"{x.out}/mtp/manito_mtp.loom", "w").write("")
        fmts = set(one.used_formats)
    else:
        dims = 8 + 4 * W
        advance = 1 if x.corrupt == 1 else x.corrupt if x.corrupt else 4     # most tokens a window can commit
        assert L + advance * W + 4 <= cap, "raise --cache-capacity"
        rows = R.RowsGen(ns(out=f"{x.out}/rows", layers=64, tokens=4, rows=4, cache_capacity=cap, head="last", kernels="tb", bf16_kernel="v16",
                            skip=[], linear_roles=[], verify=True))
        rows.build()
        ids = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "draft_vocab", x.draft_vocab + ".json")))["ids"] if x.draft_vocab else []
        nv = len(ids)
        assert nv % 256 == 0 and all(0 <= t < VOCAB for t in ids) and len(set(ids)) == nv
        mtp_text = mtp_head(one, cap, draft_head="draft_head" not in drop, vocab_rows=nv)
        if nv:
            mtp_text += "\n" + draft_vocab_files(ids, f"view<{VOCAB * 2880}xi8>")
        open(f"{x.out}/mtp/manito_mtp.loom", "w").write(head("NextN (MTP) block: draft step and cache fill.") + mtp_text)
        step_extra_args, step_extra_types = (", %draft_ids, %draft_weight", 9) if nv else ("", 7)
        draft_setup = (al("draft_ids", nv * 4) + "\n" + al("draft_weight", nv * 2880) + "\n"
                       + "  command.launch @manito_draft_vocab_build(%parameters, %draft_ids, %draft_weight) : (buffer, buffer, buffer)\n") if nv else ""
        body = f"""{al("mtp_cache", 2 * cap * G.CACHE_TOKEN_BYTES)}
{al("carry", H * 4)}
{al("draft_hidden0", H * 4)}
{al("draft_hidden1", H * 4)}
{al("draft_hidden2", H * 4)}
{al("verify_tokens", 256)}
{al("verify_control", 256)}
{al("commit_control", 256)}
{al("head_control0", 256)}
{al("head_control1", 256)}
{al("head_control2", 256)}
{al("head_control3", 256)}
{al("state", 256)}
{al("rows_residual", 4 * H * 4)}
{al("rows_normalized", 4 * H * 4)}
{al("rows_logits", 4 * VOCAB * 4)}
{al("predictions", 256)}
{al("capture", n_gdn * R.TRANSITION_BYTES)}
{draft_setup}  %next1 = index.constant {L} : index
  %next2 = index.constant {L + 1} : index
  %next3 = index.constant {L + 2} : index
  kernel.launch @manito_zero_f32[%c{H}](%c{H}, %carry) : [index](index, buffer)
  kernel.launch @manito_zero_f32[%c64](%c64, %state) : [index](index, buffer)
  kernel.launch @manito_poke_i32(%c0, %c8, %last, %state) : (index, index, index, buffer)
  kernel.launch @manito_move_i32(%last, %cL, %c0, %c4, %input, %verify_tokens) : (index, index, index, index, buffer, buffer)
  kernel.launch @manito_set_control3(%c4, %last, %verify_control) : (index, index, buffer)
  kernel.launch @manito_set_control(%last, %head_control0) : (index, buffer)
  kernel.launch @manito_set_control(%next1, %head_control1) : (index, buffer)
  kernel.launch @manito_set_control(%next2, %head_control2) : (index, buffer)
  kernel.launch @manito_set_control(%next3, %head_control3) : (index, buffer)
"""
        # Prompt: trunk one token at a time; the NextN cache gets (token q, trunk hidden of q - 1) at every position.
        for q in range(L - 1):
            body += (f"  %p{q} = index.constant {q} : index\n  kernel.launch @manito_set_control(%p{q}, %control) : (index, buffer)\n"
                     f"  command.launch @manito_mtp_fill[%p{q}, %cL, %c0](%parameters, %input, %carry, %control, %mtp_cache, %tables) : [index, index, index]({B(6)})\n"
                     + token(f"%p{q}", "%cL", "%input")
                     + "  command.launch @manito_output_norm(%parameters, %residual, %normalized) : (buffer, buffer, buffer)\n"
                     + f"  kernel.launch @manito_copy_f32[%c{H}](%c{H}, %c0, %c{H}, %normalized, %carry) : [index](index, index, index, buffer, buffer)\n")
        if "accept" in drop:   # timing run without the acceptance kernel: give the commit a valid static record
            body += "  kernel.launch @manito_set_control3(%c4, %last, %commit_control) : (index, index, buffer)\n"
        body += "  %hidden_row0 = index.constant 0 : index\n  %hidden_row1 = index.constant 1 : index\n  %hidden_row2 = index.constant 2 : index\n"
        body += "  %draft_slot1 = index.constant 1 : index\n  %draft_slot2 = index.constant 2 : index\n  %draft_slot3 = index.constant 3 : index\n  %wrong_token = index.constant 5 : index\n" + ("  %valid_token = index.constant 198 : index\n" if drop else "")
        for w in range(W):
            body += f"  // ---- window {w}\n"
            if "drafts" not in drop:
                body += f"""  command.launch @manito_mtp_step[%c0, %c4, %draft_slot1](%parameters, %verify_tokens, %carry, %head_control0, %mtp_cache, %tables, %draft_hidden0{step_extra_args}) : [index, index, index]({B(step_extra_types)})
  command.launch @manito_mtp_step[%draft_slot1, %c4, %draft_slot2](%parameters, %verify_tokens, %draft_hidden0, %head_control1, %mtp_cache, %tables, %draft_hidden1{step_extra_args}) : [index, index, index]({B(step_extra_types)})
  command.launch @manito_mtp_step[%draft_slot2, %c4, %draft_slot3](%parameters, %verify_tokens, %draft_hidden1, %head_control2, %mtp_cache, %tables, %draft_hidden2{step_extra_args}) : [index, index, index]({B(step_extra_types)})
"""
            if "drafts" in drop or "draft_head" in drop:   # timing runs: keep the draft slots valid token ids
                body += "".join(f"  kernel.launch @manito_poke_i32(%draft_slot{j}, %c4, %valid_token, %verify_tokens) : (index, index, index, buffer)\n" for j in (1, 2, 3))
            # Cache refresh of the NextN block: rows 1..3 get the true pairing (draft token j, trunk hidden of row j - 1)
            # at positions P + j. Rows that turn out rejected lie beyond the accepted frontier and are rewritten later.
            refresh = "" if x.no_refresh else "".join(
                f"  command.launch @manito_mtp_fill[%draft_slot{j}, %c4, %hidden_row{j - 1}](%parameters, %verify_tokens, %rows_normalized, %head_control{j}, %mtp_cache, %tables) : [index, index, index]({B(6)})\n"
                for j in (1, 2, 3))
            if x.corrupt:
                body += f"  kernel.launch @manito_poke_i32(%draft_slot{x.corrupt}, %c4, %wrong_token, %verify_tokens) : (index, index, index, buffer)\n"
            if "verify" not in drop:
                body += f"  command.launch @manito_decode_rows[%c0](%parameters, %verify_tokens, %verify_control, %gdn_state, %attention_cache, %rows_residual, %tables, %capture) : [index]({B(8)})\n"
            body += "  command.launch @manito_output_norm_rows(%parameters, %rows_residual, %rows_normalized) : (buffer, buffer, buffer)\n"
            if "verify_head" not in drop:
                body += "  command.launch @manito_output_head_rows(%parameters, %rows_normalized, %rows_logits, %predictions) : (buffer, buffer, buffer, buffer)\n"
            body += refresh
            if "accept" not in drop:
                body += f"  kernel.launch @manito_mtp_accept(%dims, %verify_tokens, %predictions, %state, %verify_control, %commit_control, %head_control0, %head_control1, %head_control2, %head_control3, %output) : (index, {B(10)})\n"
            if "verify_head" in drop:                      # predictions were never written: restore a valid row-0 token
                body += "  kernel.launch @manito_poke_i32(%c0, %c4, %valid_token, %verify_tokens) : (index, index, index, buffer)\n"
            body += "  kernel.launch @manito_gather_row(%state, %rows_normalized, %carry) : (buffer, buffer, buffer)\n"
            if "commit" not in drop:
                body += "  command.launch @manito_gdn_commit(%parameters, %capture, %commit_control, %gdn_state) : (buffer, buffer, buffer, buffer)\n"
        check = (head(f"TEMPORARY wrapper: prompt of {L} tokens, then {W} MTP windows (1 committed + 3 draft rows each).") + common
                 + f"command.decl @manito_mtp_step{step_sig(nv)}\n\ncommand.decl @manito_mtp_fill{FILL_SIG}\n\n" + ROWS_DECL + "\n\n"
                 + ("command.decl @manito_draft_vocab_build() launch(%parameters: buffer, %draft_ids: buffer, %draft_weight: buffer)\n\n" if nv else "")
                 + "command.decl @manito_output_norm_rows() launch(%parameters: buffer, %residual: buffer, %normalized: buffer)\n\n"
                 + "command.decl @manito_output_head_rows() launch(%parameters: buffer, %normalized: buffer, %logits: buffer, %token_ids: buffer)\n\n"
                 + "command.decl @manito_gdn_commit() launch(%parameters: buffer, %capture: buffer, %control: buffer, %gdn_state: buffer)\n\n"
                 + ("// TIMING ABLATION: parts left out: " + ", ".join(drop) + " - generated tokens are meaningless.\n" if drop else "")
                 + f"// input: {L} I32 prompt token ids. output: {dims} F32 (see engine/gen_mtp.py): emitted tokens at [8..].\n"
                 + f"command.def public @manito_check() launch(%parameters: buffer, %input: buffer, %output: buffer) {{\n  %dims = index.constant {dims} : index\n"
                 + setup + body + "  command.return\n}\n")
        fmts = set(one.used_formats) | set(rows.used_formats)
    open(f"{x.out}/mtp/manito_check.loom", "w").write(check)
    json.dump({"layers": 64, "tokens": L, "dims": dims, "cache_capacity": cap, "mode": x.mode, "generate": Gn, "windows": W, "corrupt": x.corrupt, "draft_vocab": x.draft_vocab,
               "formats": sorted(fmts), "skip": ["generate-" + x.mode] + ["drop-" + d for d in drop], "no_refresh": x.no_refresh, "rows": 1, "kernels": "tb"}, open(f"{x.out}/manifest.json", "w"), indent=1)
    print(f"{x.mode}: prompt {L} tokens, " + (f"{Gn} generated tokens" if x.mode == "ar" else f"{W} windows, corrupt draft {x.corrupt}") + f", {dims} outputs; formats {sorted(fmts)}")


if __name__ == "__main__":
    main()
