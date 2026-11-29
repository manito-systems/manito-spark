#!/usr/bin/env python3
"""MTP generation as three SMALL device programs for repeated execution (engine/serve/gen_service.py):

  @manito_serve_init    once per request: tables, zeroed recurrent state and result, counters and controls
  @manito_serve_prompt  once per prompt token but the last: NextN cache fill, one-token trunk step, carry
  @manito_serve_block   WINDOWS-PER-BLOCK MTP windows: 3 drafts, 4-row verify, head, refresh, acceptance with
                        termination (max new tokens, end-of-sequence, context capacity), state commit
  @manito_serve_resume  instead of init + prompt: continue the previous request with a new token budget
  @manito_serve_prompt4 four prompt tokens per execution with the 4-row pass (the host uses it for as many
                        whole groups of four as the prompt has, then @manito_serve_prompt for the rest)

All state that outlives one execution lives in persistent device roots (layout in <out>/manifest.json):
the STORE (result and control records) and one root per buffer that the model's own commands slice
(recurrent state, attention cache, NextN cache, carry, tokens of the window, tables), so program size and preparation time do not depend on prompt or generation length. The
host decides how often each program runs (engine/serve/gen_service.py); it only ever reads the 16-word state
record. The device programs and kernels are the verified ones (engine/gen_model.py, gen_rows.py --verify,
gen_mtp.py NextN block); only the wrapper differs from engine/gen_mtp.py, which stays the fixed-length reference.

  python3 -I engine/gen_serve.py --out build/x/src [--windows-per-block 4] [--cache-capacity 1024]
        [--max-output 4096] [--max-prompt 512] [--draft-vocab NAME]
A request with flags = 1 treats every draft as rejected (1 token per window): the non-speculative reference
stream of the same engine, from the same loaded package.
"""
import argparse, glob, json, os, re, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_model as G  # noqa: E402
import gen_rows as R  # noqa: E402
import gen_mtp as M  # noqa: E402
from gen_model import H, VOCAB, GDN_LAYER_BYTES  # noqa: E402

END_TOKENS = (248046, 248044)   # <|im_end|>, <|endoftext|>


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows-per-block", type=int, default=4)
    ap.add_argument("--cache-capacity", type=int, default=1024)
    ap.add_argument("--max-output", type=int, default=4096, help="most tokens a request may generate (result holds 8 + this many F32)")
    ap.add_argument("--max-prompt", type=int, default=512)
    ap.add_argument("--draft-vocab", default="")
    ap.add_argument("--prefill-skip", default="", help="TIMING ONLY (wrong results): comma list of kernel classes left out of the wide prompt pass: " + ",".join(G.SKIP_CLASSES) + ",fills")
    ap.add_argument("--kv-bits", type=int, default=0, choices=[0, 4, 5, 6, 8], help="CODED K/V CACHE (kernels/gen_kvq.py): this many bits per cached number (576 / 704 / 832 / 1,088 bytes per token and cache instead of 2,048-byte F16 rows); the attention kernels decode the records into workgroup memory. 0 = F16")
    ap.add_argument("--ckpt-slots", type=int, default=0, choices=range(0, 9), help="PREFIX CHECKPOINTS (needs --cache; kernels/ckpt.loom): this many copies of the recurrent state (about 150 MiB each) stay on the device at token positions the request names in its flags; a request that shares only its beginning with the kept context restarts prompt processing at the deepest checkpoint inside the common prefix instead of at token 0. 0 = off (packages are generated exactly as before)")
    ap.add_argument("--ckpt-end-margin", type=int, default=8, help="the 'prompt end' checkpoint is taken this many tokens before the last prompt token (the generation prompt of a chat is re-tokenized differently when the conversation is rendered again)")
    ap.add_argument("--kv-wide", action="store_true", help="with --kv-bits 4: the attention kernels read the coded cache with wide loads (kernels/gen_kvq.py --wide); the cache format is unchanged")
    ap.add_argument("--kv-pre2", action="store_true", help="with --kv-bits: the prompt attention kernel serves two query heads per staged K/V tile (kernels/gen_kvq.py --pre2)")
    ap.add_argument("--kv-quad", action="store_true", help="with --kv-pair --kv-wide: four window rows per cache traversal (kernels/gen_kvq.py --quad)")
    ap.add_argument("--kv-pair", action="store_true", help="with --kv-bits: the generation attention kernel serves two window rows per cache traversal (kernels/gen_kvq.py --pair): half the traversals of a 4-row window")
    ap.add_argument("--kv-rot", action="store_true", help="ROTATED K/V CODING (with --kv-bits; kernels/gen_kvq.py --rot): K and the queries are rotated with the 256-point Walsh-Hadamard matrix, V with the 64-point one, blocks coded like ggml q4_0 - the K/V cache format llama.cpp uses with -ctk/-ctv q4_0. Same record size, smaller error (docs/kv-lowbit-2026-11-21.md)")
    ap.add_argument("--window-skip", default="", help="TIMING ONLY (wrong results; bottleneck map): comma list of what the generation windows leave out - kernel classes of the verify passes (" + ",".join(G.SKIP_CLASSES) + ") and the stage steps head, draft, fills, commit, sample")
    ap.add_argument("--prefill-wide", type=int, default=0, choices=[0, 1, 2], help="wide prompt pass with F16 matrix-instruction linear kernels (kernels/gen_wide.py): 1 = 64-channel tiles with staged activations, 2 = 256-channel tiles with F16 activation fragments")
    ap.add_argument("--cache", action="store_true", help="PROMPT CACHE: keep the token of every position on the device and generate @manito_serve_probe / _extend / _seal, so that a request that starts with the kept context only processes its new tokens (engine/serve/gen_service.py --cache-stages)")
    ap.add_argument("--verify-attention", default="rows", choices=["rows", "matrix"], help="attention of the 4-row verify pass (and of the 4-token prompt step): per-row split kernels (verified default), or Loom's tiled kernel that reads the K/V history once for all rows (EXPERIMENT)")
    ap.add_argument("--prefill-attention", default="rows", choices=["rows", "matrix"], help="attention of the wide prompt pass: per-row split kernels, or Loom's tiled prefill kernel (one launch for all rows)")
    ap.add_argument("--trace", default="", choices=["", "verify", "wide"], help="VERIFICATION ONLY (accuracy analysis): copy one row of the residual stream after the embedding and after every layer's mixer and FFN into a persistent root `trace` (engine/gen_rows.py TRACE_SLOTS x 5120 F32; read it back with DEBUG_COPY). verify: row 0 of the 4-row pass (= the last prompt token of a 1-token request). wide: the LAST row of the wide prompt pass (= prompt token 64 k of a prompt of 64 k + 1 tokens)")
    ap.add_argument("--prefill-rows2", type=int, default=0, help="a second, smaller wide prompt pass (@manito_serve_prompt<N2>) for the tokens the first leaves over, before the groups of four")
    ap.add_argument("--wide-rows2", type=int, default=0, choices=[0, 16, 32, 64], help="BIG WINDOWS (with --wide-rows 8): after a wide window whose drafts were all accepted, the next window may verify this many rows at once (@manito_serve_window<R2>). 16 = integer kernels (same arithmetic as the other windows: identical token streams); 32 / 64 = the F16 matrix kernels and tiled attention of the wide prompt pass (higher precision, different rounding: a near tie can fall the other way than in a 4-row window)")
    ap.add_argument("--sampling", action="store_true", help="SAMPLING on the device (needs --wide-rows; kernels/sample.loom): a request whose header words 2 and 3 carry temperature / top-k / top-p / seed is sampled with AMD's categorical template; temperature 0 stays the greedy path")
    ap.add_argument("--bf16-rows", action="store_true", help="multi-row passes other than the verified 4-row pass launch the BF16 projections (alpha, beta) once for all rows (kernels/linear/bf16_f32_rows.loom, bit-identical per row) instead of once per row: far smaller programs. Always on with --wide-rows")
    ap.add_argument("--wide-rows", type=int, default=0, choices=[0, 8, 16], help="WIDE WINDOWS (needs --cache): generation runs as stages @manito_serve_draft (three NextN drafts + copy-source plan), @manito_serve_window4 and @manito_serve_window<R>; a window is R rows wide when an earlier place in the context continues like the three drafts (copy drafts for rows 4..R-1, kernels/window.loom). The 4-windows-per-block stage is not generated")
    ap.add_argument("--prefill-rows", type=int, default=0, help="also generate @manito_serve_promptN: N prompt tokens per execution with an N-row pass that advances the state directly (8 or 16)")
    x = ap.parse_args()
    G.kv_mode(x.kv_bits, x.kv_rot, x.kv_pair, x.kv_quad)
    cap, K = x.cache_capacity, x.windows_per_block
    assert x.max_prompt + 16 <= cap and x.max_output >= 8
    ns = types.SimpleNamespace
    WSKIP = [w for w in x.window_skip.split(",") if w]; assert all(w in G.SKIP_CLASSES or w in ("head", "draft", "fills", "commit", "sample") for w in WSKIP), WSKIP
    VSKIP = [w for w in WSKIP if w in G.SKIP_CLASSES]     # kernel classes left out of every verify pass
    STAGE_SKIP = [pat for w, pat in (("head", "command.launch @manito_output_head_"), ("draft", "command.launch @manito_mtp_step"), ("fills", "command.launch @manito_mtp_fill"),
                                     ("commit", "command.launch @manito_gdn_commit"), ("sample", "kernel.launch @manito_sample_rows")) if w in WSKIP]
    G.Gen.ROWS = 1
    one = G.Gen(ns(out=f"{x.out}/one", layers=64, tokens=4, cache_capacity=cap, kernels="tb", rows=1, bf16_kernel="v16", skip=[], linear_roles=[]))
    one.build()
    rows = R.RowsGen(ns(out=f"{x.out}/rows", layers=64, tokens=4, rows=4, cache_capacity=cap, head="last", kernels="tb", bf16_kernel="v16",
                        skip=VSKIP, linear_roles=[], verify=True, gated_commit=True, attention=x.verify_attention, trace=x.trace == "verify"))
    rows.build()
    WR = x.wide_rows
    assert not WR or (x.cache and K == 1 and not x.trace), "--wide-rows needs --cache and --windows-per-block 1"
    assert not x.sampling or WR, "--sampling needs --wide-rows (the window stages)"
    SAMPLE_COLUMNS = 248077   # ids a sampled token may have (AMD's program uses the same limit: ids above are not text or control outputs)
    widev = None
    if WR:
        widev = R.RowsGen(ns(out=f"{x.out}/rowsv{WR}", layers=64, tokens=WR, rows=WR, cache_capacity=cap, head="last", kernels="tb", bf16_kernel="v16",
                             skip=VSKIP, linear_roles=[], verify=True, gated_commit=True, attention="rows", tag=f"rowsv{WR}", bf16_rows=True))
        widev.build()
        if os.path.exists(f"{x.out}/rowsv{WR}/manito_check.loom"): os.remove(f"{x.out}/rowsv{WR}/manito_check.loom")
    WR2 = x.wide_rows2
    assert not WR2 or (WR == 8 and WR2 > WR), "--wide-rows2 needs --wide-rows 8"
    widev2 = None
    if WR2:
        widev2 = R.RowsGen(ns(out=f"{x.out}/rowsv{WR2}", layers=64, tokens=WR2, rows=WR2, cache_capacity=cap, head="last", kernels="tb", bf16_kernel="v16",
                              skip=VSKIP, linear_roles=[], verify=True, gated_commit=True, attention="rows" if WR2 == 16 else "matrix", tag=f"rowsv{WR2}", bf16_rows=True,
                              wide=0 if WR2 == 16 else 2))
        widev2.build()
        if os.path.exists(f"{x.out}/rowsv{WR2}/manito_check.loom"): os.remove(f"{x.out}/rowsv{WR2}/manito_check.loom")
    PN = x.prefill_rows
    assert PN in (0, 8, 16) or PN == 32 and x.prefill_wide or PN in (64, 128, 256) and x.prefill_wide == 2
    PN2 = x.prefill_rows2          # a second, smaller wide pass for what the first leaves over (before the groups of four)
    assert not PN2 or (PN and PN2 < PN and (PN2 in (8, 16) or PN2 == 32 and x.prefill_wide or PN2 in (64, 128) and x.prefill_wide == 2))
    PNS = [n for n in (PN, PN2) if n]
    wides = []
    for PN in PNS:
        wide = R.RowsGen(ns(out=f"{x.out}/rows{PN}", layers=64, tokens=PN, rows=PN, cache_capacity=cap, head="none", kernels="tb", bf16_kernel="v16",
                            skip=[s for s in x.prefill_skip.split(",") if s and s != "fills"], linear_roles=[], verify=False, tag=f"rows{PN}", wide=x.prefill_wide, attention=x.prefill_attention, trace=x.trace == "wide" and PN == x.prefill_rows, trace_row=PN - 1, bf16_rows=bool(x.bf16_rows or x.wide_rows)))
        wide.build()
        for f in ("manito_check.loom",):   # the stand-alone test wrapper of gen_rows is not part of this package
            if os.path.exists(f"{x.out}/rows{PN}/{f}"): os.remove(f"{x.out}/rows{PN}/{f}")
        wides.append(wide)
    PN = x.prefill_rows; wide = wides[0] if wides else None
    ids = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "draft_vocab", x.draft_vocab + ".json")))["ids"] if x.draft_vocab else []
    nv = len(ids)
    os.makedirs(f"{x.out}/mtp", exist_ok=True)
    mtp_text = M.mtp_head(one, cap, draft_head=True, vocab_rows=nv)
    FILL_SIG = M.FILL_SIG
    if WR:   # the fill command takes its hidden state from any row of a wide pass
        assert mtp_text.count("range(%hidden_row, 0, 3)") == 1
        mtp_text = mtp_text.replace("range(%hidden_row, 0, 3)", "range(%hidden_row, 0, 63)"); FILL_SIG = FILL_SIG.replace("range(%hidden_row, 0, 3)", "range(%hidden_row, 0, 63)")
    if nv:
        mtp_text += "\n" + M.draft_vocab_files(ids, f"view<{VOCAB * 2880}xi8>")
    open(f"{x.out}/mtp/manito_mtp.loom", "w").write("// GENERATED by engine/gen_serve.py - do not edit.\n// NextN (MTP) block: draft step and cache fill.\n\n" + mtp_text)

    # ---- persistent regions inside the output buffer -------------------------------------------------
    dims = 8 + x.max_output
    regions, cursor = {}, 0
    def region(name, nbytes):
        nonlocal cursor
        size = (nbytes + 4095) // 4096 * 4096
        regions[name] = (cursor, size); cursor += size
    region("result", dims * 4)
    for n in ("state", "control", "verify_control", "commit_control", "head_control0", "head_control1", "head_control2", "head_control3",
              "current_token", "predictions"):
        region(n, 4096)
    if x.cache:
        region("probe", 4096); region("context_ids", cap * 4)
    CK = x.ckpt_slots
    assert not CK or x.cache, "--ckpt-slots needs --cache"
    if CK: region("ckpt", 4096)
    total = cursor
    # Buffers that the model's sub-commands slice again are persistent roots of their own: a view of a root
    # cannot be sliced again across a command call (Loom 0.2.0 does not resolve its range).
    roots = [("verify_tokens", 4096), ("carry", (H * 4 + 4095) // 4096 * 4096), ("tables", 4096), ("gdn_state", 48 * GDN_LAYER_BYTES),
             ("attention_cache", 16 * 2 * cap * G.CACHE_TOKEN_BYTES), ("mtp_cache", 2 * cap * G.CACHE_TOKEN_BYTES)]
    if nv:
        roots += [("draft_ids", nv * 4), ("draft_weight", nv * 2880)]
    if x.trace:
        roots += [("trace", R.TRACE_SLOTS * H * 4)]
    CARRY_WORDS = (H * 4 + 4095) // 4096 * 4096 // 4; GDN_WORDS = 48 * GDN_LAYER_BYTES // 4; SLOT_WORDS = GDN_WORDS + CARRY_WORDS
    if CK:
        roots += [("ckpt_slots", CK * SLOT_WORDS * 4)]
    root_names = [n for n, _ in roots]
    assert x.trace != "wide" or PN
    tr_arg, tr_ty, tr_decl = (", %trace", ", buffer", ", %trace: buffer") if x.trace == "verify" else ("", "", "")
    trw_arg, trw_ty, trw_decl = (", %trace", ", buffer", ", %trace: buffer") if x.trace == "wide" else ("", "", "")
    SIG = "launch(%parameters: buffer, %input: buffer, %output: buffer, %store: buffer, " + ", ".join(f"%{n}: buffer" for n in root_names) + ")"
    class Types(dict):   # regions of the store are views; roots and allocas are plain buffers
        def __missing__(self, key):
            return "buffer"
    ty = Types({n: f"view<{s}xi8>" for n, (o, s) in regions.items()})
    def views(names):
        return "".join(f"  %{n}_offset = index.constant {regions[n][0]} : offset\n  %{n} = buffer.view %store[%{n}_offset] : buffer -> {ty[n]}\n" for n in names if n in regions)
    T = lambda *names: ", ".join(ty[n] if n in regions else "buffer" for n in names)  # noqa: E731
    al = G.Gen.alloca
    head = "// GENERATED by engine/gen_serve.py - do not edit.\n// Small programs for repeated execution. Persistent state lives in device roots that outlive every execution:\n// %store (result and control records, as regions) and one root per buffer the model slices itself.\n// %output is the service's result buffer; the programs do not use it.\n\n"
    decls = ("kernel.decl @manito_zero_f32(%count: index) launch(%count_l: index, %storage: buffer)\n\n"
             "kernel.decl @manito_fill_tables() launch(%tables: buffer)\n\n"
             "kernel.decl @manito_copy_f32(%count: index) launch(%count_l: index, %target_first: index, %target_capacity: index, %source: buffer, %target: buffer)\n\n"
             "kernel.decl @manito_serve_init_state() launch(%max_prompt: index, %input: buffer, %state: buffer, %control: buffer, %verify_control: buffer, %commit_control: buffer, %head_control0: buffer, %head_control1: buffer, %head_control2: buffer, %head_control3: buffer, %current_token: buffer, %verify_tokens: buffer)\n\n"
             "kernel.decl @manito_serve_prompt_advance() launch(%max_prompt: index, %input: buffer, %state: buffer, %control: buffer, %current_token: buffer)\n\n"
             "kernel.decl @manito_serve_accept() launch(%output_capacity: index, %end_token0: index, %end_token1: index, %context_capacity: index, %force_reject: index, %tokens: buffer, %predictions: buffer, %state: buffer, %verify_control: buffer, %commit_control: buffer, %head_control0: buffer, %head_control1: buffer, %head_control2: buffer, %head_control3: buffer, %output: buffer)\n\n"
             "kernel.decl @manito_serve_gather() launch(%state: buffer, %rows: buffer, %target: buffer)\n\n"
             "kernel.decl @manito_serve_resume_state() launch(%output_capacity: index, %input: buffer, %state: buffer)\n\n"
             "kernel.decl @manito_serve_prompt4_begin() launch(%max_prompt: index, %input: buffer, %state: buffer, %tokens: buffer, %rows_control: buffer, %commit_record: buffer, %head0: buffer, %head1: buffer, %head2: buffer, %head3: buffer)\n\n"
             "kernel.decl @manito_serve_prompt4_end() launch(%max_prompt: index, %input: buffer, %state: buffer, %control: buffer, %current_token: buffer)\n\n"
             "kernel.decl @manito_serve_take_last_row() launch(%rows: buffer, %target: buffer)\n\n"
             + ("kernel.decl @manito_serve_probe() launch(%max_prompt: index, %context_capacity: index, %input: buffer, %state: buffer, %context: buffer, %probe: buffer)\n\n"
                "kernel.decl @manito_serve_context_init() launch(%max_prompt: index, %context_capacity: index, %input: buffer, %context: buffer, %probe: buffer)\n\n"
                "kernel.decl @manito_serve_extend_state() launch(%max_prompt: index, %context_capacity: index, %input: buffer, %state: buffer, %control: buffer, %verify_control: buffer, %commit_control: buffer, %head_control0: buffer, %head_control1: buffer, %head_control2: buffer, %head_control3: buffer, %current_token: buffer, %verify_tokens: buffer, %context: buffer, %probe: buffer)\n\n"
                "kernel.decl @manito_serve_context_append() launch(%output_capacity: index, %context_capacity: index, %state: buffer, %result: buffer, %context: buffer)\n\n"
                "kernel.decl @manito_serve_seal() launch(%probe: buffer)\n\n" if x.cache else "")
             + ("kernel.decl @manito_ckpt_clear() launch(%table: buffer)\n\n"
                "kernel.decl @manito_ckpt_select() launch(%max_prompt: index, %context_capacity: index, %slot_count: index, %input: buffer, %state: buffer, %context: buffer, %probe: buffer, %table: buffer)\n\n"
                "kernel.decl @manito_ckpt_begin() launch(%slot_count: index, %probe: buffer, %table: buffer, %gate: buffer)\n\n"
                "kernel.decl @manito_ckpt_plan_end() launch(%group: index, %coarse_group: index, %end_margin: index, %slot_count: index, %input: buffer, %state: buffer, %table: buffer, %gate: buffer)\n\n"
                "kernel.decl @manito_ckpt_plan_at() launch(%group: index, %coarse_group: index, %slot_count: index, %input: buffer, %state: buffer, %table: buffer, %gate: buffer)\n\n"
                "kernel.decl @manito_ckpt_store(%gate: buffer, %count: index) launch(%count_l: index, %live_first: index, %live_words: index, %slot_words: index, %slot_first: index, %slot_count: index, %gate_l: buffer, %live: buffer, %slots: buffer)\n\n"
                "kernel.decl @manito_ckpt_load(%gate: buffer, %count: index) launch(%count_l: index, %live_first: index, %live_words: index, %slot_words: index, %slot_first: index, %slot_count: index, %gate_l: buffer, %live: buffer, %slots: buffer)\n\n"
                "kernel.decl @manito_ckpt_report() launch(%output_capacity: index, %table: buffer, %result: buffer)\n\n" if CK else "")
             + "kernel.decl @manito_serve_clear_commit() launch(%commit_control: buffer)\n\n"
             + M.TOKEN_DECL + "\n\n"
             "command.decl @manito_output_norm() launch(%parameters: buffer, %residual: buffer, %normalized: buffer)\n\n"
             f"command.decl @manito_mtp_step{M.step_sig(nv)}\n\ncommand.decl @manito_mtp_fill{FILL_SIG}\n\n" + M.ROWS_DECL.replace("%capture: buffer)", "%capture: buffer" + tr_decl + ")") + "\n\n"
             "command.decl @manito_output_norm_rows() launch(%parameters: buffer, %residual: buffer, %normalized: buffer)\n\n"
             "command.decl @manito_output_head_rows() launch(%parameters: buffer, %normalized: buffer, %logits: buffer, %token_ids: buffer)\n\n"
             "command.decl @manito_gdn_commit() launch(%parameters: buffer, %capture: buffer, %control: buffer, %gdn_state: buffer)\n\n"
             + ("command.decl @manito_draft_vocab_build() launch(%parameters: buffer, %draft_ids: buffer, %draft_weight: buffer)\n\n" if nv else ""))
    controls = ("state", "control", "verify_control", "commit_control", "head_control0", "head_control1", "head_control2", "head_control3")
    # ---- prefix checkpoints (kernels/ckpt.loom); every text below is empty without --ckpt-slots
    ck_views = ("ckpt",) if CK else ()
    ck_consts = (f"  %ckpt_count = index.constant {CK} : index\n  %ckpt_zero = index.constant 0 : index\n  %ckpt_gdn_words = index.constant {GDN_WORDS} : index\n"
                 f"  %ckpt_carry_words = index.constant {CARRY_WORDS} : index\n  %ckpt_slot_words = index.constant {SLOT_WORDS} : index\n") if CK else ""
    def ck_copy(kernel, gate):
        """the two gated copies of one slot: recurrent state, then the carry"""
        sig = "[buffer, index](index, index, index, index, index, index, buffer, buffer, buffer)"
        return (f"  kernel.launch @manito_ckpt_{kernel}[%{gate}, %ckpt_gdn_words](%ckpt_gdn_words, %ckpt_zero, %ckpt_gdn_words, %ckpt_slot_words, %ckpt_zero, %ckpt_count, %{gate}, %gdn_state, %ckpt_slots) : {sig}\n"
                f"  kernel.launch @manito_ckpt_{kernel}[%{gate}, %ckpt_carry_words](%ckpt_carry_words, %ckpt_zero, %ckpt_carry_words, %ckpt_slot_words, %ckpt_gdn_words, %ckpt_count, %{gate}, %carry, %ckpt_slots) : {sig}\n")
    def ck_save(group):
        """end of a prompt stage that consumed `group` tokens: the request's two save targets (kernels/ckpt.loom manito_ckpt_plan_end, manito_ckpt_plan_at)"""
        if not CK: return ""
        t = ck_consts + f"  %ckpt_group = index.constant {group} : index\n  %ckpt_coarse = index.constant {x.prefill_rows or (4 if group >= 4 else 1)} : index\n  %ckpt_margin = index.constant {x.ckpt_end_margin} : index\n"
        t += (al("ckpt_gate0", 4096) + "\n"
              f"  kernel.launch @manito_ckpt_plan_end(%ckpt_group, %ckpt_coarse, %ckpt_margin, %ckpt_count, %input, %state, %ckpt, %ckpt_gate0) : (index, index, index, index, buffer, {ty['state']}, {ty['ckpt']}, buffer)\n"
              + ck_copy("store", "ckpt_gate0") + al("ckpt_gate1", 4096) + "\n"
              f"  kernel.launch @manito_ckpt_plan_at(%ckpt_group, %ckpt_coarse, %ckpt_count, %input, %state, %ckpt, %ckpt_gate1) : (index, index, index, buffer, {ty['state']}, {ty['ckpt']}, buffer)\n"
              + ck_copy("store", "ckpt_gate1"))
        return t
    init = f"""// Once per request.
command.def public @manito_serve_init() {SIG} {{
{views(("result",) + controls + ("current_token", "verify_tokens", "tables", "carry", "gdn_state", "context_ids", "probe") + ck_views + (("draft_ids", "draft_weight") if nv else ()))}  %dims = index.constant {dims} : index
  %c{H} = index.constant {H} : index
  %gdn_words = index.constant {48 * GDN_LAYER_BYTES // 4} : index
  %max_prompt = index.constant {x.max_prompt} : index
  kernel.launch @manito_fill_tables(%tables) : ({T('tables')})
  kernel.launch @manito_zero_f32[%gdn_words](%gdn_words, %gdn_state) : [index](index, {T('gdn_state')})
  kernel.launch @manito_zero_f32[%dims](%dims, %result) : [index](index, {T('result')})
  kernel.launch @manito_zero_f32[%c{H}](%c{H}, %carry) : [index](index, {T('carry')})
{"  command.launch @manito_draft_vocab_build(%parameters, %draft_ids, %draft_weight) : (buffer, " + T('draft_ids', 'draft_weight') + ")" + chr(10) if nv else ""}{"  kernel.launch @manito_sample_params(%max_prompt, %input, %state) : (index, buffer, " + T('state') + ")" + chr(10) if x.sampling else ""}{"  kernel.launch @manito_window_reset(%state) : (" + T('state') + ")" + chr(10) if x.wide_rows else ""}  kernel.launch @manito_serve_init_state(%max_prompt, %input, %state, %control, %verify_control, %commit_control, %head_control0, %head_control1, %head_control2, %head_control3, %current_token, %verify_tokens) : (index, buffer, {T(*controls, 'current_token', 'verify_tokens')})
{("  kernel.launch @manito_ckpt_clear(%ckpt) : (" + ty['ckpt'] + ")" + chr(10)) if CK else ""}{("  %context_cap = index.constant " + str(cap) + " : index" + chr(10) + "  kernel.launch @manito_serve_context_init(%max_prompt, %context_cap, %input, %context_ids, %probe) : (index, index, buffer, " + T('context_ids', 'probe') + ")" + chr(10)) if x.cache else ""}  command.return
}}
"""
    prompt = f"""// One prompt token (all but the last): the NextN cache gets (token q, trunk hidden of q - 1), the trunk
// consumes token q, and its normalized hidden state becomes the carry. Then the next token is fetched.
command.def public @manito_serve_prompt() {SIG} {{
{views(("state", "control", "current_token", "tables", "carry", "gdn_state", "attention_cache", "mtp_cache") + ck_views)}  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c{H} = index.constant {H} : index
  %max_prompt = index.constant {x.max_prompt} : index
{al("residual", H * 4)}
{al("normalized", H * 4)}
  command.launch @manito_mtp_fill[%c0, %c1, %c0](%parameters, %current_token, %carry, %control, %mtp_cache, %tables) : [index, index, index](buffer, {T('current_token', 'carry', 'control', 'mtp_cache', 'tables')})
  command.launch @manito_decode_token[%c0, %c1](%parameters, %current_token, %control, %gdn_state, %attention_cache, %residual, %tables) : [index, index](buffer, {T('current_token', 'control', 'gdn_state', 'attention_cache')}, buffer, {T('tables')})
  command.launch @manito_output_norm(%parameters, %residual, %normalized) : (buffer, buffer, buffer)
  kernel.launch @manito_copy_f32[%c{H}](%c{H}, %c0, %c{H}, %normalized, %carry) : [index](index, index, index, buffer, {T('carry')})
  kernel.launch @manito_serve_prompt_advance(%max_prompt, %input, %state, %control, %current_token) : (index, buffer, {T('state', 'control', 'current_token')})
{ck_save(1)}  command.return
}}
"""
    extra_args, extra_types = (", %draft_ids, %draft_weight", ", " + T("draft_ids", "draft_weight")) if nv else ("", "")
    step_types = lambda hidden, hc: f"buffer, {ty['verify_tokens']}, {hidden}, {ty[hc]}, {ty['mtp_cache']}, {ty['tables']}, buffer{extra_types}"  # noqa: E731
    window = ""
    for w in range(K):
        window += f"""  // ---- window {w} of the block
  command.launch @manito_mtp_step[%c0, %c4, %slot1](%parameters, %verify_tokens, %carry, %head_control0, %mtp_cache, %tables, %draft_hidden0{extra_args}) : [index, index, index]({step_types(ty['carry'], 'head_control0')})
  command.launch @manito_mtp_step[%slot1, %c4, %slot2](%parameters, %verify_tokens, %draft_hidden0, %head_control1, %mtp_cache, %tables, %draft_hidden1{extra_args}) : [index, index, index]({step_types('buffer', 'head_control1')})
  command.launch @manito_mtp_step[%slot2, %c4, %slot3](%parameters, %verify_tokens, %draft_hidden1, %head_control2, %mtp_cache, %tables, %draft_hidden2{extra_args}) : [index, index, index]({step_types('buffer', 'head_control2')})
  command.launch @manito_decode_rows[%c0](%parameters, %verify_tokens, %verify_control, %gdn_state, %attention_cache, %rows_residual, %tables, %capture{tr_arg}) : [index](buffer, {T('verify_tokens', 'verify_control', 'gdn_state', 'attention_cache')}, buffer, {T('tables', 'capture')}{tr_ty})
  command.launch @manito_output_norm_rows(%parameters, %rows_residual, %rows_normalized) : (buffer, buffer, buffer)
  command.launch @manito_output_head_rows(%parameters, %rows_normalized, %rows_logits, %predictions) : (buffer, buffer, buffer, {T('predictions')})
"""
        for j in (1, 2, 3):
            window += f"  command.launch @manito_mtp_fill[%slot{j}, %c4, %row{j - 1}](%parameters, %verify_tokens, %rows_normalized, %head_control{j}, %mtp_cache, %tables) : [index, index, index](buffer, {ty['verify_tokens']}, buffer, {T(f'head_control{j}', 'mtp_cache', 'tables')})\n"
        window += f"""  kernel.launch @manito_serve_accept(%dims, %end0, %end1, %context, %force, %verify_tokens, %predictions, %state, %verify_control, %commit_record, %head_control0, %head_control1, %head_control2, %head_control3, %result) : (index, index, index, index, index, {T('verify_tokens', 'predictions', *controls[:1], 'verify_control')}, buffer, {T('head_control0', 'head_control1', 'head_control2', 'head_control3', 'result')})
{("  kernel.launch @manito_serve_context_append(%dims, %context_cap, %state, %result, %context_ids) : (index, index, " + T('state', 'result', 'context_ids') + ")" + chr(10)) if x.cache else ""}  kernel.launch @manito_serve_gather(%state, %rows_normalized, %carry) : ({T('state')}, buffer, {T('carry')})
  command.launch @manito_gdn_commit(%parameters, %capture, %commit_record, %gdn_state) : (buffer, {T('capture')}, buffer, {T('gdn_state')})
  kernel.launch @manito_serve_clear_commit(%commit_record) : (buffer)
"""
    block = f"""// {K} MTP windows. Inactive windows (after the request finished) leave the committed state untouched.
command.def public @manito_serve_block() {SIG} {{
{views(("result",) + tuple(c for c in controls if c != "commit_control") + ("verify_tokens", "predictions", "tables", "carry", "gdn_state", "attention_cache", "mtp_cache", "capture", "context_ids") + (("draft_ids", "draft_weight") if nv else ()))}  %c0 = index.constant 0 : index
{("  %context_cap = index.constant " + str(cap) + " : index" + chr(10)) if x.cache else ""}  %c4 = index.constant 4 : index
  %slot1 = index.constant 1 : index
  %slot2 = index.constant 2 : index
  %slot3 = index.constant 3 : index
  %row0 = index.constant 0 : index
  %row1 = index.constant 1 : index
  %row2 = index.constant 2 : index
  %dims = index.constant {dims} : index
  %end0 = index.constant {END_TOKENS[0]} : index
  %end1 = index.constant {END_TOKENS[1]} : index
  %context = index.constant {cap} : index
  %force = index.constant 0 : index
{al("draft_hidden0", H * 4)}
{al("draft_hidden1", H * 4)}
{al("draft_hidden2", H * 4)}
{al("rows_residual", 4 * H * 4)}
{al("rows_normalized", 4 * H * 4)}
{al("rows_logits", 4 * VOCAB * 4)}
{al("capture", 48 * R.TRANSITION_BYTES)}
  // The commit record lives only inside one execution: its row count also sets the workgroup counts of the
  // gated commit kernels, which need a plain buffer. It starts at 0 rows, so a window that finds the request
  // finished commits nothing.
{al("commit_record", 4096)}
  kernel.launch @manito_serve_clear_commit(%commit_record) : (buffer)
{window}  command.return
}}
"""
    wide_stages = ()
    if WR:
        dv = ("draft_ids", "draft_weight") if nv else ()
        def draft_tail():
            t = f"""  // ---- the NEXT window: records at the new position, three NextN drafts, then the copy-source plan
  kernel.launch @manito_window_records(%c4, %context_cap, %state, %next_control, %next_heads) : (index, index, {T('state')}, buffer, buffer)
"""
            for r in range(3):
                t += f"  %next_head_offset{r} = index.constant {r * 4096} : offset\n  %next_head{r} = buffer.view %next_heads[%next_head_offset{r}] : buffer -> view<4096xi8>\n"
            hid = ["%carry", "%draft_hidden0", "%draft_hidden1"]; hid_ty = [ty["carry"], "buffer", "buffer"]
            for r in range(3):
                t += (f"  command.launch @manito_mtp_step[%slot{r}, %c4, %slot{r + 1}](%parameters, %verify_tokens, {hid[r]}, %next_head{r}, %mtp_cache, %tables, %draft_hidden{r}{extra_args}) : "
                      f"[index, index, index](buffer, {ty['verify_tokens']}, {hid_ty[r]}, view<4096xi8>, {ty['mtp_cache']}, {ty['tables']}, buffer{extra_types})\n")
            t += f"  kernel.launch @manito_window_scan(%context_cap, %cWR, %state, %verify_tokens, %context_ids, %scan) : (index, index, {T('state', 'verify_tokens', 'context_ids')}, buffer)\n"
            t += f"  kernel.launch @manito_window_plan(%context_cap, %cWR, %cWR2, %state, %verify_tokens, %context_ids, %scan) : (index, index, index, {T('state', 'verify_tokens', 'context_ids')}, buffer)\n"
            return t
        tail_allocas = "\n".join([al("draft_hidden0", H * 4), al("draft_hidden1", H * 4), al("draft_hidden2", H * 4), al("next_control", 4096), al("next_heads", 4 * 4096), al("scan", 4096)])
        tail_consts = f"""  %c0 = index.constant 0 : index
  %c4 = index.constant 4 : index
  %cWR = index.constant {WR} : index
  %cWR2 = index.constant {WR2} : index
  %context_cap = index.constant {cap} : index
""" + "".join(f"  %slot{r} = index.constant {r} : index\n" for r in range(max(WR, WR2, 4)))
        draft_stage = f"""// WIDE WINDOWS, start of generation (after the prompt, or when a request continues): the drafts and the plan of
// the first window. Every window stage ends with the same steps for the window after it.
command.def public @manito_serve_draft() {SIG} {{
{views(("state", "verify_tokens", "tables", "carry", "mtp_cache", "context_ids") + dv)}{tail_consts}{tail_allocas}
{draft_tail()}  command.return
}}
"""
        def window_stage(n):
            tag = "rows" if n == 4 else f"rowsv{n}"
            commit = "manito_gdn_commit" if n == 4 else f"manito_gdn_commit_{tag}"
            tb = n * (R.QKV + 2 * R.GATE) * 4
            fills = ""
            for j in range(1, n):
                fills += (f"  %head_offset{j} = index.constant {j * 4096} : offset\n  %head{j} = buffer.view %heads[%head_offset{j}] : buffer -> view<4096xi8>\n"
                          f"  command.launch @manito_mtp_fill[%slot{j}, %cRows, %slot{j - 1}](%parameters, %verify_tokens, %rows_normalized, %head{j}, %mtp_cache, %tables) : "
                          f"[index, index, index](buffer, {ty['verify_tokens']}, buffer, view<4096xi8>, {T('mtp_cache', 'tables')})\n")
            # CONTEXT END: a window may emit up to WR tokens, and the stage then still runs three draft steps at the new
            # position. The request therefore stops while WR + 4 positions remain (`room`): the last window ends at most
            # at capacity - 4, and the drafts after it stay below capacity. (With room = 8, a wide window could end exactly
            # at the capacity and the drafts wrote past the NextN cache: GPU page fault and reset, 2026-11-20 09:19.)
            sample = ""
            if x.sampling:
                sample = (al("sample_gate", 4096) + f"\n  %cVocab = index.constant {VOCAB} : index\n  %cColumns = index.constant {SAMPLE_COLUMNS} : index\n"
                          f"  kernel.launch @manito_sample_gate(%cRows, %state, %sample_gate) : (index, {T('state')}, buffer)\n"
                          f"  kernel.launch @manito_sample_rows[%sample_gate](%cRows, %cVocab, %cColumns, %state, %rows_logits, %predictions) : [buffer](index, index, index, {T('state')}, buffer, {T('predictions')})\n")
            return f"""// WIDE WINDOWS: one window of {n} rows{' (the verified 4-row pass)' if n == 4 else ' (rows 4.. hold copy drafts planned by the previous stage)'}{' - BIG window, only after a streak' if n == WR2 else ''}: verify, emit, commit,
// then the drafts and the plan of the next window.
command.def public @manito_serve_window{n}() {SIG} {{
{views(("result", "state", "verify_tokens", "predictions", "tables", "carry", "gdn_state", "attention_cache", "mtp_cache", "context_ids") + dv)}{tail_consts}  %cRows = index.constant {n} : index
  %dims = index.constant {dims} : index
  %end0 = index.constant {END_TOKENS[0]} : index
  %end1 = index.constant {END_TOKENS[1]} : index
  %context = index.constant {cap} : index
  %force = index.constant 0 : index
  %room = index.constant {max(8, WR) + 4} : index
  %stat = index.constant {dims - (4 if n == WR2 else 2)} : index
{tail_allocas}
{al("rows_residual", n * H * 4)}
{al("rows_normalized", n * H * 4)}
{al("rows_logits", n * VOCAB * 4)}
{al("capture", 48 * tb)}
{al("commit_record", 4096)}
{al("rows_control", 4096)}
{al("heads", n * 4096)}
  kernel.launch @manito_serve_clear_commit(%commit_record) : (buffer)
  kernel.launch @manito_window_records(%cRows, %context_cap, %state, %rows_control, %heads) : (index, index, {T('state')}, buffer, buffer)
  command.launch @manito_decode_{tag}[%c0](%parameters, %verify_tokens, %rows_control, %gdn_state, %attention_cache, %rows_residual, %tables, %capture) : [index](buffer, {ty['verify_tokens']}, buffer, {T('gdn_state', 'attention_cache')}, buffer, {ty['tables']}, buffer)
  command.launch @manito_output_norm_{tag}(%parameters, %rows_residual, %rows_normalized) : (buffer, buffer, buffer)
  command.launch @manito_output_head_{tag}(%parameters, %rows_normalized, %rows_logits, %predictions) : (buffer, buffer, buffer, {T('predictions')})
{sample}{fills}  kernel.launch @manito_window_accept{n}(%dims, %end0, %end1, %context, %force, %room, %stat, %verify_tokens, %predictions, %state, %commit_record, %result) : (index, index, index, index, index, index, index, {T('verify_tokens', 'predictions', 'state')}, buffer, {T('result')})
  kernel.launch @manito_window_append(%dims, %context_cap, %state, %result, %context_ids) : (index, index, {T('state', 'result', 'context_ids')})
  kernel.launch @manito_window_gather{n}(%state, %rows_normalized, %carry) : ({T('state')}, buffer, {T('carry')})
  command.launch @{commit}(%parameters, %capture, %commit_record, %gdn_state) : (buffer, buffer, buffer, {T('gdn_state')})
  kernel.launch @manito_serve_clear_commit(%commit_record) : (buffer)
{draft_tail()}  command.return
}}
"""
        wide_stages = (draft_stage, window_stage(4), window_stage(WR)) + ((window_stage(WR2),) if WR2 else ())
        if STAGE_SKIP:     # timing ablation: drop whole steps of the stages (a command.launch may span one line only)
            wide_stages = tuple("\n".join(l for l in st.split("\n") if not any(l.lstrip().startswith(pat) for pat in STAGE_SKIP)) for st in wide_stages)
        tagw = f"rowsv{WR}"
        decls += ("kernel.decl @manito_window_records() launch(%rows: index, %context_capacity: index, %state: buffer, %rows_control: buffer, %heads: buffer)\n\n"
                  + "".join(f"kernel.decl @manito_window_accept{n}() launch(%output_capacity: index, %end_token0: index, %end_token1: index, %context_capacity: index, %force_reject: index, %window_room: index, %stat_slot: index, %tokens: buffer, %predictions: buffer, %state: buffer, %commit_control: buffer, %output: buffer)\n\n"
                            f"kernel.decl @manito_window_gather{n}() launch(%state: buffer, %rows: buffer, %target: buffer)\n\n" for n in (4, WR) + ((WR2,) if WR2 else ()))
                  + "kernel.decl @manito_window_append() launch(%output_capacity: index, %context_capacity: index, %state: buffer, %result: buffer, %context: buffer)\n\n"
                  + "kernel.decl @manito_window_scan() launch(%context_capacity: index, %rows: index, %state: buffer, %tokens: buffer, %context: buffer, %scan: buffer)\n\n"
                  + "kernel.decl @manito_window_plan() launch(%context_capacity: index, %rows: index, %rows2: index, %state: buffer, %tokens: buffer, %context: buffer, %scan: buffer)\n\n"
                  + "kernel.decl @manito_window_reset() launch(%state: buffer)\n\n"
                  + f"command.decl @manito_decode_{tagw}(%token_first: index) launch(%parameters: buffer, %token_ids: buffer, %control: buffer, %gdn_state: buffer, %attention_cache: buffer, %residual: buffer, %tables: buffer, %capture: buffer) where [range(%token_first, 0, 4095)]\n\n"
                  + f"command.decl @manito_output_norm_{tagw}() launch(%parameters: buffer, %residual: buffer, %normalized: buffer)\n\n"
                  + f"command.decl @manito_output_head_{tagw}() launch(%parameters: buffer, %normalized: buffer, %logits: buffer, %token_ids: buffer)\n\n"
                  + f"command.decl @manito_gdn_commit_{tagw}() launch(%parameters: buffer, %capture: buffer, %control: buffer, %gdn_state: buffer)\n\n")
        if WR2:
            t2 = f"rowsv{WR2}"
            decls += (f"command.decl @manito_decode_{t2}(%token_first: index) launch(%parameters: buffer, %token_ids: buffer, %control: buffer, %gdn_state: buffer, %attention_cache: buffer, %residual: buffer, %tables: buffer, %capture: buffer) where [range(%token_first, 0, 4095)]\n\n"
                      + f"command.decl @manito_output_norm_{t2}() launch(%parameters: buffer, %residual: buffer, %normalized: buffer)\n\n"
                      + f"command.decl @manito_output_head_{t2}() launch(%parameters: buffer, %normalized: buffer, %logits: buffer, %token_ids: buffer)\n\n"
                      + f"command.decl @manito_gdn_commit_{t2}() launch(%parameters: buffer, %capture: buffer, %control: buffer, %gdn_state: buffer)\n\n")
    if x.sampling:
        decls += ("kernel.decl @manito_sample_params() launch(%max_prompt: index, %input: buffer, %state: buffer)\n\n"
                  "kernel.decl @manito_sample_gate() launch(%rows: index, %state: buffer, %gate: buffer)\n\n"
                  "kernel.decl @manito_sample_rows(%gate: buffer) launch(%rows_value: index, %stride_value: index, %columns_value: index, %state: buffer, %logits: buffer, %token_ids: buffer)\n\n")
    resume = f"""// Continue the previous request (it must have stopped at its token budget) with a new budget.
command.def public @manito_serve_resume() {SIG} {{
{views(("state",))}  %dims = index.constant {dims} : index
{("  %max_prompt = index.constant " + str(x.max_prompt) + " : index" + chr(10) + "  kernel.launch @manito_sample_params(%max_prompt, %input, %state) : (index, buffer, " + T('state') + ")" + chr(10)) if x.sampling else ""}  kernel.launch @manito_serve_resume_state(%dims, %input, %state) : (index, buffer, {T('state')})
  command.return
}}
"""
    fills4 = "".join(f"  command.launch @manito_mtp_fill[%slot{r}, %c4, %row{max(r - 1, 0)}](%parameters, %prompt_tokens, {'%carry' if r == 0 else '%rows_normalized'}, %prompt_head{r}, %mtp_cache, %tables) : [index, index, index](buffer, buffer, buffer, buffer, buffer, buffer)\n" for r in range(4))
    prompt4 = f"""// Four prompt tokens in one execution: the same 4-row pass and state commit as a generation window, without
// drafts, output head or acceptance. The NextN cache gets (token q + r, trunk hidden of q + r - 1) for the four
// positions; the last row's hidden state carries on.
command.def public @manito_serve_prompt4() {SIG} {{
{views(("state", "control", "current_token") + ck_views)}  %c0 = index.constant 0 : index
  %c4 = index.constant 4 : index
  %slot0 = index.constant 0 : index
  %slot1 = index.constant 1 : index
  %slot2 = index.constant 2 : index
  %slot3 = index.constant 3 : index
  %row0 = index.constant 0 : index
  %row1 = index.constant 1 : index
  %row2 = index.constant 2 : index
  %max_prompt = index.constant {x.max_prompt} : index
{al("prompt_tokens", 4096)}
{al("rows_control", 4096)}
{al("commit_record", 4096)}
{al("prompt_head0", 4096)}
{al("prompt_head1", 4096)}
{al("prompt_head2", 4096)}
{al("prompt_head3", 4096)}
{al("rows_residual", 4 * H * 4)}
{al("rows_normalized", 4 * H * 4)}
{al("capture", 48 * R.TRANSITION_BYTES)}
  kernel.launch @manito_serve_prompt4_begin(%max_prompt, %input, %state, %prompt_tokens, %rows_control, %commit_record, %prompt_head0, %prompt_head1, %prompt_head2, %prompt_head3) : (index, buffer, {T('state')}, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  command.launch @manito_decode_rows[%c0](%parameters, %prompt_tokens, %rows_control, %gdn_state, %attention_cache, %rows_residual, %tables, %capture{tr_arg}) : [index](buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer{tr_ty})
  command.launch @manito_output_norm_rows(%parameters, %rows_residual, %rows_normalized) : (buffer, buffer, buffer)
{fills4}  kernel.launch @manito_serve_take_last_row(%rows_normalized, %carry) : (buffer, buffer)
  command.launch @manito_gdn_commit(%parameters, %capture, %commit_record, %gdn_state) : (buffer, buffer, buffer, buffer)
  kernel.launch @manito_serve_prompt4_end(%max_prompt, %input, %state, %control, %current_token) : (index, buffer, {T('state', 'control', 'current_token')})
{ck_save(4)}  command.return
}}
"""
    promptns = []
    for PN in PNS:
        fillsn = ""
        for r in range(PN):
            hidden = "%carry" if r == 0 else f"%hidden{r}"
            if r:   # the fill command slices its hidden buffer itself, so it needs a whole buffer, not a view: copy the row out
                fillsn += (al(f"hidden{r}", H * 4) + f"\n  %hidden_row{r} = index.constant {r - 1} : index\n"
                           f"  kernel.launch @manito_serve_take_row(%hidden_row{r}, %rows_normalized, %hidden{r}) : (index, buffer, buffer)\n")
            fillsn += (f"  %head_offset{r} = index.constant {r * 4096} : offset\n  %head{r} = buffer.view %prompt_heads[%head_offset{r}] : buffer -> view<4096xi8>\n  %slot{r} = index.constant {r} : index\n"
                       f"  command.launch @manito_mtp_fill[%slot{r}, %cN, %c0](%parameters, %prompt_tokens, {hidden}, %head{r}, %mtp_cache, %tables) : [index, index, index](buffer, buffer, buffer, view<4096xi8>, buffer, buffer)\n")
        if "fills" in x.prefill_skip.split(","): fillsn = ""
        promptn = f"""// {PN} prompt tokens in one execution: an {PN}-row pass that advances the recurrent state and the attention
// cache directly (no drafts, no output head, no speculation, so nothing to commit afterwards). The NextN cache
// gets (token q + r, trunk hidden of q + r - 1) for the {PN} positions; the last row's hidden state carries on.
command.def public @manito_serve_prompt{PN}() {SIG} {{
{views(("state", "control", "current_token") + ck_views)}  %c0 = index.constant 0 : index
  %cN = index.constant {PN} : index
  %last_row = index.constant {PN - 1} : index
  %max_prompt = index.constant {x.max_prompt} : index
{al("prompt_tokens", 4096)}
{al("rows_control", 4096)}
{al("prompt_heads", PN * 4096)}
{al("rows_residual", PN * H * 4)}
{al("rows_normalized", PN * H * 4)}
  kernel.launch @manito_serve_promptn_begin(%max_prompt, %cN, %input, %state, %prompt_tokens, %rows_control, %prompt_heads) : (index, index, buffer, {T('state')}, buffer, buffer, buffer)
  command.launch @manito_decode_rows{PN}[%c0](%parameters, %prompt_tokens, %rows_control, %gdn_state, %attention_cache, %rows_residual, %tables{trw_arg}) : [index](buffer, buffer, buffer, buffer, buffer, buffer, buffer{trw_ty})
  command.launch @manito_output_norm_rows{PN}(%parameters, %rows_residual, %rows_normalized) : (buffer, buffer, buffer)
{fillsn}  kernel.launch @manito_serve_take_row(%last_row, %rows_normalized, %carry) : (index, buffer, buffer)
  kernel.launch @manito_serve_promptn_end(%max_prompt, %cN, %input, %state, %control, %current_token) : (index, index, buffer, {T('state', 'control', 'current_token')})
{ck_save(PN)}  command.return
}}
"""
        decls += (("kernel.decl @manito_serve_promptn_begin() launch(%max_prompt: index, %count: index, %input: buffer, %state: buffer, %tokens: buffer, %rows_control: buffer, %heads: buffer)\n\n"
                  "kernel.decl @manito_serve_promptn_end() launch(%max_prompt: index, %count: index, %input: buffer, %state: buffer, %control: buffer, %current_token: buffer)\n\n"
                  "kernel.decl @manito_serve_take_row() launch(%row: index, %rows: buffer, %target: buffer)\n\n" if PN == PNS[0] else "")
                  + f"command.decl @manito_decode_rows{PN}(%token_first: index) launch(%parameters: buffer, %token_ids: buffer, %control: buffer, %gdn_state: buffer, %attention_cache: buffer, %residual: buffer, %tables: buffer{trw_decl}) where [range(%token_first, 0, 4095)]\n\n"
                  f"command.decl @manito_output_norm_rows{PN}() launch(%parameters: buffer, %residual: buffer, %normalized: buffer)\n\n")
        promptns.append(promptn)
    PN = x.prefill_rows
    cache_stages = ()
    if x.cache:
        cache_stages = (f"""// PROMPT CACHE, first step of a request: does it start with the tokens the kept state stands for?
command.def public @manito_serve_cache_probe() {SIG} {{
{views(("state", "context_ids", "probe") + ck_views)}  %max_prompt = index.constant {x.max_prompt} : index
  %context_cap = index.constant {cap} : index
  kernel.launch @manito_serve_probe(%max_prompt, %context_cap, %input, %state, %context_ids, %probe) : (index, index, buffer, {T('state', 'context_ids', 'probe')})
{(ck_consts + "  kernel.launch @manito_ckpt_select(%max_prompt, %context_cap, %ckpt_count, %input, %state, %context_ids, %probe, %ckpt) : (index, index, index, buffer, " + T('state', 'context_ids', 'probe', 'ckpt') + ")" + chr(10)) if CK else ""}  command.return
}}
""", f"""// PROMPT CACHE, instead of init when the probe matched: keep the recurrent state, the caches and the carry;
// new counters and window records; prompt processing resumes at the base position.
command.def public @manito_serve_cache_extend() {SIG} {{
{views(("result",) + controls + ("current_token", "context_ids", "probe") + ck_views)}  %max_prompt = index.constant {x.max_prompt} : index
  %context_cap = index.constant {cap} : index
  %dims = index.constant {dims} : index
  kernel.launch @manito_zero_f32[%dims](%dims, %result) : [index](index, {T('result')})
{(ck_consts + al("ckpt_gate", 4096) + chr(10) + "  kernel.launch @manito_ckpt_begin(%ckpt_count, %probe, %ckpt, %ckpt_gate) : (index, " + T('probe', 'ckpt') + ", buffer)" + chr(10) + ck_copy("load", "ckpt_gate")) if CK else ""}{"  kernel.launch @manito_sample_params(%max_prompt, %input, %state) : (index, buffer, " + T('state') + ")" + chr(10) if x.sampling else ""}{"  kernel.launch @manito_window_reset(%state) : (" + T('state') + ")" + chr(10) if x.wide_rows else ""}  kernel.launch @manito_serve_extend_state(%max_prompt, %context_cap, %input, %state, %control, %verify_control, %commit_control, %head_control0, %head_control1, %head_control2, %head_control3, %current_token, %verify_tokens, %context_ids, %probe) : (index, index, buffer, {T(*controls, 'current_token')}, buffer, {T('context_ids', 'probe')})
  command.return
}}
""", f"""// PROMPT CACHE, end of a request that ran to its end: its state may be continued.
command.def public @manito_serve_cache_seal() {SIG} {{
{views(("probe",) + (("result",) if CK else ()) + ck_views)}  kernel.launch @manito_serve_seal(%probe) : ({T('probe')})
{("  %dims = index.constant " + str(dims) + " : index" + chr(10) + "  kernel.launch @manito_ckpt_report(%dims, %ckpt, %result) : (index, " + T('ckpt', 'result') + ")" + chr(10)) if CK else ""}  command.return
}}
""")
    # Every stage must use the same parameter tensors (one shared weight placement, see kernels/util.loom
    # manito_claim): collect every tensor any generated program names and claim them all, in one fixed
    # order, at the top of each stage.
    claimed = {}
    for f in sorted(glob.glob(f"{x.out}/*/*.loom")):
        if f.endswith("manito_serve.loom"):
            continue   # this file's own previous output
        for key, ty_ in re.findall(r'command\.parameter %parameters, "([^"]+)" : (view<[^>]+>)', open(f).read()):
            claimed.setdefault(key, ty_)
    claim = ("// Claims every parameter tensor of the model (no work is dispatched): gives all stage programs the\n// same parameter set.\n"
             "command.def @manito_claim_parameters() launch(%parameters: buffer) {\n"
             + "".join(f'  %p{i} = command.parameter %parameters, "{key}" : {ty_}\n  kernel.launch @manito_claim(%p{i}) : ({ty_})\n' for i, (key, ty_) in enumerate(sorted(claimed.items())))
             + "  command.return\n}\n")
    claim_launch = "  command.launch @manito_claim_parameters(%parameters) : (buffer)\n"
    stages = [s.replace(SIG + " {\n", SIG + " {\n" + claim_launch, 1) for s in (init, prompt) + (() if WR else (block,)) + (resume, prompt4) + tuple(promptns) + cache_stages + wide_stages]
    assert all(claim_launch in s for s in stages)
    decls += "kernel.decl @manito_claim() launch(%tensor: buffer)\n\n"
    open(f"{x.out}/mtp/manito_serve.loom", "w").write(head + decls + claim + "\n" + "\n".join(stages))
    fmts = sorted(set(one.used_formats) | set(rows.used_formats) | set().union(*[set(w.used_formats) for w in wides]) | (set(widev.used_formats) if widev else set()) | (set(widev2.used_formats) if widev2 else set()))
    json.dump({"layers": 64, "dims": dims, "cache_capacity": cap, "windows_per_block": K, "max_output": x.max_output, "max_prompt": x.max_prompt,
               "draft_vocab": x.draft_vocab, **({"ckpt_slots": CK, "ckpt_slot_bytes": SLOT_WORDS * 4, "ckpt_offset": regions["ckpt"][0], "ckpt_end_margin": x.ckpt_end_margin, "ckpt_coarse_group": x.prefill_rows or 4} if CK else {}), "kv_bits": x.kv_bits, **({"kv_pair": True} if x.kv_pair else {}), **({"kv_quad": True} if x.kv_quad else {}), **({"kv_pre2": True} if x.kv_pre2 else {}), **({"kv_wide": True} if x.kv_wide else {}), **({"kv_rot": True} if x.kv_rot else {}), "cache_token_bytes": G.CACHE_TOKEN_BYTES, "window_skip": x.window_skip, "prefill_skip": x.prefill_skip, "state_bytes": total, "state_offset": regions["state"][0], "regions": regions, "roots": roots, "formats": fmts, "prefill_rows": PN, "prefill_rows2": PN2, "prefill_wide": x.prefill_wide, "prefill_attention": x.prefill_attention, "verify_attention": x.verify_attention, "trace": x.trace, "wide_rows": WR, "wide_rows2": WR2, "sampling": bool(x.sampling), "bf16_rows": bool(x.bf16_rows or WR), "cache": x.cache, "probe_offset": regions["probe"][0] if x.cache else 0, "end_tokens": END_TOKENS, "parameter_tensors": len(claimed)},
              open(f"{x.out}/manifest.json", "w"), indent=1)
    print(f"serve programs: {K} windows per block, context {cap}, up to {x.max_output} new tokens, prompt up to {x.max_prompt}; persistent device state {(total + sum(b for _, b in roots)) / 1e6:.1f} MB in {1 + len(roots)} roots"
          + f"; {len(claimed)} parameter tensors" + (f", draft vocabulary {x.draft_vocab}" if nv else ""))


if __name__ == "__main__":
    main()
