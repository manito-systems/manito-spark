#!/usr/bin/env python3
"""Service glue for REPEATED execution of small device programs with device-resident state.

Derived from AMD hrx-system v0.2.0, loom/src/loom/serve/fixture/embedding (Copyright 2026 The IREE Authors;
Apache License 2.0 with LLVM Exceptions, see licenses/AMD-hrx-system-Apache-2.0.txt). Modified by the MANITO Spark Authors: package glue for this engine;
the fixture's tokenizer asset is not used.

Uses the continuing-model contract of loom-serve 0.2.0's finite (embedding) service
(third_party/src/hrx-system/loom/src/loom/serve/service/finite/README.md, testdata/component/retained_*.loom):
  * prepare.storage      stable device roots that live as long as the model: all persistent state. The first
                         root starts with the --dims F32 result and holds the state record; --more-roots adds
                         further roots (a region that sub-commands slice again must be a root of its own: Loom
                         cannot resolve a view of a view of a bound buffer across a command call)
  * prepare.feedback     64 bytes read back after every epoch: the device program's state record
  * finite.batch_offer   collection decides from that record whether the request continues
A request is a sequence of EPOCHS. Every epoch enqueues its work without waiting (runner.execute_N is
asynchronous and ordered):
  first epoch   stage 0 once, stage 1 (L - 1) times, then stage 2 `n` times, then the state record feedback
  later epochs  stage 2 `n` times, then the feedback
  last epoch    copies the result out of the root (no model work)
The host never sees tokens or logits while generating; it reads 16 integers per epoch (state[1] = tokens
emitted, state[10] = still active). Program size and preparation time do not depend on prompt or output length.

Request: {"input": [[max_new_tokens, flags, epoch_blocks, fixed_blocks, id0, id1, ...]]}, response: --dims F32.
  flags         word 2 of the upload packet. Bit 0 belongs to the device program (here: no speculation).
                Bit 1 (only with a 4th stage): CONTINUE the previous request - the first epoch runs the resume
                stage instead of init + prompt; max_new_tokens is then the additional budget and the ids are ignored
  epoch_blocks  stage-2 executions per epoch; 0 = --epoch-blocks
  fixed_blocks  0 = run until the device program reports it finished (never more blocks than max_new_tokens
                could need); N = run exactly N blocks, then return (timing runs)
Upload packet (I32): [L, max_new_tokens, flags, 0, ids (zero padded to --max-prompt)..., 8 host control words].

  python3 -I engine/serve/gen_service.py --out DIR --name manito --stages init,prompt,block --dims D --state-bytes N \\
      --state-offset O --max-prompt 512 --epoch-blocks 2 --min-tokens-per-block 4 [--weights gguf] --source x.loom --config k=v
"""
import argparse, json, os, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--name", default="manito")
ap.add_argument("--stages", required=True, help="device command names: once-per-request, per-prompt-token, per-window-block[, resume]; launch(%%parameters?, %%input, %%output, %%store)")
ap.add_argument("--dims", type=int, required=True, help="F32 values returned (start of the device root)")
ap.add_argument("--state-bytes", type=int, required=True, help="size of the first persistent device root (result, then controls)")
ap.add_argument("--more-roots", default="", help="comma list of byte sizes: further persistent device roots, bound after the first in this order")
ap.add_argument("--state-offset", type=int, required=True, help="byte offset of the 16 x I32 state record inside the root")
ap.add_argument("--max-prompt", type=int, default=512); ap.add_argument("--max-blocks", type=int, default=4096, help="most blocks one request may run")
ap.add_argument("--epoch-blocks", type=int, default=2); ap.add_argument("--max-epoch-blocks", type=int, default=256)
ap.add_argument("--min-tokens-per-block", type=int, default=1, help="tokens a block is guaranteed to emit while the request is active")
ap.add_argument("--max-new", type=int, default=4096)
ap.add_argument("--cache-stages", default="", help="three device command names: probe, extend, seal - PROMPT CACHE: the first epoch only runs `probe` and reads its record (64 bytes at --probe-offset: [0] match, [1] base position); on a match the request runs `extend` instead of the init stage and processes only the prompt tokens from the base position on; `seal` runs when a request ends")
ap.add_argument("--probe-offset", type=int, default=0)
ap.add_argument("--ckpt", action="store_true", help="PREFIX CHECKPOINTS (engine/gen_serve.py --ckpt-slots): request flags may carry the save targets in bits 4..28; nothing else changes for the host (a restore looks like a prompt-cache match with a smaller base position)")
ap.add_argument("--sampling", action="store_true", help="SAMPLING (engine/gen_serve.py --sampling, with --wide-stages): request header words 2 and 3 are not epoch_blocks / fixed_blocks but the sampling words of kernels/sample.loom; they are kept at control words 11 and 12 for the device")
ap.add_argument("--wide-stages", default="", help="three device command names: draft, 4-row window, wide window - WIDE WINDOWS (engine/gen_serve.py --wide-rows): the first epoch of a request ends with `draft`; every later epoch runs ONE window stage, the wide one when word 16 of the device's state record (read back after every epoch, 128 bytes) says so. The block stage of --stages is not run; epoch_blocks / fixed_blocks of a request are ignored")
ap.add_argument("--prompt-groups", default="", help="comma list of token counts, largest first: stages 5.. process that many prompt tokens per execution; the host uses each for as many whole groups as fit, then the one-token stage")
ap.add_argument("--debug-copy", default="", help="root:bytes:float_offset - a request with flags bit 2 (value 4) also returns the first bytes of that root at that position of the result (verification only)")
ap.add_argument("--weights", default=""); ap.add_argument("--source", action="append", default=[])
ap.add_argument("--config", action="append", default=[]); ap.add_argument("--vocab", type=int, default=248320)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
roots = a.stages.split(",")
DEBUG = [int(v) for v in a.debug_copy.split(":")] if a.debug_copy else None
GROUPS = [int(v) for v in a.prompt_groups.split(",") if v]   # tokens per execution of stages 5.. (largest first)
assert len(roots) in (3, 4) and not GROUPS or len(roots) == 4 + len(GROUPS) and GROUPS == sorted(GROUPS, reverse=True) and len(GROUPS) <= 3
GROUP_WORD = (6, 7, 30)                 # control state words that hold the group stages' ids
RESUME = len(roots) >= 4               # 4th stage: continue the previous request (flags bit 1) instead of init + prompt
D, MP, K = a.dims, a.max_prompt, a.min_tokens_per_block
MORE = [int(v) for v in a.more_roots.split(",") if v]
NR = 1 + len(MORE)                      # persistent roots; ids in control state words 8..
assert NR <= 16
CACHE = [s for s in a.cache_stages.split(",") if s]; assert len(CACHE) in (0, 3)
WIDE = [s for s in a.wide_stages.split(",") if s]; assert len(WIDE) in (0, 3, 4)   # draft, 4-row window, wide window[, BIG window = kind 2]
WIDE_WORD = (27, 28, 29, 31)
FEEDBACK_BYTES = 128 if WIDE else 64      # the device's state record: 16 words, 32 with wide windows
RECORD = f"view<{FEEDBACK_BYTES // 4}xi32>"
EX = f"execute_{2 + NR}"
assert not DEBUG or (DEBUG[0] < NR and DEBUG[2] * 4 + DEBUG[1] <= a.dims * 4)
FLAG_END = (1 << 29) if a.ckpt else 16 if CACHE else 8 if DEBUG else (4 if RESUME else 2)   # bit 3 (8): do not use the prompt cache for this request
HW = 4                                  # request words before the token ids = packet header words
CW = HW + MP                            # first host control word: [0] phase (0 new, 1 running, 2 finished: copy the result out)
#   [1] blocks run  [2] blocks per epoch  [3] fixed blocks  [4] tokens emitted (latest feedback)  [5] epochs run  [6] blocks of this epoch
#   [7] token budget left (request value at first, then the device record's max new - emitted)
#   [8] cache: 1 = the probe matched (continue the kept state)  [9] cache: base position P reported by the probe
#   [10] wide windows: kind of the next window (word 16 of the device's state record)
TW = (CW + 16 + 3) // 4 * 4             # packet words
packet_bytes = TW * 4
live_bytes = D * 4; assert a.state_bytes >= live_bytes and a.state_offset + FEEDBACK_BYTES <= a.state_bytes
V = f"view<{TW}xi32>"
debug_copy_text = f"""    %debug_flags = view.load %all[2] : i32, {V}
    %debug_bit = scalar.constant 4 : i32
    %debug_masked = scalar.andi %debug_flags, %debug_bit : i32
    %debug = scalar.cmpi ne, %debug_masked, %c0_i32 : i32
    scf.if %debug {{
      %debug_bytes = scalar.constant {DEBUG[1]} : i64
      %debug_target = scalar.constant {DEBUG[2] * 4} : i64
      %debug_work = func.call @copy(%root{DEBUG[0]}, %c0_i64, %output, %debug_target, %debug_bytes) : (hal.buffer, i64, hal.buffer, i64, i64) -> (i64)
    }}
""" if DEBUG else ""

stage_text = ""
for i, r in enumerate(roots):
    stage_text += f'  %root{i} = buffer.constant utf8("{r}") : buffer\n  %tag{i} = scalar.constant {i + 1} : i64\n  %stage{i} = func.call @stage(%root{i}, %tag{i}) : (buffer, i64) -> (i32)\n'
    for j, kv in enumerate(a.config):
        k, v = kv.split("=")
        stage_text += (f'  %config_key{i}_{j} = buffer.constant utf8("{k}") : buffer\n  %config_value{i}_{j} = scalar.constant {int(v)} : i64\n'
                       f"  func.call @config_i64(%stage{i}, %config_key{i}_{j}, %config_value{i}_{j}) : (i32, buffer, i64)\n")
    if a.weights:
        stage_text += f"  func.call @parameter(%stage{i}, %c0_i32, %c0_i32, %checkpoint, %policy) : (i32, i32, i32, i32, buffer)\n"
for i, r in enumerate(CACHE):
    k = len(roots) + i
    stage_text += f'  %root{k} = buffer.constant utf8("{r}") : buffer\n  %tag{k} = scalar.constant {k + 1} : i64\n  %stage{k} = func.call @stage(%root{k}, %tag{k}) : (buffer, i64) -> (i32)\n'
    for j, kv in enumerate(a.config):
        kk, v = kv.split("=")
        stage_text += (f'  %config_key{k}_{j} = buffer.constant utf8("{kk}") : buffer\n  %config_value{k}_{j} = scalar.constant {int(v)} : i64\n'
                       f"  func.call @config_i64(%stage{k}, %config_key{k}_{j}, %config_value{k}_{j}) : (i32, buffer, i64)\n")
    if a.weights:
        stage_text += f"  func.call @parameter(%stage{k}, %c0_i32, %c0_i32, %checkpoint, %policy) : (i32, i32, i32, i32, buffer)\n"
for i, r in enumerate(WIDE):
    k = len(roots) + len(CACHE) + i
    stage_text += f'  %root{k} = buffer.constant utf8("{r}") : buffer\n  %tag{k} = scalar.constant {k + 1} : i64\n  %stage{k} = func.call @stage(%root{k}, %tag{k}) : (buffer, i64) -> (i32)\n'
    for j, kv in enumerate(a.config):
        kk, v = kv.split("=")
        stage_text += (f'  %config_key{k}_{j} = buffer.constant utf8("{kk}") : buffer\n  %config_value{k}_{j} = scalar.constant {int(v)} : i64\n'
                       f"  func.call @config_i64(%stage{k}, %config_key{k}_{j}, %config_value{k}_{j}) : (i32, buffer, i64)\n")
    if a.weights:
        stage_text += f"  func.call @parameter(%stage{k}, %c0_i32, %c0_i32, %checkpoint, %policy) : (i32, i32, i32, i32, buffer)\n"
weights_text = f"""  %no_directory = buffer.constant utf8("") : buffer
  %weights = buffer.constant utf8("{a.weights}") : buffer
  %policy = buffer.constant utf8("policy.loom") : buffer
  %checkpoint = func.call @source(%no_directory, %weights) : (buffer, buffer) -> (i32)
""" if a.weights else ""
resume_store = ("  view.store %stage3, %state_view[5] : i32, view<32xi32>\n" if RESUME else "") + "".join(f"  view.store %stage{4 + i}, %state_view[{GROUP_WORD[i]}] : i32, view<32xi32>\n" for i in range(len(GROUPS)))
root_decl = "".join(f"  %store_bytes{i} = scalar.constant {b} : i64\n  %store{i} = func.call @storage(%store_bytes{i}, %root_alignment) : (i64, i64) -> (i32)\n" for i, b in enumerate([a.state_bytes] + MORE))
root_store = "".join(f"  view.store %store{i}, %state_view[{8 + i}] : i32, view<32xi32>\n" for i in range(NR))
cache_store = "".join(f"  view.store %stage{len(roots) + i}, %state_view[{24 + i}] : i32, view<32xi32>\n" for i in range(len(CACHE)))
cache_store += "".join(f"  view.store %stage{len(roots) + len(CACHE) + i}, %state_view[{WIDE_WORD[i]}] : i32, view<32xi32>\n" for i in range(len(WIDE)))
root_load = "".join(f"  %root_id{i} = view.load %ids[{8 + i}] : view<32xi32> -> i32\n  %root{i} = func.call @finite_batch_buffer(%batch, %c0_i64, %root_id{i}) : (ptr<@FiniteBatch>, i64, i32) -> (hal.buffer)\n" for i in range(NR))
ROOTS = ", ".join(f"%root{i}" for i in range(NR)); ROOT_TYPES = ", ".join(["hal.buffer"] * NR)
prompt_loops = "        %remaining0 = index.add %steps, %c0 : index\n"
for gi, size in enumerate(GROUPS):
    prompt_loops += f"""        %stage_group{gi} = view.load %ids[{GROUP_WORD[gi]}] : view<32xi32> -> i32
        %size{gi} = index.constant {size} : index
        %groups{gi} = index.div %remaining{gi}, %size{gi} : index
        %grouped{gi} = index.mul %groups{gi}, %size{gi} : index
        %remaining{gi + 1} = index.sub %remaining{gi}, %grouped{gi} : index
        scf.for %g{gi} = [%c0 to %groups{gi} step %c1] {{
          %group_work{gi} = func.call @{EX}(%stage_group{gi}, %input, %output, {ROOTS}) : (i32, hal.buffer, hal.buffer, {ROOT_TYPES}) -> (i64)
        }}
"""
prompt_loops += f"""        scf.for %i = [%c0 to %remaining{len(GROUPS)} step %c1] {{
          %prompt_work = func.call @{EX}(%stage_prompt, %input, %output, {ROOTS}) : (i32, hal.buffer, hal.buffer, {ROOT_TYPES}) -> (i64)
        }}"""
prepare = f"""// GENERATED by engine/serve/gen_service.py.
func.decl import("prepare") @stage(%root: buffer, %tag: i64) -> (i32)

func.decl import("prepare") @source(%directory: buffer, %path: buffer) -> (i32)

func.decl import("prepare") @parameter(%stage: i32, %binding: i32, %input: i32, %source: i32, %policy: buffer)

func.decl import("prepare") @config_i64(%stage: i32, %key: buffer, %value: i64)

func.decl import("prepare") @storage(%bytes: i64, %alignment: i64) -> (i32)

func.decl import("prepare") @feedback(%bytes: i64) -> (i32)

func.decl import("prepare") @request_storage(%capacity: i64, %root: buffer)

// One request at a time. Persistent device roots: {[a.state_bytes] + MORE} bytes. Upload per epoch: {packet_bytes} bytes.
// Result: {live_bytes} bytes. Control state = the three stage ids, the root id and the feedback slot.
func.def public @prepare(%directory: buffer, %options: buffer) -> (i64, i64, i64, i64, buffer, buffer, buffer) {{
  %origin = index.constant 0 : offset
  %units = scalar.constant 1 : i64
  %c0_i32 = scalar.constant 0 : i32
{weights_text}{stage_text}  %root_alignment = scalar.constant 4096 : i64
{root_decl}  %feedback_bytes = scalar.constant {FEEDBACK_BYTES} : i64
  %slot = func.call @feedback(%feedback_bytes) : (i64) -> (i32)
  %demand = buffer.constant utf8("request_storage") : buffer
  func.call @request_storage(%units, %demand) : (i64, buffer)
  %c128 = index.constant 128 : offset
  %state = buffer.alloca<private> align(8) %c128 : buffer
  %state_view = buffer.view %state[%origin] : buffer -> view<32xi32>
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  scf.for %i = [%c0 to %c32 step %c1] {{
    view.store %c0_i32, %state_view[%i] : i32, view<32xi32>
  }}
  view.store %stage0, %state_view[0] : i32, view<32xi32>
  view.store %stage1, %state_view[1] : i32, view<32xi32>
  view.store %stage2, %state_view[2] : i32, view<32xi32>
{resume_store}{cache_store}  view.store %slot, %state_view[4] : i32, view<32xi32>
{root_store}  %payload = scalar.constant {packet_bytes} : i64
  %live = scalar.constant {live_bytes} : i64
  // The finite endpoint receives numeric token rows. The API tokenizes text.
  // Loom 0.2.0 treats an empty tokenizer asset name as no tokenizer.
  %tokenizer = buffer.constant utf8("") : buffer
  %name = buffer.constant utf8("{a.name}") : buffer
  func.return %units, %payload, %live, %live, %tokenizer, %name, %state : i64, i64, i64, i64, buffer, buffer, buffer
}}
"""
EXEC = lambda stage: f"func.call @{EX}({stage}, %input, %output, {ROOTS}) : (i32, hal.buffer, hal.buffer, {ROOT_TYPES}) -> (i64)"  # noqa: E731
if CACHE:
    first_phase_text = f"""  %continue_request_bit = scalar.constant 2 : i32
  %continue_request_flag = scalar.andi %flags, %continue_request_bit : i32
  %continue_request = scalar.cmpi ne, %continue_request_flag, %c0_i32 : i32
  %probe_phase = scalar.constant 3 : i32
  %first_phase = scf.select %continue_request, %c0_i32, %probe_phase : i32
  view.store %first_phase, %all[{CW}] : i32, {V}
"""
    probe_run_open = f"""  %probe_phase = scalar.constant 3 : i32
  %probing = scalar.cmpi eq, %phase, %probe_phase : i32
  scf.if %probing {{
    %stage_probe = view.load %ids[24] : view<32xi32> -> i32
    %probe_work = {EXEC('%stage_probe')}
    %probe_offset = scalar.constant {a.probe_offset} : i64
    %probe_bytes = scalar.constant 64 : i64
    %probe_reply = func.call @feedback(%slot, %root0, %probe_offset, %probe_bytes) : (i32, hal.buffer, i64, i64) -> (i64)
  }} else {{
"""
    probe_run_close = "  }\n"
    seal_text = f"""    %stage_seal = view.load %ids[26] : view<32xi32> -> i32
    %seal_work = {EXEC('%stage_seal')}
"""
    init_or_extend_text = f"""        %cache_mode = view.load %all[{CW + 8}] : i32, {V}
        %cache_base = view.load %all[{CW + 9}] : i32, {V}
        %extending = scalar.cmpi ne, %cache_mode, %c0_i32 : i32
        scf.if %extending {{
          %stage_extend = view.load %ids[25] : view<32xi32> -> i32
          %extend_work = {EXEC('%stage_extend')}
        }} else {{
          %init_work = {EXEC('%stage_init')}
        }}
        %consumed = scf.select %extending, %cache_base, %c0_i32 : i32
        %steps_full = scalar.subi %prompt, %c1_i32 : i32
        %steps32 = scalar.subi %steps_full, %consumed : i32
"""
    probe_collect_open = f"""  %probe_phase = scalar.constant 3 : i32
  %probing = scalar.cmpi eq, %phase, %probe_phase : i32
  scf.if %probing {{
    %probe_reply = func.call @completed(%slot) : (i32) -> (buffer)
    %probe_record = buffer.view %probe_reply[%origin] : buffer -> view<16xi32>
    %probe_match = view.load %probe_record[0] : view<16xi32> -> i32
    %probe_base = view.load %probe_record[1] : view<16xi32> -> i32
    view.store %probe_match, %all[{CW + 8}] : i32, {V}
    view.store %probe_base, %all[{CW + 9}] : i32, {V}
    view.store %c0_i32, %all[{CW}] : i32, {V}
    func.call @finite_batch_offer(%batch, %c0_i64, %c1_i64, %c0_i64) : (ptr<@FiniteBatch>, i64, i64, i64)
  }} else {{
"""
    probe_collect_close = "  }\n"
else:
    first_phase_text = probe_run_open = probe_run_close = seal_text = probe_collect_open = probe_collect_close = ""
    init_or_extend_text = f"""        %init_work = {EXEC('%stage_init')}
        %steps32 = scalar.subi %prompt, %c1_i32 : i32
"""
# BOOT GUARD (with --ckpt): device memory is not cleared when the server starts, so the roots can still hold the
# state, the token log and the checkpoint table of the PREVIOUS server process (seen 2026-11-20: the table's
# counters went on counting after a restart).  The first request after the model was loaded therefore never
# probes: it starts at token 0 (the init stage clears the table and writes a new token log).  Word 3 of the
# source state is the "a request has started since load" mark (the source state is writable in prepare_batch,
# as in Loom's own retained_control.loom test).
boot_guard_text = f"""  %source_view = buffer.view %state[%origin] : buffer -> view<32xi32>
  %booted = view.load %source_view[3] : view<32xi32> -> i32
  %cold = scalar.cmpi eq, %booted, %c0_i32 : i32
  scf.if %cold {{
    %cold_phase = view.load %all[{CW}] : i32, {V}
    %cold_probe = scalar.constant 3 : i32
    %cold_probing = scalar.cmpi eq, %cold_phase, %cold_probe : i32
    scf.if %cold_probing {{
      view.store %c0_i32, %all[{CW}] : i32, {V}
    }}
    view.store %c1_i32, %source_view[3] : i32, view<32xi32>
  }}
""" if (a.ckpt and CACHE) else ""
wide_collect_text = (f"\n    %next_kind = view.load %record[16] : {RECORD} -> i32\n    view.store %next_kind, %all[{CW + 10}] : i32, {V}" if WIDE else "")
if a.sampling:
    assert WIDE
    header_check_text = ""
    header_store_text = f"""  %default_epoch = scalar.constant {a.epoch_blocks} : i32
  view.store %default_epoch, %all[{CW + 2}] : i32, {V}
  view.store %c0_i32, %all[{CW + 3}] : i32, {V}
  view.store %epoch_blocks, %all[{CW + 11}] : i32, {V}
  view.store %fixed_blocks, %all[{CW + 12}] : i32, {V}
"""
else:
    header_check_text = f"""  %epoch_end = scalar.constant {a.max_epoch_blocks + 1} : i32
  %epoch_ok = scalar.cmpi ult, %epoch_blocks, %epoch_end : i32
  func.call @check(%epoch_ok) : (i1)
  %fixed_end = scalar.constant {a.max_blocks + 1} : i32
  %fixed_ok = scalar.cmpi ult, %fixed_blocks, %fixed_end : i32
  func.call @check(%fixed_ok) : (i1)
"""
    header_store_text = f"""  %default_epoch = scalar.constant {a.epoch_blocks} : i32
  %use_default = scalar.cmpi eq, %epoch_blocks, %c0_i32 : i32
  %epoch = scf.select %use_default, %default_epoch, %epoch_blocks : i32
  view.store %epoch, %all[{CW + 2}] : i32, {V}
  view.store %fixed_blocks, %all[{CW + 3}] : i32, {V}
"""
if WIDE:
    wide_first_text = f"""      %stage_draft = view.load %ids[27] : view<32xi32> -> i32
      %draft_work = {EXEC('%stage_draft')}
"""
    wide_else_open = " else {"
    big_text = f"""        %kind_big = scalar.constant 2 : i32
        %is_big = scalar.cmpi eq, %kind, %kind_big : i32
        scf.if %is_big {{
          %stage_big = view.load %ids[31] : view<32xi32> -> i32
          %big_work = {EXEC('%stage_big')}
        }} else {{
""" if len(WIDE) == 4 else ""
    big_close = "\n        }" if len(WIDE) == 4 else ""
    block_loop_text = f"""      %kind = view.load %all[{CW + 10}] : i32, {V}
      %is_wide = scalar.cmpi ne, %kind, %c0_i32 : i32
      scf.if %is_wide {{
{big_text}        %stage_wide = view.load %ids[29] : view<32xi32> -> i32
        %wide_work = {EXEC('%stage_wide')}{big_close}
      }} else {{
        %stage_window = view.load %ids[28] : view<32xi32> -> i32
        %window_work = {EXEC('%stage_window')}
      }}
"""
    wide_else_close = "    }\n"
else:
    wide_first_text = wide_else_open = wide_else_close = ""
    block_loop_text = f"""    scf.for %j = [%c0 to %count step %c1] {{
      %block_work = func.call @{EX}(%stage_block, %input, %output, {ROOTS}) : (i32, hal.buffer, hal.buffer, {ROOT_TYPES}) -> (i64)
    }}
"""
control = f"""// GENERATED by engine/serve/gen_service.py.
// Request: one input row [max_new_tokens, flags, epoch_blocks, fixed_blocks, id0, ..., id(L-1)], 1 <= L <= {MP},
// 1 <= max_new_tokens <= {a.max_new}, flags 0..{FLAG_END - 1}, epoch_blocks 0..{a.max_epoch_blocks} (0 = {a.epoch_blocks}), fixed_blocks 0..{a.max_blocks} (0 = until finished).
type.decl import("finite", "batch") @FiniteBatch

func.decl import("finite", "batch_state") @finite_batch_state(%batch: ptr<@FiniteBatch>, %ordinal: i64) -> (buffer)

func.decl import("finite", "batch_offer") @finite_batch_offer(%batch: ptr<@FiniteBatch>, %ordinal: i64, %units: i64, %tag: i64)

func.decl import("finite", "batch_buffer") @finite_batch_buffer(%batch: ptr<@FiniteBatch>, %ordinal: i64, %root: i32) -> (hal.buffer)

func.decl import("storage") @copy(%source: hal.buffer, %source_offset: i64, %target: hal.buffer, %target_offset: i64, %length: i64) -> (i64)

func.decl import("storage") @completed(%slot: i32) -> (buffer)

func.decl import("runner") @{EX}(%stage: i32, %input: hal.buffer, %output: hal.buffer, {", ".join(f"%r{i}: hal.buffer" for i in range(NR))}) -> (i64)

func.decl import("runner") @feedback(%slot: i32, %source: hal.buffer, %offset: i64, %length: i64) -> (i64)

func.decl import("input") @require(%condition: i32, %diagnostic: buffer)

func.def @check(%condition: i1) {{
  %condition32 = scalar.extui %condition : i1 to i32
  %error = buffer.constant utf8("manito: send one input row [max_new_tokens, flags, epoch_blocks, fixed_blocks, token ids...] with 1..{MP} token ids and dimensions {D} (or omitted)") : buffer
  func.call @require(%condition32, %error) : (i32, buffer)
  func.return
}}

// One request holds the whole root.
func.def public @request_storage(%state: buffer, %request: buffer) -> (i64) {{
  %c1 = scalar.constant 1 : i64
  func.return %c1 : i64
}}

// Request state = the upload packet: [L, max_new_tokens, flags, 0], the token ids, then the host control words.
func.def public @prepare_request(%state: buffer, %request: buffer) -> (buffer, i64, i64) {{
  %origin = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %header_bytes = index.constant 16 : offset
  %c0_i32 = scalar.constant 0 : i32
  %c0_i64 = scalar.constant 0 : i64
  %c1_i64 = scalar.constant 1 : i64
  %c4_i64 = scalar.constant 4 : i64
  %header = buffer.view %request[%origin] : buffer -> view<2xi64>
  %requested = view.load %header[0] : view<2xi64> -> i64
  %row_count = view.load %header[1] : view<2xi64> -> i64
  %dims = scalar.constant {D} : i64
  %default = scalar.cmpi eq, %requested, %c0_i64 : i64
  %exact = scalar.cmpi eq, %requested, %dims : i64
  %valid_dimensions = scalar.ori %default, %exact : i1
  func.call @check(%valid_dimensions) : (i1)
  %one_row = scalar.cmpi eq, %row_count, %c1_i64 : i64
  func.call @check(%one_row) : (i1)
  %record = buffer.view %request[%header_bytes] : buffer -> view<1x3xi64>
  %kind = view.load %record[0, 0] : view<1x3xi64> -> i64
  %begin = view.load %record[0, 1] : view<1x3xi64> -> i64
  %length = view.load %record[0, 2] : view<1x3xi64> -> i64
  %is_ids = scalar.cmpi eq, %kind, %c1_i64 : i64
  func.call @check(%is_ids) : (i1)
  %min_length = scalar.constant {(HW + 1) * 4} : i64
  %max_length = scalar.constant {(HW + MP) * 4} : i64
  %long_enough = scalar.cmpi sge, %length, %min_length : i64
  %short_enough = scalar.cmpi sle, %length, %max_length : i64
  %length_ok = scalar.andi %long_enough, %short_enough : i1
  func.call @check(%length_ok) : (i1)
  %bounded_length = scalar.assume %length [range(%length, {(HW + 1) * 4}, {(HW + MP) * 4})] : i64
  %nonnegative = scalar.assume %begin [range(%begin, 0, 9223372036854775807)] : i64
  %offset = index.cast %nonnegative : i64 to offset
  %bytes = index.cast %bounded_length : i64 to offset
  %packet_bytes = index.constant {packet_bytes} : offset
  %prepared = buffer.alloca<private> align(8) %packet_bytes : buffer
  %all = buffer.view %prepared[%origin] : buffer -> {V}
  %packet_words = index.constant {TW} : index
  scf.for %i = [%c0 to %packet_words step %c1] {{
    view.store %c0_i32, %all[%i] : i32, {V}
  }}
  buffer.copy %request[%offset], %prepared[%origin], %bytes
  %words64 = scalar.divui %bounded_length, %c4_i64 : i64
  %words0 = index.cast %words64 : i64 to index
  %words = index.assume %words0 [range(%words0, {HW + 1}, {HW + MP})] : index
  %max_new = view.load %all[0] : i32, {V}
  %flags = view.load %all[1] : i32, {V}
  %epoch_blocks = view.load %all[2] : i32, {V}
  %fixed_blocks = view.load %all[3] : i32, {V}
  %c1_i32 = scalar.constant 1 : i32
  %limit = scalar.constant {a.max_new} : i32
  %new_low = scalar.cmpi sge, %max_new, %c1_i32 : i32
  %new_high = scalar.cmpi sle, %max_new, %limit : i32
  %new_ok = scalar.andi %new_low, %new_high : i1
  func.call @check(%new_ok) : (i1)
  %flags_end = scalar.constant {FLAG_END} : i32
  %flags_ok = scalar.cmpi ult, %flags, %flags_end : i32
  func.call @check(%flags_ok) : (i1)
{header_check_text}  %vocabulary = scalar.constant {a.vocab} : i32
  %first_id = index.constant {HW} : index
  scf.for %i = [%first_id to %words step %c1] {{
    %slot = index.assume %i [range(%i, {HW}, {HW + MP - 1})] : index
    %id = view.load %all[%slot] : i32, {V}
    %valid_id = scalar.cmpi ult, %id, %vocabulary : i32
    func.call @check(%valid_id) : (i1)
  }}
  %header_words = scalar.constant {HW} : i64
  %prompt64 = scalar.subi %words64, %header_words : i64
  %prompt = scalar.trunci %prompt64 : i64 to i32
  view.store %prompt, %all[0] : i32, {V}
  view.store %max_new, %all[1] : i32, {V}
  view.store %flags, %all[2] : i32, {V}
  view.store %c0_i32, %all[3] : i32, {V}
{header_store_text}  view.store %max_new, %all[{CW + 7}] : i32, {V}
{first_phase_text}  func.return %prepared, %c1_i64, %c0_i64 : buffer, i64, i64
}}

// Plans one epoch: how many blocks it runs, and whether it is the last one (which publishes the result row).
func.def public @prepare_batch(%state: buffer, %tags: buffer, %batch: ptr<@FiniteBatch>) -> (i32, buffer, buffer) {{
  %origin = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %c0_i64 = scalar.constant 0 : i64
  %c1_i64 = scalar.constant 1 : i64
  %request = func.call @finite_batch_state(%batch, %c0_i64) : (ptr<@FiniteBatch>, i64) -> (buffer)
  %all = buffer.view %request[%origin] : buffer -> {V}
  %prompt = view.load %all[0] : i32, {V}
{boot_guard_text}  %phase = view.load %all[{CW}] : i32, {V}
  %blocks_run = view.load %all[{CW + 1}] : i32, {V}
  %epoch = view.load %all[{CW + 2}] : i32, {V}
  %fixed = view.load %all[{CW + 3}] : i32, {V}
  %remaining = view.load %all[{CW + 7}] : i32, {V}
  %finished_phase = scalar.constant 2 : i32
  %final = scalar.cmpi eq, %phase, %finished_phase : i32
  %final64 = scalar.extui %final : i1 to i64
  // never more blocks than the remaining token budget could need (each active block emits at least {K})
  %round = scalar.constant {K - 1} : i32
  %per_block = scalar.constant {K} : i32
  %rounded = scalar.addi %remaining, %round : i32
  %needed = scalar.divui %rounded, %per_block : i32
  %fixed_left = scalar.subi %fixed, %blocks_run : i32
  %is_fixed = scalar.cmpi ne, %fixed, %c0_i32 : i32
  %bound = scf.select %is_fixed, %fixed_left, %needed : i32
  %clamped = scalar.minui %epoch, %bound : i32
  %empty = scalar.cmpi eq, %clamped, %c0_i32 : i32
  %count = scf.select %empty, %c1_i32, %clamped : i32
  view.store %count, %all[{CW + 6}] : i32, {V}
  %empty_length = index.constant 56 : offset
  %final_length = index.constant 72 : offset
  %length = scf.select %final, %final_length, %empty_length : offset
  %plan = buffer.alloca<private> align(8) %length : buffer
  %values = buffer.view %plan[%origin] : buffer -> view<7xi64>
  %live = scalar.constant {live_bytes} : i64
  %prompt64 = scalar.extui %prompt : i32 to i64
  view.store %live, %values[0] : i64, view<7xi64>
  view.store %live, %values[1] : i64, view<7xi64>
  view.store %c1_i64, %values[2] : i64, view<7xi64>
  view.store %final64, %values[3] : i64, view<7xi64>
  view.store %c0_i64, %values[4] : i64, view<7xi64>
  view.store %final64, %values[5] : i64, view<7xi64>
  view.store %prompt64, %values[6] : i64, view<7xi64>
  scf.if %final {{
    %row = buffer.view %plan[%empty_length] : buffer -> view<2xi64>
    %dims = scalar.constant {D} : i64
    view.store %c0_i64, %row[0] : i64, view<2xi64>
    view.store %dims, %row[1] : i64, view<2xi64>
  }}
  func.return %c0_i32, %request, %plan : i32, buffer, buffer
}}

// Enqueues one epoch without waiting. All model state stays in the device root between epochs.
func.def public @run(%state: buffer, %stage: i32, %input: hal.buffer, %output: hal.buffer, %batch: ptr<@FiniteBatch>) {{
  %origin = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %c0_i64 = scalar.constant 0 : i64
  %ids = buffer.view %state[%origin] : buffer -> view<32xi32>
  %stage_init = view.load %ids[0] : view<32xi32> -> i32
  %stage_prompt = view.load %ids[1] : view<32xi32> -> i32
  %stage_block = view.load %ids[2] : view<32xi32> -> i32
  %slot = view.load %ids[4] : view<32xi32> -> i32
  %request = func.call @finite_batch_state(%batch, %c0_i64) : (ptr<@FiniteBatch>, i64) -> (buffer)
  %all = buffer.view %request[%origin] : buffer -> {V}
  %prompt = view.load %all[0] : i32, {V}
  %phase = view.load %all[{CW}] : i32, {V}
  %count32 = view.load %all[{CW + 6}] : i32, {V}
{root_load}  %finished_phase = scalar.constant 2 : i32
  %final = scalar.cmpi eq, %phase, %finished_phase : i32
{probe_run_open}  scf.if %final {{
{seal_text}    %live = scalar.constant {live_bytes} : i64
    %gather = func.call @copy(%root0, %c0_i64, %output, %c0_i64, %live) : (hal.buffer, i64, hal.buffer, i64, i64) -> (i64)
{debug_copy_text}  }} else {{
    %first = scalar.cmpi eq, %phase, %c0_i32 : i32
    scf.if %first {{
      %flags = view.load %all[2] : i32, {V}
      %continue_bit = scalar.constant 2 : i32
      %continue_flag = scalar.andi %flags, %continue_bit : i32
      %continue = scalar.cmpi ne, %continue_flag, %c0_i32 : i32
      scf.if %continue {{
        %stage_resume = view.load %ids[5] : view<32xi32> -> i32
        %resume_work = func.call @{EX}(%stage_resume, %input, %output, {ROOTS}) : (i32, hal.buffer, hal.buffer, {ROOT_TYPES}) -> (i64)
      }} else {{
{init_or_extend_text}        %steps_bounded = scalar.assume %steps32 [range(%steps32, 0, {MP})] : i32
        %steps = index.cast %steps_bounded : i32 to index
{prompt_loops}
      }}
{wide_first_text}    }}{wide_else_open}
    %count_bounded = scalar.assume %count32 [range(%count32, 1, {max(a.max_epoch_blocks, a.max_blocks)})] : i32
    %count = index.cast %count_bounded : i32 to index
{block_loop_text}{wide_else_close}    %state_offset = scalar.constant {a.state_offset} : i64
    %state_bytes = scalar.constant {FEEDBACK_BYTES} : i64
    %reply = func.call @feedback(%slot, %root0, %state_offset, %state_bytes) : (i32, hal.buffer, i64, i64) -> (i64)
  }}
{probe_run_close}  func.return
}}

// After an epoch's device work completed: read the state record and decide whether the request continues.
func.def public @collect_batch(%state: buffer, %batch: ptr<@FiniteBatch>) {{
  %origin = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %c0_i64 = scalar.constant 0 : i64
  %c1_i64 = scalar.constant 1 : i64
  %ids = buffer.view %state[%origin] : buffer -> view<32xi32>
  %slot = view.load %ids[4] : view<32xi32> -> i32
  %request = func.call @finite_batch_state(%batch, %c0_i64) : (ptr<@FiniteBatch>, i64) -> (buffer)
  %all = buffer.view %request[%origin] : buffer -> {V}
  %phase = view.load %all[{CW}] : i32, {V}
  %finished_phase = scalar.constant 2 : i32
  %final = scalar.cmpi eq, %phase, %finished_phase : i32
{probe_collect_open}  scf.if %final {{
    func.call @finite_batch_offer(%batch, %c0_i64, %c0_i64, %c0_i64) : (ptr<@FiniteBatch>, i64, i64, i64)
  }} else {{
    %reply = func.call @completed(%slot) : (i32) -> (buffer)
    %record = buffer.view %reply[%origin] : buffer -> {RECORD}
    %emitted = view.load %record[1] : {RECORD} -> i32
    %active = view.load %record[10] : {RECORD} -> i32{wide_collect_text}
    %blocks_before = view.load %all[{CW + 1}] : i32, {V}
    %count = view.load %all[{CW + 6}] : i32, {V}
    %blocks_run = scalar.addi %blocks_before, %count : i32
    %fixed = view.load %all[{CW + 3}] : i32, {V}
    %epochs_before = view.load %all[{CW + 5}] : i32, {V}
    %epochs = scalar.addi %epochs_before, %c1_i32 : i32
    view.store %blocks_run, %all[{CW + 1}] : i32, {V}
    view.store %emitted, %all[{CW + 4}] : i32, {V}
    %budget = view.load %record[9] : {RECORD} -> i32
    %left = scalar.subi %budget, %emitted : i32
    view.store %left, %all[{CW + 7}] : i32, {V}
    view.store %epochs, %all[{CW + 5}] : i32, {V}
    %is_fixed = scalar.cmpi ne, %fixed, %c0_i32 : i32
    %fixed_reached = scalar.cmpi uge, %blocks_run, %fixed : i32
    %fixed_done = scalar.andi %is_fixed, %fixed_reached : i1
    %inactive = scalar.cmpi eq, %active, %c0_i32 : i32
    %device_done_free = scalar.xori %is_fixed, %inactive : i1
    %device_done = scalar.andi %device_done_free, %inactive : i1
    %block_limit = scalar.constant {a.max_blocks} : i32
    %guard = scalar.cmpi uge, %blocks_run, %block_limit : i32
    %done_a = scalar.ori %fixed_done, %device_done : i1
    %done = scalar.ori %done_a, %guard : i1
    %running_phase = scalar.constant 1 : i32
    %next_phase = scf.select %done, %finished_phase, %running_phase : i32
    view.store %next_phase, %all[{CW}] : i32, {V}
    func.call @finite_batch_offer(%batch, %c0_i64, %c1_i64, %c0_i64) : (ptr<@FiniteBatch>, i64, i64, i64)
  }}
{probe_collect_close}  func.return
}}
"""
import re  # noqa: E402
# loads were written like stores above ("%all[i] : i32, view"); give them their real form
control = re.sub(r"view\.load (%all\[[^\]]+\]) : i32, (view<\d+xi32>)", r"view.load \1 : \2 -> i32", control)
open(f"{a.out}/prepare.loom", "w").write(prepare)
open(f"{a.out}/control.loom", "w").write(control)
open(f"{a.out}/policy.loom", "w").write("// Every tensor keeps its GGUF representation (no preparation command).\nfunc.def public @prepare_weight(%key: buffer) -> (i64) {\n  %bytes = scalar.constant 0 : i64\n  func.return %bytes : i64\n}\n")
names = []
for s in a.source:
    n = os.path.basename(s)
    if os.path.abspath(s) != os.path.abspath(f"{a.out}/{n}"):
        shutil.copyfile(s, f"{a.out}/{n}")
    names.append(n)
json.dump({"name": a.name, "definition": {"kind": "embedding", "prepare": "prepare.loom", "control": "control.loom", "sources": names,
                                          "assets": ".", "options": {}, "pending_requests": 1}}, open(f"{a.out}/model.json", "w"), indent=1)
print(f"service {a.out}: stages {roots}, device roots {[a.state_bytes] + MORE} B, upload {packet_bytes} B per epoch, {a.epoch_blocks} blocks per epoch, returns {D} F32")
