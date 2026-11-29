#!/usr/bin/env python3
"""gen_kvq.py - COMPRESSED KEY/VALUE CACHE kernels (kernels/kvq<bits>.loom), generated from AMD's attention kernels.

Why: an F16 cache costs 2 x 2,048 bytes per token and attention layer (17 caches with the NextN block: 69.6 KB per
token), which limits this 16 GB card to a context of about 24K tokens.  Here a cached key or value head (256
numbers) is stored as 256 codes of B bits (B = 4, 5, 6 or 8) plus one F16 step per block of 32 numbers:

    record of one token in one cache (K or V), 32-bit words:
      words 0..127            the HIGH four bits of every code: number i of the 1,024 in word i / 8, bits 4 * (i % 8) ..
      next LOW words          the low P = B - 4 bits (none for B = 4): 32 / P numbers per word (P = 1: 32 words, 2: 64, 4: 128)
      last 16 words           32 steps as F16 (two per word): block b = i / 32
    B = 4: 144 words = 576 bytes, B = 5: 704, B = 6: 832, B = 8: 1,088          (F16: 2,048 bytes)
    number = (code - (2^B - 1) / 2) * step       (2^B levels placed symmetrically around zero)
    step   = STEP_FRACTION * (largest magnitude of the block) / ((2^B - 1) / 2), rounded to F16 by the writer; the writer
             then codes with exactly that rounded step:  code = clamp(floor(x / step), -2^(B-1), 2^(B-1) - 1) + 2^(B-1)
    (STEP_FRACTION 1.0: clipping the largest values to gain resolution made things clearly worse - tools/exact_model.py kvq.)

What is generated (AMD's source text is read from third_party/src/hrx-loom-library at generation time):
  manito_kvq_prepare_prefill[N] / manito_kvq_prepare_decode   normalise + rotate K as AMD's kernels do, then write the
                                                               coded records of K and V (instead of F16 rows)
  manito_attention_decode_split_matrix_partial_kvq             AMD's split decode kernel; the two places that copy 64
                                                               cache rows into workgroup memory decode the records
  manito_attention_prefill_matrix_kvq[N]                       AMD's tiled prefill kernel with the cache rows staged
                                                               in workgroup memory (AMD's loads them as matrix
                                                               fragments straight from the F16 cache, which a
                                                               coded cache cannot offer); one loop for all tiles
Everything after the staging (scores, online softmax, P * V, gate, reduction) is AMD's code unchanged.

  python3 -I kernels/gen_kvq.py --bits 6            writes kernels/kvq6.loom
"""
import argparse, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "third_party/src/hrx-loom-library/model/Qwen/Qwen3.8-27B/program/kernel")
STEP_FRACTION = 1.0
LOW_WORDS = {0: 0, 1: 32, 2: 64, 4: 128}


def words(bits):
    return 128 + LOW_WORDS[bits - 4] + 16


PRE2 = False    # --pre2: two query heads per staged tile in the prompt kernel (prefill_two below)
QUAD = False    # --quad: four window rows per cache traversal (quad_rows below)
WIDE = False    # --wide: wide cache reads in the attention kernels (wide_load below)
PAIR = False    # --pair: two window rows per cache traversal in the generation kernel (pair_rows below)
ROT = False     # --rot: the ROTATED coding (docs/kv-lowbit-2026-11-21.md): what llama.cpp does with -ctk/-ctv q4_0.
#   K (after normalisation and RoPE) is multiplied by the orthonormal 256-point Walsh-Hadamard matrix, V by the 64-point one
#   (four blocks); the queries get the same 256-point rotation (manito_kvq_qprep), so q . k is unchanged; the attention output
#   is rotated back once per query (manito_kvq_post).  Blocks of 32 rotated numbers are then coded like ggml q4_0:
#     d = (the number of largest magnitude) / -2^(B-1), F16;  code = min(2^B - 1, trunc(x / d + 2^(B-1) + 0.5));  value = (code - 2^(B-1)) * d
#   (a zero level, round to nearest, the largest number exact).  Measured on real K/V: layer attention output error 11.4% -> 7.3%.


def setup(bits, rot=False, pair=False, wide=False, quad=False, pre2=False):
    """Module state for one code size (the text builders below read these globals)."""
    global BITS, P, WORDS, RECORD_BYTES, KEY_TY, STEP_TY, LOW_BASE, STEP_BASE, CENTER, CONSTS, ROT, PAIR, WIDE, QUAD, PRE2
    assert bits in (4, 5, 6, 8), bits
    ROT = rot; PAIR = pair; WIDE = wide; QUAD = quad; PRE2 = pre2
    assert not quad or (pair and wide), "four rows per traversal builds on --pair --wide"
    assert not wide or bits == 4, "wide reads are written for the 4-bit record only"
    BITS, P = bits, bits - 4
    WORDS = words(bits); RECORD_BYTES = WORDS * 4
    LOW_BASE = 128; STEP_BASE = 2 * (128 + LOW_WORDS[P])      # first low word; first F16 index of the steps
    CENTER = float(1 << (bits - 1)) if rot else ((1 << bits) - 1) / 2
    KEY_TY = f"view<[%cache_capacity]x{WORDS}xi32>"; STEP_TY = f"view<[%cache_capacity]x{WORDS * 2}xf16>"
    CONSTS = f"""  %kv4_shifts = vector.constanti [0, 4, 8, 12, 16, 20, 24, 28] : vector<8xi32>
  %kv4_mask = vector.splati 15 : vector<8xi32>
  %kv4_center = vector.splatf {CENTER!r} : vector<8xf32>
  %kv4_c8 = index.constant 8 : index
  %kv4_c32 = index.constant 32 : index
  %kv4_step_base = index.constant {STEP_BASE} : index
""" + ("""  %kv4_c2 = index.constant 2 : index
  %kv4_c4 = index.constant 4 : index
  %kv4_c64 = index.constant 64 : index
  %kv4_zero_words = vector.splati 0 : vector<8xi32>
  %kv4_zero_steps = vector.splatf 0.0 : vector<2xf16>
""" if wide else "") + (f"""  %kv4_low_shifts = vector.constanti [{", ".join(str(P * j) for j in range(8))}] : vector<8xi32>
  %kv4_low_mask = vector.splati {(1 << P) - 1} : vector<8xi32>
  %kv4_low_bits = vector.splati {P} : vector<8xi32>
  %kv4_low_per_word = index.constant {32 // P} : index
  %kv4_low_base = index.constant {LOW_BASE} : index
  %kv4_low_p = index.constant {P} : index
""" if P else "")


def one(text, old, new, count=1):
    assert text.count(old) == count, (text.count(old), old[:120])
    return text.replace(old, new)


def between(text, start, end):
    i = text.index(start); j = text.index(end, i)
    return text[i:j]


def decode8(prefix, view, steps, token, head_channel, indent):
    """Eight consecutive numbers of one record as vector<8xf16> named %<prefix>_loaded (head_channel is a multiple of 8)."""
    t = f"""%{prefix}_word_index = index.div {head_channel}, %kv4_c8 : index
%{prefix}_word = view.load {view}[{token}, %{prefix}_word_index] : {KEY_TY} -> i32
%{prefix}_block = index.div {head_channel}, %kv4_c32 : index
%{prefix}_step_index = index.add %{prefix}_block, %kv4_step_base : index
%{prefix}_step16 = view.load {steps}[{token}, %{prefix}_step_index] : {STEP_TY} -> f16
%{prefix}_step = scalar.extf %{prefix}_step16 : f16 to f32
%{prefix}_words = vector.splat %{prefix}_word : vector<8xi32>
%{prefix}_shifted = vector.shrui %{prefix}_words, %kv4_shifts : vector<8xi32>
"""
    if P:
        t += f"""%{prefix}_high = vector.andi %{prefix}_shifted, %kv4_mask : vector<8xi32>
%{prefix}_low_word0 = index.div {head_channel}, %kv4_low_per_word : index
%{prefix}_low_word_index = index.add %{prefix}_low_word0, %kv4_low_base : index
%{prefix}_low_word = view.load {view}[{token}, %{prefix}_low_word_index] : {KEY_TY} -> i32
%{prefix}_low_slot = index.rem {head_channel}, %kv4_low_per_word : index
%{prefix}_low_offset_index = index.mul %{prefix}_low_slot, %kv4_low_p : index
%{prefix}_low_offset = index.cast %{prefix}_low_offset_index : index to i32
%{prefix}_low_group = scalar.shrui %{prefix}_low_word, %{prefix}_low_offset : i32
%{prefix}_low_words = vector.splat %{prefix}_low_group : vector<8xi32>
%{prefix}_low_shifted = vector.shrui %{prefix}_low_words, %kv4_low_shifts : vector<8xi32>
%{prefix}_low = vector.andi %{prefix}_low_shifted, %kv4_low_mask : vector<8xi32>
%{prefix}_high_up = vector.shli %{prefix}_high, %kv4_low_bits : vector<8xi32>
%{prefix}_codes = vector.ori %{prefix}_high_up, %{prefix}_low : vector<8xi32>
"""
    else:
        t += f"%{prefix}_codes = vector.andi %{prefix}_shifted, %kv4_mask : vector<8xi32>\n"
    t += f"""%{prefix}_levels0 = vector.sitofp %{prefix}_codes : vector<8xi32> to vector<8xf32>
%{prefix}_levels = vector.subf %{prefix}_levels0, %kv4_center : vector<8xf32>
%{prefix}_steps = vector.splat %{prefix}_step : vector<8xf32>
%{prefix}_values = vector.mulf %{prefix}_levels, %{prefix}_steps : vector<8xf32>
%{prefix}_loaded = vector.fptrunc %{prefix}_values : vector<8xf32> to vector<8xf16>
"""
    return "".join(indent + l + "\n" for l in t.strip().split("\n"))


def wide_load(prefix, view, steps, head_expr, stage_view, context="%context_count"):
    """The same tile copy with WIDE reads (4-bit records only): a lane reads one quarter of a cache row's record - 8 code
    words (64 numbers) in one load and their 2 steps in another - instead of one word and one step per 8 numbers.
    Why: measured 2026-11-21, about 92% of the depth-dependent attention time of a generation window was this copy
    (docs/kv-lowbit-2026-11-21.md); the copy issued 16 small loads per lane one after the other."""
    assert BITS == 4
    t = f"""    %{prefix}_iterations = index.div %cache_load_iterations, %kv4_c8 : index
    scf.for %load_iteration = [%c0 to %{prefix}_iterations step %c1] unroll {{
      %linear = index.madd %load_iteration, %load_stride, %workitem_vector : index
      %{prefix}_unit = index.div %linear, %kv4_c8 : index
      %tile_row0 = index.div %{prefix}_unit, %kv4_c4 : index
      %tile_row = index.assume %tile_row0 [range(%tile_row0, 0, 63)] : index
      %{prefix}_quarter = index.rem %{prefix}_unit, %kv4_c4 : index
      %row_valid = index.cmp ult, %tile_row, %tile_token_count : index
      %{prefix}_words, %{prefix}_steps2 = scf.if %row_valid -> (vector<8xi32>, vector<2xf16>) {{
        %token0 = index.add %key_origin, %tile_row : index
        %token = index.assume %token0 [lt(%token0, {context})] : index
        %{prefix}_q8 = index.mul %{prefix}_quarter, %kv4_c8 : index
        %{prefix}_word_index0 = index.madd {head_expr}, %kv4_c32, %{prefix}_q8 : index
        %{prefix}_word_index = index.assume %{prefix}_word_index0 [range(%{prefix}_word_index0, 0, 120), multiple_of(%{prefix}_word_index0, 8)] : index
        %{prefix}_w = vector.load {view}[%token, %{prefix}_word_index] : {KEY_TY} -> vector<8xi32>
        %{prefix}_q2 = index.mul %{prefix}_quarter, %kv4_c2 : index
        %{prefix}_step_index0 = index.madd {head_expr}, %kv4_c8, %{prefix}_q2 : index
        %{prefix}_step_index1 = index.add %{prefix}_step_index0, %kv4_step_base : index
        %{prefix}_step_index = index.assume %{prefix}_step_index1 [range(%{prefix}_step_index1, {STEP_BASE}, {STEP_BASE + 30}), multiple_of(%{prefix}_step_index1, 2)] : index
        %{prefix}_s = vector.load {steps}[%token, %{prefix}_step_index] : {STEP_TY} -> vector<2xf16>
        scf.yield %{prefix}_w, %{prefix}_s : vector<8xi32>, vector<2xf16>
      }} else {{
        scf.yield %kv4_zero_words, %kv4_zero_steps : vector<8xi32>, vector<2xf16>
      }}
"""
    for h in (0, 1):
        t += f"""      %{prefix}_step{h}_16 = vector.extract %{prefix}_steps2[{h}] : vector<2xf16> -> f16
      %{prefix}_step{h}_32 = scalar.extf %{prefix}_step{h}_16 : f16 to f32
      %{prefix}_step{h} = vector.splat %{prefix}_step{h}_32 : vector<8xf32>
"""
    for j in range(8):
        t += f"""      %{prefix}_word{j} = vector.extract %{prefix}_words[{j}] : vector<8xi32> -> i32
      %{prefix}_splat{j} = vector.splat %{prefix}_word{j} : vector<8xi32>
      %{prefix}_shifted{j} = vector.shrui %{prefix}_splat{j}, %kv4_shifts : vector<8xi32>
      %{prefix}_codes{j} = vector.andi %{prefix}_shifted{j}, %kv4_mask : vector<8xi32>
      %{prefix}_levels{j}_0 = vector.sitofp %{prefix}_codes{j} : vector<8xi32> to vector<8xf32>
      %{prefix}_levels{j} = vector.subf %{prefix}_levels{j}_0, %kv4_center : vector<8xf32>
      %{prefix}_values{j} = vector.mulf %{prefix}_levels{j}, %{prefix}_step{j // 4} : vector<8xf32>
      %{prefix}_half{j} = vector.fptrunc %{prefix}_values{j} : vector<8xf32> to vector<8xf16>
      %{prefix}_offset{j} = index.constant {8 * j} : index
      %{prefix}_channel{j}_0 = index.madd %{prefix}_quarter, %kv4_c64, %{prefix}_offset{j} : index
      %{prefix}_channel{j} = index.assume %{prefix}_channel{j}_0 [range(%{prefix}_channel{j}_0, 0, 248), multiple_of(%{prefix}_channel{j}_0, 8)] : index
      vector.store %{prefix}_half{j}, {stage_view}[%tile_row, %{prefix}_channel{j}] : vector<8xf16>, view<64x264xf16>
"""
    return t + "    }\n"


def stage_load(prefix, view, steps, head_expr, stage_view, context="%context_count"):
    """Copy one tile of 64 cache rows of one K/V head into workgroup memory (view<64x264xf16>), decoding the records.
    Same lane/row/channel assignment as AMD's split decode kernel."""
    if WIDE: return wide_load(prefix, view, steps, head_expr, stage_view, context)
    return f"""    scf.for %load_iteration = [%c0 to %cache_load_iterations step %c1] unroll {{
      %linear = index.madd %load_iteration, %load_stride, %workitem_vector : index
      %tile_row = index.div %linear, %c256 : index
      %channel0 = index.rem %linear, %c256 : index
      %channel = index.assume %channel0 [range(%channel0, 0, 248), multiple_of(%channel0, 8)] : index
      %row_valid = index.cmp ult, %tile_row, %tile_token_count : index
      %{prefix}_value = scf.if %row_valid -> (vector<8xf16>) {{
        %token0 = index.add %key_origin, %tile_row : index
        %token = index.assume %token0 [lt(%token0, {context})] : index
        %{prefix}_head_channel = index.madd {head_expr}, %c256, %channel : index
{decode8(prefix, view, steps, "%token", f"%{prefix}_head_channel", "        ")}        scf.yield %{prefix}_loaded : vector<8xf16>
      }} else {{
        scf.yield %c0_f16x8 : vector<8xf16>
      }}
      vector.store %{prefix}_value, {stage_view}[%tile_row, %channel] : vector<8xf16>, view<64x264xf16>
    }}
"""


def gen_decode_split():
    s = open(os.path.join(SRC, "attention_decode_split.loom")).read()
    body = between(s, "template.def<@qwen38.attention.decode_split.matrix> device", "// Combines split online-softmax states")
    body = body[body.index("\n") + 1:]                              # drop the template.def line
    body = one(body, "  template.return\n}\n", "  kernel.return\n}\n")
    body = one(body, "  %key_view = buffer.view %key_noalias[%c0_offset] : buffer -> view<[%cache_capacity]x1024xf16>\n"
                     "  %value_view = buffer.view %value_noalias[%c0_offset] : buffer -> view<[%cache_capacity]x1024xf16>\n",
               f"  %key_view = buffer.view %key_noalias[%c0_offset] : buffer -> {KEY_TY}\n  %key_steps = buffer.view %key_noalias[%c0_offset] : buffer -> {STEP_TY}\n"
               f"  %value_view = buffer.view %value_noalias[%c0_offset] : buffer -> {KEY_TY}\n  %value_steps = buffer.view %value_noalias[%c0_offset] : buffer -> {STEP_TY}\n" + CONSTS)
    for name, view, steps in (("key", "%key_view", "%key_steps"), ("value", "%value_view", "%value_steps")):
        old = (f"        %key_head_channel = index.madd %key_head, %c256, %channel : index\n"
               f"        %loaded = vector.load {view}[%token, %key_head_channel] : view<[%cache_capacity]x1024xf16> -> vector<8xf16>\n"
               f"        scf.yield %loaded : vector<8xf16>\n")
        new = (f"        %key_head_channel = index.madd %key_head, %c256, %channel : index\n" + decode8("kv4" + name, view, steps, "%token", "%key_head_channel", "        ")
               + f"        scf.yield %kv4{name}_loaded : vector<8xf16>\n")
        body = one(body, old, new)
    assert "x1024xf16" not in body
    if WIDE:
        for name, view, steps in (("key", "%key_view", "%key_steps"), ("value", "%value_view", "%value_steps")):
            start = "    scf.for %load_iteration = [%c0 to %cache_load_iterations step %c1] unroll {\n"; i = body.index(start)        # the first one left is the key loop, then the value loop
            j = body.index("\n    }\n", i) + len("\n    }\n")
            assert f"%kv4{name}_loaded" in body[i:j] and "%key_value_stage_view[%tile_row, %channel]" in body[i:j], name
            body = body[:i] + wide_load("kv4w" + name, view, steps, "%key_head", "%key_value_stage_view") + body[j:]
        assert "%cache_load_iterations step" not in body
    if PAIR: body = pair_rows(body)
    if QUAD: body = quad_rows(body)
    # TIMING EXPERIMENTS ONLY (KVQ_ABLATE=nodecode,noscore,nopv): the kernel then computes WRONG results on purpose, to
    # see what one cache traversal spends its time on.  nodecode = no cache reads and no decoding (the tiles are zeros),
    # noscore = no K x Q matrix products, nopv = no P x V matrix products.  Never set for a package that is used.
    abl = [x for x in os.environ.get("KVQ_ABLATE", "").split(",") if x]
    assert all(x in ("nodecode", "noscore", "nopv") for x in abl), abl
    if "nodecode" in abl:
        for name in ("key", "value"): body = one(body, f"        scf.yield %kv4{name}_loaded : vector<8xf16>\n", "        scf.yield %c0_f16x8 : vector<8xf16>\n")
    if "noscore" in abl: body = one(body, "      scf.yield %next_score_accumulator : vector<[%matrix_elements]xf32>\n", "      scf.yield %score_accumulator : vector<[%matrix_elements]xf32>\n")
    if "nopv" in abl: body = one(body, "    scf.yield %next_max, %next_sum, %next_output0, %next_output1, %next_output2, %next_output3 :", "    scf.yield %next_max, %next_sum, %scaled_output0, %scaled_output1, %scaled_output2, %scaled_output3 :")
    head = """// AMD's qwen38_attention_decode_split_matrix_partial with a coded K/V cache: the two loops that copy 64 cache rows
// into workgroup memory decode the records; everything else is AMD's text (attention_decode_split.loom).
kernel.def export("manito_attention_decode_split_matrix_partial_kvq") @manito_attention_decode_split_matrix_partial_kvq() {
  %unit = index.constant 1 : index
  %key_head_count = index.constant 4 : index
  %split_count = config.get @qwen38.attention.decode_split_count : index
  %workgroup_count = index.mul %key_head_count, %split_count : index
  %subgroups = index.constant 4 : index
  %width = target.subgroup.size : index
  %workgroup_size = index.mul %subgroups, %width : index
  kernel.launch.config workgroups(%workgroup_count, %unit, %unit) workgroup_size(%workgroup_size, %unit, %unit) : index
} launch(%token_count_data: index, %token_ordinal_data: index, %control_position_index_data: index, %control: buffer, %query: buffer, %key_cache: buffer, %value_cache: buffer, %partials: buffer) {
  %cache_capacity = config.get @qwen38.attention.cache_capacity : index
  %split_count = config.get @qwen38.attention.decode_split_count : index
"""
    return head + body


def pair_rows(body):
    """TWO window rows per cache traversal.  AMD's kernel puts the 6 query heads of one K/V head into a 16-column query
    tile and walks the whole cache once per row, so 10 of the 16 columns compute nothing.  Here columns 0..5 are the
    row `token_ordinal` and columns 6..11 the row after it (when there is one): the same traversal, decode and matrix
    products serve both.  The softmax tile already masks per column (a column sees cache rows <= its own position),
    so the first row never sees the second row's key.  The caller launches the kernel for rows 0, 2, ... only."""
    body = one(body, "  %context_count0 = index.add %position, %c1 : index\n",
               "  %pair_rest = index.sub %token_count, %token_ordinal : index\n  %pair_rows = index.min %pair_rest, %c2 : index\n  %pair_valid_rows = index.mul %pair_rows, %c6 : index\n"
               "  %pair_extra = index.sub %pair_rows, %c1 : index\n  %pair_last_ordinal0 = index.add %token_ordinal, %pair_extra : index\n"
               "  %pair_last_ordinal = index.assume %pair_last_ordinal0 [range(%pair_last_ordinal0, 0, 3), lt(%pair_last_ordinal0, %token_count)] : index\n"
               "  %pair_last0 = index.add %position, %pair_extra : index\n  %pair_last = index.assume %pair_last0 [range(%pair_last0, 0, 262143), lt(%pair_last0, %cache_capacity)] : index\n"
               "  %context_count0 = index.add %pair_last, %c1 : index\n")
    for r in range(4):
        body = one(body, f"  %query_valid{r} = index.cmp ult, %query_row{r}, %c6 : index\n",
                   f"  %query_valid{r} = index.cmp ult, %query_row{r}, %pair_valid_rows : index\n  %pair_hi{r} = index.div %query_row{r}, %c6 : index\n  %pair_row{r}_0 = index.rem %query_row{r}, %c6 : index\n"
                   f"  %pair_row{r} = index.assume %pair_row{r}_0 [range(%pair_row{r}_0, 0, 5)] : index\n  %pair_ord{r}_0 = index.add %token_ordinal, %pair_hi{r} : index\n  %pair_ord{r}_1 = index.min %pair_ord{r}_0, %pair_last_ordinal : index\n"
                   f"  %pair_ord{r} = index.assume %pair_ord{r}_1 [range(%pair_ord{r}_1, 0, 3), lt(%pair_ord{r}_1, %token_count)] : index\n"
                   f"  %pair_pos{r}_0 = index.add %position, %pair_hi{r} : index\n  %pair_pos{r} = index.cast %pair_pos{r}_0 : index to i32\n")
        old = f"%partial_view[%token_ordinal, %key_head, %split, %query_row{r}, "
        assert body.count(old) == 6, body.count(old)
        body = body.replace(old, f"%partial_view[%pair_ord{r}, %key_head, %split, %pair_row{r}, ")
    body = one(body, "  %position_word = index.cast %position : index to i32\n  %query_positions = vector.splat %position_word : vector<4xi32>\n",
               "  %query_positions = vector.from_elements %pair_pos0, %pair_pos1, %pair_pos2, %pair_pos3 : vector<4xi32>\n")
    body = one(body, "    %query_valid = index.cmp ult, %local_query_row, %c6 : index\n", "    %query_valid = index.cmp ult, %local_query_row, %pair_valid_rows : index\n")
    body = one(body, "      %query_head0 = index.add %query_head_base0, %local_query_row : index\n",
               "      %pair_q_hi = index.div %local_query_row, %c6 : index\n      %pair_q_row = index.rem %local_query_row, %c6 : index\n      %pair_q_ord0 = index.add %token_ordinal, %pair_q_hi : index\n"
               "      %pair_q_ord = index.assume %pair_q_ord0 [range(%pair_q_ord0, 0, 3), lt(%pair_q_ord0, %token_count)] : index\n      %query_head0 = index.add %query_head_base0, %pair_q_row : index\n")
    body = one(body, "%query_view[%token_ordinal, %query_head, %query_channel]", "%query_view[%pair_q_ord, %query_head, %query_channel]")
    return body


def softmax16():
    """AMD's softmax tile with 16-column panels instead of 24 (64 x 16 F32 scores, 64 x 16 F16 probabilities): the same
    code, 3 KiB less workgroup memory per tile, which is what lets two query tiles share one staged K/V tile."""
    s = open(os.path.join(SRC, "attention_softmax.loom")).read()
    decl = [l for l in s.split("\n") if l.startswith("template.decl @qwen38.attention.softmax_tile(")]; assert len(decl) == 1
    body = s[s.index("template.def<@qwen38.attention.softmax_tile>"):]; body = body[:body.index("\n}\n") + 3]
    t = decl[0] + "\n\n" + body
    assert t.count("64x24") == 4, t.count("64x24")
    return t.replace("@qwen38.attention.softmax_tile", "@manito.attention.softmax_tile16").replace("@qwen38_attention_softmax_tile", "@manito_attention_softmax_tile16").replace("64x24", "64x16") + "\n"


def quad_rows(body):
    """FOUR window rows per cache traversal (on top of pair_rows): a second 16-column query tile (rows r + 2, r + 3)
    is scored against the SAME staged K tile and accumulated against the SAME staged V tile, so the cache is read and
    decoded once for four rows.  Cost: a second set of matrix products, a second softmax and two more barriers per
    tile; workgroup memory 62,976 bytes (two query stages, 16-column softmax panels).  The caller launches the
    kernel for row 0 of each group of four only."""
    O = "vector<[%output_elements]xf32>"
    body = one(body, "  %query_stage_bytes = index.constant 8448 : offset\n", "  %query_stage_bytes = index.constant 16896 : offset\n  %quad_query_offset = index.constant 8448 : offset\n  %quad_scale_offset = index.constant 1024 : offset\n")
    body = one(body, "  %score_stage_bytes = index.constant 6144 : offset\n", "  %score_stage_bytes = index.constant 4096 : offset\n")
    body = one(body, "  %probability_stage_bytes = index.constant 3072 : offset\n", "  %probability_stage_bytes = index.constant 2048 : offset\n")
    body = one(body, "  %probability_transposed_layout = encoding.layout.strided [1, 24] : encoding<layout>\n", "  %probability_transposed_layout = encoding.layout.strided [1, 16] : encoding<layout>\n")
    assert body.count("view<64x24xf32>") == 2; body = body.replace("view<64x24xf32>", "view<64x16xf32>")
    assert body.count("@qwen38.attention.softmax_tile") == 1; body = body.replace("@qwen38.attention.softmax_tile", "@manito.attention.softmax_tile16")
    body = one(body, "  %probability_stage = buffer.alloca<workgroup> align(16) %probability_stage_bytes : buffer\n",
               "  %probability_stage = buffer.alloca<workgroup> align(16) %probability_stage_bytes : buffer\n  %probability_stage_b = buffer.alloca<workgroup> align(16) %probability_stage_bytes : buffer\n")
    body = one(body, "  %scale_view = buffer.view %product_stage[%c0_offset] : buffer -> view<16x16xf32>\n",
               "  %scale_view = buffer.view %product_stage[%c0_offset] : buffer -> view<16x16xf32>\n  %scale_view_b = buffer.view %product_stage[%quad_scale_offset] : buffer -> view<16x16xf32>\n"
               "  %query_stage_view_b = buffer.view %query_stage[%quad_query_offset] : buffer -> view<16x264xf16>\n  %query_transposed_view_b = buffer.view %query_stage[%quad_query_offset] : buffer -> view<256x16xf16, %query_transposed_layout>\n")
    # rows of the traversal: tile A = rows r, r + 1 (pair_rows), tile B = rows r + 2, r + 3
    body = one(body, "  %pair_extra = index.sub %pair_rows, %c1 : index\n",
               "  %quad_total = index.min %pair_rest, %c4 : index\n  %quad_rows = index.sub %quad_total, %pair_rows : index\n  %quad_valid_rows = index.mul %quad_rows, %c6 : index\n  %pair_extra = index.sub %quad_total, %c1 : index\n")
    bdefs = ("  %quad_base0 = index.add %token_ordinal, %c2 : index\n  %quad_base1 = index.min %quad_base0, %pair_last_ordinal : index\n"
             "  %quad_base = index.assume %quad_base1 [range(%quad_base1, 0, 3), lt(%quad_base1, %token_count)] : index\n")
    for r in range(4):
        bdefs += (f"  %bvalid{r} = index.cmp ult, %query_row{r}, %quad_valid_rows : index\n  %bord{r}_0 = index.add %quad_base, %pair_hi{r} : index\n  %bord{r}_1 = index.min %bord{r}_0, %pair_last_ordinal : index\n"
                  f"  %bord{r} = index.assume %bord{r}_1 [range(%bord{r}_1, 0, 3), lt(%bord{r}_1, %token_count)] : index\n"
                  f"  %bpos{r}_0 = index.add %pair_pos{r}_0, %c2 : index\n  %bpos{r} = index.cast %bpos{r}_0 : index to i32\n")
    bdefs += ("  %query_positions_b = vector.from_elements %bpos0, %bpos1, %bpos2, %bpos3 : vector<4xi32>\n  %query_valid_b = vector.from_elements %bvalid0, %bvalid1, %bvalid2, %bvalid3 : vector<4xi1>\n")
    body = one(body, "  %query_valid = vector.from_elements %query_valid0, %query_valid1, %query_valid2, %query_valid3 : vector<4xi1>\n",
               "  %query_valid = vector.from_elements %query_valid0, %query_valid1, %query_valid2, %query_valid3 : vector<4xi1>\n" + bdefs)
    # the query stage of tile B
    i = body.index("  // Scale and truncate the six query rows once before the cache traversal.\n"); j = body.index("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n", i)
    q = body[i:j]; q = q[q.index("\n") + 1:]
    q = one(q, "%pair_valid_rows", "%quad_valid_rows"); q = one(q, "%pair_q_ord0 = index.add %token_ordinal, %pair_q_hi", "%pair_q_ord0 = index.add %quad_base, %pair_q_hi"); q = one(q, "%query_stage_view[", "%query_stage_view_b[")
    body = body[:j] + q + body[j:]
    # scores + softmax of tile B, right after tile A's (the staged K tile is still in workgroup memory)
    i = body.index("    %score_init_values = vector.splatf 0.0"); end = "    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
    j = body.index("    // Reuse the same LDS allocation for V"); blk = body[i:j].rstrip("\n") + "\n"; assert blk.endswith(end) and blk.count(end) == 2
    b = blk
    for a_, b_ in (("%score_init_values", "%score_init_values_b"), ("%score_init ", "%score_init_b "), ("%score_fragment", "%score_fragment_b"), ("%next_max", "%next_max_b"), ("%next_sum", "%next_sum_b"), ("%old_scale", "%old_scale_b"),
                   ("%scale_leader", "%scale_leader_b"), ("%query_transposed_view[", "%query_transposed_view_b["), ("%scale_view[", "%scale_view_b["),
                   ("%query_positions, %query_valid, %current_max, %current_sum, %score_stage, %probability_stage)", "%query_positions_b, %query_valid_b, %current_max_b, %current_sum_b, %score_stage, %probability_stage_b)")):
        assert a_ in b, a_; b = b.replace(a_, b_)
    body = body[:j] + b + "\n" + body[j:]
    # P x V of tile B against the same staged V tile
    i = body.index("    %fragment_scale = vector.fragment.load<init> %scale_view[%c0, %c0]"); j = body.index("    // All V fragment reads complete before the next tile replaces K/V LDS.\n")
    blk = body[i:j]
    b = "\n".join(l for l in blk.split("\n") if not l.lstrip().startswith(("%column_offset", "%product_column")))
    for a_, b_ in (("%fragment_scale", "%fragment_scale_b"), ("%scale_view[", "%scale_view_b["), ("%scaled_output", "%scaled_output_b"), ("%current_output", "%current_output_b"), ("%next_output", "%next_output_b"), ("%probability_stage,", "%probability_stage_b,")):
        assert a_ in b, a_; b = b.replace(a_, b_)
    body = body[:j] + b + body[j:]
    # loop state of both tiles
    i = body.index("  %final_max, %final_sum, %final_output0,"); j = body.index("\n", i)
    body = (body[:i] + "  %final_max, %final_sum, " + ", ".join(f"%final_output{n}" for n in range(4)) + ", %final_max_b, %final_sum_b, " + ", ".join(f"%final_output_b{n}" for n in range(4))
            + " = scf.for %key_origin = [%split_begin to %split_end step %c64](%current_max = %negative_f32x4 : vector<4xf32>, %current_sum = %c0_f32x4 : vector<4xf32>, " + ", ".join(f"%current_output{n} = %output_zero{n} : {O}" for n in range(4))
            + ", %current_max_b = %negative_f32x4 : vector<4xf32>, %current_sum_b = %c0_f32x4 : vector<4xf32>, " + ", ".join(f"%current_output_b{n} = %output_zero{n} : {O}" for n in range(4))
            + ") -> (" + ", ".join(["vector<4xf32>", "vector<4xf32>"] + [O] * 4) * 1 + ", " + ", ".join(["vector<4xf32>", "vector<4xf32>"] + [O] * 4) + ") {" + body[j:])
    i = body.index("    scf.yield %next_max, %next_sum, %next_output0,"); j = body.index("\n", i)
    body = (body[:i] + "    scf.yield %next_max, %next_sum, " + ", ".join(f"%next_output{n}" for n in range(4)) + ", %next_max_b, %next_sum_b, " + ", ".join(f"%next_output_b{n}" for n in range(4)) + " : "
            + ", ".join((["vector<4xf32>", "vector<4xf32>"] + [O] * 4) * 2) + body[j:])
    # publish tile B: the same panel walk, to rows r + 2, r + 3 of the partials
    i = body.index("  // The retained fragments cross the existing F32 panel only after traversal.\n"); j = body.index("  %is_leader = index.cmp eq, %lane, %c0 : index\n"); k = body.index("  kernel.return\n")
    pub, lead = body[i:j], body[j:k]
    def to_b(t):
        for a_, b_ in (("%final_output", "%final_output_b"), ("%final_max", "%final_max_b"), ("%final_sum", "%final_sum_b"), ("%published_output", "%published_output_b"), ("%publish_tile", "%publish_tile_b"), ("%publish_owner", "%publish_owner_b"), ("%is_leader", "%is_leader_b")):
            t = t.replace(a_, b_)
        for r in range(4): t = t.replace(f"scf.if %query_valid{r} {{", f"scf.if %bvalid{r} {{").replace(f"%partial_view[%pair_ord{r},", f"%partial_view[%bord{r},")
        assert "%pair_ord" not in t and "%query_valid" not in t; return t
    body = body[:k] + to_b(pub) + to_b(lead) + body[k:]
    return body


def prefill_two(body):
    """TWO query heads per staged K/V tile in the prompt kernel.  The kernel computed 16 query rows of ONE query head per
    workgroup and decoded the K/V tiles of its K/V head for that head alone - six heads share a K/V head, so every
    tile was read and decoded six times per 16 rows.  Here a workgroup takes heads 2j and 2j + 1 (the same K/V head):
    one decode, two sets of matrix products.  Same rows, so positions and masks are shared.  Workgroup memory 62,976
    bytes with the 16-column softmax panels (softmax16).  Measured before: 43 % of a 94K prompt read was this kernel."""
    import re
    O = "vector<[%output_elements]xf32>"
    body = one(body, "  %c24 = index.constant 24 : index\n", "  %c24 = index.constant 24 : index\n  %c12 = index.constant 12 : index\n")
    body = one(body, "kernel.launch.config workgroups(%query_tile_count, %c24, %c1)", "kernel.launch.config workgroups(%query_tile_count, %c12, %c1)")
    body = one(body, "  %query_head = index.assume %query_head0 [range(%query_head0, 0, 23)] : index\n",
               "  %two_pair = index.assume %query_head0 [range(%query_head0, 0, 11)] : index\n  %two_c2 = index.constant 2 : index\n  %two_head = index.mul %two_pair, %two_c2 : index\n"
               "  %query_head = index.assume %two_head [range(%two_head, 0, 22), multiple_of(%two_head, 2)] : index\n")
    body = one(body, "  %query_stage_bytes = index.constant 8448 : offset\n", "  %query_stage_bytes = index.constant 16896 : offset\n  %two_query_offset = index.constant 8448 : offset\n  %two_scale_offset = index.constant 1024 : offset\n")
    body = one(body, "  %score_stage_bytes = index.constant 6144 : offset\n", "  %score_stage_bytes = index.constant 4096 : offset\n")
    body = one(body, "  %probability_stage_bytes = index.constant 3072 : offset\n", "  %probability_stage_bytes = index.constant 2048 : offset\n")
    body = one(body, "  %probability_transposed_layout = encoding.layout.strided [1, 24] : encoding<layout>\n", "  %probability_transposed_layout = encoding.layout.strided [1, 16] : encoding<layout>\n")
    assert body.count("view<64x24xf32>") == 2; body = body.replace("view<64x24xf32>", "view<64x16xf32>")
    assert body.count("@qwen38.attention.softmax_tile") == 1; body = body.replace("@qwen38.attention.softmax_tile", "@manito.attention.softmax_tile16")
    body = one(body, "  %query_head_base = index.mul %query_head, %c256 : index\n", "  %query_head_base = index.mul %query_head, %c256 : index\n  %query_head_base_b = index.add %query_head_base, %c256 : index\n")
    body = one(body, "  %probability_stage = buffer.alloca<workgroup> align(16) %probability_stage_bytes : buffer\n",
               "  %probability_stage = buffer.alloca<workgroup> align(16) %probability_stage_bytes : buffer\n  %probability_stage_b = buffer.alloca<workgroup> align(16) %probability_stage_bytes : buffer\n")
    body = one(body, "  %scale_view = buffer.view %product_stage[%c0_offset] : buffer -> view<16x16xf32>\n",
               "  %scale_view = buffer.view %product_stage[%c0_offset] : buffer -> view<16x16xf32>\n  %scale_view_b = buffer.view %product_stage[%two_scale_offset] : buffer -> view<16x16xf32>\n"
               "  %query_stage_view_b = buffer.view %query_stage[%two_query_offset] : buffer -> view<16x264xf16>\n  %query_transposed_view_b = buffer.view %query_stage[%two_query_offset] : buffer -> view<256x16xf16, %query_transposed_layout>\n")
    # the query stage of the second head
    i = body.index("  scf.for %load_iteration = [%c0 to %c4 step %c1] unroll {\n"); j = body.index("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n", i)
    q = body[i:j]; q = one(q, "%query_head_base,", "%query_head_base_b,"); q = one(q, "%query_stage_view[", "%query_stage_view_b[")
    body = body[:j] + q + body[j:]
    # scores + softmax of the second head on the staged K tile
    i = body.index("    %score_init_values = vector.splatf 0.0"); j = body.index("    // the same workgroup memory now takes V")
    blk = body[i:j].rstrip("\n") + "\n"; b = blk
    for a_, b_ in (("%score_init_values", "%score_init_values_b"), ("%score_init ", "%score_init_b "), ("%score_fragment", "%score_fragment_b"), ("%next_max", "%next_max_b"), ("%next_sum", "%next_sum_b"), ("%old_scale", "%old_scale_b"),
                   ("%query_transposed_view[", "%query_transposed_view_b["), ("%scale_view[", "%scale_view_b["),
                   ("%current_max, %current_sum, %score_stage, %probability_stage)", "%current_max_b, %current_sum_b, %score_stage, %probability_stage_b)")):
        assert a_ in b, a_; b = b.replace(a_, b_)
    b = re.sub(r"%(scale_leader|scale_owner|publishes_scale)\b", r"%\1_b", b)
    body = body[:j] + b + "\n" + body[j:]
    # P x V of the second head against the staged V tile
    i = body.index("    %fragment_scale = vector.fragment.load<init> %scale_view[%c0, %c0]"); j = body.index("    // all V fragment reads complete before the next tile replaces the staged rows\n")
    b = "\n".join(l for l in body[i:j].split("\n") if not l.lstrip().startswith(("%column_offset", "%product_column")))
    for a_, b_ in (("%fragment_scale", "%fragment_scale_b"), ("%scale_view[", "%scale_view_b["), ("%scaled_output", "%scaled_output_b"), ("%current_output", "%current_output_b"), ("%next_output", "%next_output_b"), ("%probability_stage,", "%probability_stage_b,")):
        assert a_ in b, a_; b = b.replace(a_, b_)
    body = body[:j] + b + body[j:]
    # loop state
    i = body.index("  %final_max, %final_sum, %final_output0,"); j = body.index("\n", i); head = body[i:j]
    rng = head[head.index("scf.for %key_origin = ["):head.index("](") + 2]
    T2 = ", ".join((["vector<4xf32>", "vector<4xf32>"] + [O] * 4) * 2)
    body = (body[:i] + "  %final_max, %final_sum, " + ", ".join(f"%final_output{n}" for n in range(4)) + ", %final_max_b, %final_sum_b, " + ", ".join(f"%final_output_b{n}" for n in range(4)) + " = " + rng
            + "%current_max = %negative_f32x4 : vector<4xf32>, %current_sum = %c0_f32x4 : vector<4xf32>, " + ", ".join(f"%current_output{n} = %output_zero{n} : {O}" for n in range(4))
            + ", %current_max_b = %negative_f32x4 : vector<4xf32>, %current_sum_b = %c0_f32x4 : vector<4xf32>, " + ", ".join(f"%current_output_b{n} = %output_zero{n} : {O}" for n in range(4)) + ") -> (" + T2 + ") {" + body[j:])
    i = body.index("    scf.yield %next_max, %next_sum, %next_output0,"); j = body.index("\n", i)
    body = body[:i] + "    scf.yield %next_max, %next_sum, " + ", ".join(f"%next_output{n}" for n in range(4)) + ", %next_max_b, %next_sum_b, " + ", ".join(f"%next_output_b{n}" for n in range(4)) + " : " + T2 + body[j:]
    # normalize, gate and store the second head
    i = body.index("  %sum0_scalar = vector.extract %final_sum[0]"); k = body.rindex("  kernel.return\n")
    tail = body[i:k]
    t = re.sub(r"%(final_sum|final_output|sum\d_scalar|safe_sum|inverse_sum\d_f32|inverse_sum|output_channel|publication_tile|publication_owner)", r"%two_\1", tail)
    t = one(t, "%two_output_channel = index.add %query_head_base, ", "%two_output_channel = index.add %query_head_base_b, ")
    t = t.replace("%two_final_sum", "%final_sum_b").replace("%two_final_output", "%final_output_b")
    body = body[:k] + t + body[k:]
    return body


def gen_prefill():
    s = open(os.path.join(SRC, "attention_prefill_matrix.loom")).read()
    body = between(s, "template.def<@qwen38.attention.matrix> device", 'kernel.def export("qwen38_attention_prefill_f16_matrix")')
    body = body[body.index("\n") + 1:]
    body = one(body, "  template.return\n}\n", "  kernel.return\n}\n")
    # not paged: the physical row of a token is its position (AMD's wrapper passes pool_capacity 0)
    body = one(body, "  %c0_2 = index.constant 0 : index\n  %paged = index.cmp ne, %pool_capacity, %c0_2 : index\n  %physical_capacity = scf.select %paged, %pool_capacity, %logical_capacity : index\n", "")
    body = one(body, "  %key_aligned, %value_aligned = buffer.assume.alignment %key_cache, %value_cache {minimum_alignment = 16} : buffer, buffer\n"
                     "  %key_view = buffer.view %key_aligned[%key_cache_origin] : buffer -> view<[%physical_capacity]x1024xf16>\n"
                     "  %value_view = buffer.view %value_aligned[%value_cache_origin] : buffer -> view<[%physical_capacity]x1024xf16>\n",
               f"  %key_view = buffer.view %key_cache[%c0_offset] : buffer -> {KEY_TY}\n  %key_steps = buffer.view %key_cache[%c0_offset] : buffer -> {STEP_TY}\n"
               f"  %value_view = buffer.view %value_cache[%c0_offset] : buffer -> {KEY_TY}\n  %value_steps = buffer.view %value_cache[%c0_offset] : buffer -> {STEP_TY}\n" + CONSTS
               + "  %c8 = index.constant 8 : index\n  %c512 = index.constant 512 : index\n  %load_stride = index.mul %workgroup_size, %c8 : index\n"
                 "  %cache_load_iterations = index.div %c512, %width : index\n  %workitem_vector = index.mul %workitem, %c8 : index\n  %c0_f16x8 = vector.splatf 0.0 : vector<8xf16>\n"
                 "  %key_value_stage_bytes = index.constant 33792 : offset\n  %key_value_columns = index.constant 264 : index\n")
    body = one(body, "  %tail_key_value_stage = buffer.alloca<workgroup> align(16) %tail_key_value_stage_bytes : buffer\n", "  %key_value_stage = buffer.alloca<workgroup> align(16) %key_value_stage_bytes : buffer\n")
    body = one(body, "  %tail_key_value_stage_view = buffer.view %tail_key_value_stage[%c0_offset] : buffer -> view<16x264xf16>\n", "  %key_value_stage_view = buffer.view %key_value_stage[%c0_offset] : buffer -> view<64x264xf16>\n")
    body = one(body, "  %control_view = buffer.view %control[%control_origin] : buffer -> view<2xi32>\n", "  %control_view = buffer.view %control[%c0_offset] : buffer -> view<2xi32>\n")
    body = one(body, "  %activation_origin = index.scale %token_begin, %activation_row_bytes : index, offset -> offset\n", "  %activation_origin = index.constant 0 : offset\n")
    # the two history loops (full 64-row tiles straight from the cache, then a tail in 16-row steps) -> one staged loop
    start = body.index("  %full_max, %full_sum, %full_output0, %full_output1, %full_output2, %full_output3 = scf.for %key_origin")
    end = body.index("  %sum0_scalar = vector.extract %final_sum[0]")
    carried = "%current_max = %negative_f32x4 : vector<4xf32>, %current_sum = %c0_f32x4 : vector<4xf32>, " + ", ".join(f"%current_output{i} = %output_zero{i} : vector<[%output_elements]xf32>" for i in range(4))
    types = "vector<4xf32>, vector<4xf32>, " + ", ".join("vector<[%output_elements]xf32>" for _ in range(4))
    acc = ""
    for i in range(4):
        acc += (f"    %column_offset{i} = index.constant {64 * i} : index\n    %product_column{i} = index.add %subgroup_product_channel, %column_offset{i} : index\n"
                f"    %scaled_output{i} = vector.mulf<reassoc|nnan|ninf|nsz|contract> %current_output{i}, %fragment_scale : vector<[%output_elements]xf32>\n")
    for i in range(4):
        acc += (f"    %next_output{i} = template.apply<@tensor.matrix.f16_16x16.accumulate_f32>(%output_elements, %c64, %c64, %probability_transposed_layout, %probability_stage, %c64, %key_value_columns, %key_value_stage, %c0_offset, %c0, %product_column{i}, %scaled_output{i}) : "
                f"(index, index, index, encoding<layout>, buffer, index, index, buffer, offset, index, index, vector<[%output_elements]xf32>) -> (vector<[%output_elements]xf32>)\n")
    loop = f"""  // ONE loop over the visible history in tiles of 64 cache rows (the last tile may be partial; rows past the context
  // are zero and masked by the softmax). K, then V, of a tile are decoded from their coded records into workgroup memory.
  %final_max, %final_sum, %final_output0, %final_output1, %final_output2, %final_output3 = scf.for %key_origin = [%c0 to %context_count step %c64]({carried}) -> ({types}) {{
    %remaining = index.sub %context_count, %key_origin : index
    %tile_token_count = index.min %remaining, %c64 : index
{stage_load("kv4key", "%key_view", "%key_steps", "%key_value_head", "%key_value_stage_view")}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)

    %score_init_values = vector.splatf 0.0 : vector<[%matrix_elements]xf32>
    %score_init = vector.fragment<init> %score_init_values shape [%m, %n] : vector<[%matrix_elements]xf32>
    %score_fragment = scf.for %head_tile = [%c0 to %c256 step %c16](%score_accumulator = %score_init : vector<[%matrix_elements]xf32>) -> (vector<[%matrix_elements]xf32>) unroll schedule(recurrence) {{
      %key_fragment = vector.fragment.load<lhs> %key_value_stage_view[%subgroup_score_column, %head_tile] shape [%m, %k] : view<64x264xf16> -> vector<[%operand_elements]xf16>
      %query_fragment = vector.fragment.load<rhs> %query_transposed_view[%head_tile, %c0] shape [%k, %n] : view<256x16xf16, %query_transposed_layout> -> vector<[%operand_elements]xf16>
      %next_score_accumulator = vector.mma %key_fragment, %query_fragment, %score_accumulator : vector<[%operand_elements]xf16>, vector<[%operand_elements]xf16>, vector<[%matrix_elements]xf32>
      scf.yield %next_score_accumulator : vector<[%matrix_elements]xf32>
    }}
    vector.fragment.store<result> %score_fragment, %score_stage_view[%subgroup_score_column, %c0] shape [%m, %n] : vector<[%matrix_elements]xf32>, view<64x24xf32>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)

    %next_max, %next_sum, %old_scale = template.apply<@qwen38.attention.softmax_tile>(%c64, %tile_token_count, %key_origin, %subgroup_query_row, %lane, %query_positions, %query_valid, %current_max, %current_sum, %score_stage, %probability_stage) : (index, index, index, index, index, vector<4xi32>, vector<4xi1>, vector<4xf32>, vector<4xf32>, buffer, buffer) -> (vector<4xf32>, vector<4xf32>, vector<4xf32>)
    %scale_leader = index.cmp ult, %lane, %c16 : index
    scf.if %scale_leader {{
      %row_scale0 = vector.extract %old_scale[0] : vector<4xf32> -> f32
      view.store %row_scale0, %scale_view[%query_row0, %lane] : f32, view<16x16xf32>
      %row_scale1 = vector.extract %old_scale[1] : vector<4xf32> -> f32
      view.store %row_scale1, %scale_view[%query_row1, %lane] : f32, view<16x16xf32>
      %row_scale2 = vector.extract %old_scale[2] : vector<4xf32> -> f32
      view.store %row_scale2, %scale_view[%query_row2, %lane] : f32, view<16x16xf32>
      %row_scale3 = vector.extract %old_scale[3] : vector<4xf32> -> f32
      view.store %row_scale3, %scale_view[%query_row3, %lane] : f32, view<16x16xf32>
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)

    // the same workgroup memory now takes V: every reader of K has finished
{stage_load("kv4value", "%value_view", "%value_steps", "%key_value_head", "%key_value_stage_view")}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)

    %fragment_scale = vector.fragment.load<init> %scale_view[%c0, %c0] shape [%m, %n] : view<16x16xf32> -> vector<[%output_elements]xf32>
{acc}    // all V fragment reads complete before the next tile replaces the staged rows
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield %next_max, %next_sum, %next_output0, %next_output1, %next_output2, %next_output3 : {types}
  }}

"""
    body = body[:start] + loop + body[end:]
    drop = ("  %full_block_count = ", "  %full_context_count0 = ", "  %full_context_count = ", "  %tail_key_value_stage_bytes = ", "  %tail_key_value_columns = ")
    body = "\n".join(l for l in body.split("\n") if not l.startswith(drop))
    for gone in ("%tail_", "%physical_capacity", "%full_", "x1024xf16", "%key_aligned", "%value_aligned", "%map", "%pool_capacity", "%token_begin", "%key_cache_origin", "%value_cache_origin", "%control_origin", "@qwen38_kv_position"):
        assert gone not in body, (gone, [l[:160] for l in body.split("\n") if gone in l][:3])
    head = """// AMD's tiled causal prefill attention (qwen38_attention_prefill_f16_matrix) with a coded K/V cache. One
// four-subgroup workgroup computes 16 query rows of one query head; a tile of 64 cache rows of its K/V head is
// decoded into workgroup memory first (AMD loads those rows as matrix fragments straight from the F16 cache).
kernel.def export("manito_attention_prefill_matrix_kvq") @manito_attention_prefill_matrix_kvq(%token_count0: index) {
  %token_count = index.assume %token_count0 [range(%token_count0, 1, 512)] : index
  %c1 = index.constant 1 : index
  %c15 = index.constant 15 : index
  %c16 = index.constant 16 : index
  %c24 = index.constant 24 : index
  %subgroups = index.constant 4 : index
  %width = target.subgroup.size : index
  %threads = index.mul %subgroups, %width : index
  %padded_token_count = index.add %token_count, %c15 : index
  %query_tile_count = index.div %padded_token_count, %c16 : index
  kernel.launch.config workgroups(%query_tile_count, %c24, %c1) workgroup_size(%threads, %c1, %c1) : index
} launch(%control: buffer, %query0: buffer, %gate0: buffer, %key_cache0: buffer, %value_cache0: buffer, %output0: buffer) {
  %query_tile = kernel.workgroup.id<x> : index
  %query_head0 = kernel.workgroup.id<y> : index
  %query_head = index.assume %query_head0 [range(%query_head0, 0, 23)] : index
  %workitem = kernel.workitem.id<x> : index
  %subgroup0 = kernel.subgroup.id : index
  %subgroup = index.assume %subgroup0 [range(%subgroup0, 0, 3)] : index
  %lane = kernel.subgroup.lane.id : index
  %query, %gate, %key_cache, %value_cache, %output = buffer.assume.noalias %query0, %gate0, %key_cache0, %value_cache0, %output0 : buffer, buffer, buffer, buffer, buffer
  %logical_capacity = config.get @qwen38.attention.cache_capacity : index
  %cache_capacity = config.get @qwen38.attention.cache_capacity : index
"""
    return head + body


OLD_RULE = '''    %kv4_key_abs = scalar.absf KIN : f32
    %kv4_value_abs = scalar.absf VIN : f32
    view.store %kv4_key_abs, %kv4_stat_view[%kv4_c0, %lane] : f32, view<2x256xf32>
    view.store %kv4_value_abs, %kv4_stat_view[%kv4_c1, %lane] : f32, view<2x256xf32>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %kv4_block = index.div %lane, %kv4_c32 : index
    %kv4_block_base = index.mul %kv4_block, %kv4_c32 : index
    %kv4_zero = scalar.constant 0.0 : f32
    %kv4_key_max, %kv4_value_max = scf.for %kv4_member = [%kv4_c0 to %kv4_c32 step %kv4_c1](%kv4_km = %kv4_zero : f32, %kv4_vm = %kv4_zero : f32) -> (f32, f32) {
      %kv4_member_lane0 = index.add %kv4_block_base, %kv4_member : index
      %kv4_member_lane = index.assume %kv4_member_lane0 [range(%kv4_member_lane0, 0, 255)] : index
      %kv4_ka = view.load %kv4_stat_view[%kv4_c0, %kv4_member_lane] : view<2x256xf32> -> f32
      %kv4_va = view.load %kv4_stat_view[%kv4_c1, %kv4_member_lane] : view<2x256xf32> -> f32
      %kv4_km1 = scalar.maxnumf %kv4_km, %kv4_ka : f32
      %kv4_vm1 = scalar.maxnumf %kv4_vm, %kv4_va : f32
      scf.yield %kv4_km1, %kv4_vm1 : f32, f32
    }
    %kv4_factor = scalar.constant FACTOR : f32
    %kv4_tiny = scalar.constant 1e-30 : f32
    %kv4_low = scalar.constant LOW : f32
    %kv4_high = scalar.constant HIGH : f32
    %kv4_eight = scalar.constant HALF : i32
    %kv4_key_step0 = scalar.mulf %kv4_key_max, %kv4_factor : f32
    %kv4_key_step16 = scalar.fptrunc %kv4_key_step0 : f32 to f16
    %kv4_key_step = scalar.extf %kv4_key_step16 : f16 to f32
    %kv4_key_divisor = scalar.maxnumf %kv4_key_step, %kv4_tiny : f32
    %kv4_key_ratio = scalar.divf KIN, %kv4_key_divisor : f32
    %kv4_key_floor = scalar.floorf %kv4_key_ratio : f32
    %kv4_key_bounded0 = scalar.maxnumf %kv4_key_floor, %kv4_low : f32
    %kv4_key_bounded = scalar.minnumf %kv4_key_bounded0, %kv4_high : f32
    %kv4_key_level = scalar.fptosi %kv4_key_bounded : f32 to i32
    %kv4_key_code = scalar.addi %kv4_key_level, %kv4_eight : i32
    %kv4_value_step0 = scalar.mulf %kv4_value_max, %kv4_factor : f32
    %kv4_value_step16 = scalar.fptrunc %kv4_value_step0 : f32 to f16
    %kv4_value_step = scalar.extf %kv4_value_step16 : f16 to f32
    %kv4_value_divisor = scalar.maxnumf %kv4_value_step, %kv4_tiny : f32
    %kv4_value_ratio = scalar.divf VIN, %kv4_value_divisor : f32
    %kv4_value_floor = scalar.floorf %kv4_value_ratio : f32
    %kv4_value_bounded0 = scalar.maxnumf %kv4_value_floor, %kv4_low : f32
    %kv4_value_bounded = scalar.minnumf %kv4_value_bounded0, %kv4_high : f32
    %kv4_value_level = scalar.fptosi %kv4_value_bounded : f32 to i32
    %kv4_value_code = scalar.addi %kv4_value_level, %kv4_eight : i32
'''
NEW_RULE = '''    view.store KIN, %kv4_stat_view[%kv4_c0, %lane] : f32, view<2x256xf32>
    view.store VIN, %kv4_stat_view[%kv4_c1, %lane] : f32, view<2x256xf32>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %kv4_block = index.div %lane, %kv4_c32 : index
    %kv4_block_base = index.mul %kv4_block, %kv4_c32 : index
    %kv4_zero = scalar.constant 0.0 : f32
    // the number of largest magnitude in the block, with its sign (ggml: the first one on a tie)
    %kv4_key_amax, %kv4_key_max, %kv4_value_amax, %kv4_value_max = scf.for %kv4_member = [%kv4_c0 to %kv4_c32 step %kv4_c1](%kv4_kam = %kv4_zero : f32, %kv4_km = %kv4_zero : f32, %kv4_vam = %kv4_zero : f32, %kv4_vm = %kv4_zero : f32) -> (f32, f32, f32, f32) {
      %kv4_member_lane0 = index.add %kv4_block_base, %kv4_member : index
      %kv4_member_lane = index.assume %kv4_member_lane0 [range(%kv4_member_lane0, 0, 255)] : index
      %kv4_ka = view.load %kv4_stat_view[%kv4_c0, %kv4_member_lane] : view<2x256xf32> -> f32
      %kv4_va = view.load %kv4_stat_view[%kv4_c1, %kv4_member_lane] : view<2x256xf32> -> f32
      %kv4_kabs = scalar.absf %kv4_ka : f32
      %kv4_vabs = scalar.absf %kv4_va : f32
      %kv4_kgt = scalar.cmpf ogt, %kv4_kabs, %kv4_kam : f32
      %kv4_vgt = scalar.cmpf ogt, %kv4_vabs, %kv4_vam : f32
      %kv4_kam1 = scf.select %kv4_kgt, %kv4_kabs, %kv4_kam : f32
      %kv4_km1 = scf.select %kv4_kgt, %kv4_ka, %kv4_km : f32
      %kv4_vam1 = scf.select %kv4_vgt, %kv4_vabs, %kv4_vam : f32
      %kv4_vm1 = scf.select %kv4_vgt, %kv4_va, %kv4_vm : f32
      scf.yield %kv4_kam1, %kv4_km1, %kv4_vam1, %kv4_vm1 : f32, f32, f32, f32
    }
    %kv4_factor = scalar.constant NEGINV : f32
    %kv4_one = scalar.constant 1.0 : f32
    %kv4_bias = scalar.constant BIAS : f32
    %kv4_top = scalar.constant TOP : i32
    %kv4_zero_i = scalar.constant 0 : i32
    %kv4_key_step0 = scalar.mulf %kv4_key_max, %kv4_factor : f32
    %kv4_key_step16 = scalar.fptrunc %kv4_key_step0 : f32 to f16
    %kv4_key_step = scalar.extf %kv4_key_step16 : f16 to f32
    %kv4_key_dead = scalar.cmpf oeq, %kv4_key_step, %kv4_zero : f32
    %kv4_key_safe = scf.select %kv4_key_dead, %kv4_one, %kv4_key_step : f32
    %kv4_key_inv0 = scalar.divf %kv4_one, %kv4_key_safe : f32
    %kv4_key_inv = scf.select %kv4_key_dead, %kv4_zero, %kv4_key_inv0 : f32
    %kv4_key_ratio = scalar.mulf KIN, %kv4_key_inv : f32
    %kv4_key_shifted = scalar.addf %kv4_key_ratio, %kv4_bias : f32
    %kv4_key_trunc = scalar.fptosi %kv4_key_shifted : f32 to i32
    %kv4_key_capped = scalar.minsi %kv4_key_trunc, %kv4_top : i32
    %kv4_key_code = scalar.maxsi %kv4_key_capped, %kv4_zero_i : i32
    %kv4_value_step0 = scalar.mulf %kv4_value_max, %kv4_factor : f32
    %kv4_value_step16 = scalar.fptrunc %kv4_value_step0 : f32 to f16
    %kv4_value_step = scalar.extf %kv4_value_step16 : f16 to f32
    %kv4_value_dead = scalar.cmpf oeq, %kv4_value_step, %kv4_zero : f32
    %kv4_value_safe = scf.select %kv4_value_dead, %kv4_one, %kv4_value_step : f32
    %kv4_value_inv0 = scalar.divf %kv4_one, %kv4_value_safe : f32
    %kv4_value_inv = scf.select %kv4_value_dead, %kv4_zero, %kv4_value_inv0 : f32
    %kv4_value_ratio = scalar.mulf VIN, %kv4_value_inv : f32
    %kv4_value_shifted = scalar.addf %kv4_value_ratio, %kv4_bias : f32
    %kv4_value_trunc = scalar.fptosi %kv4_value_shifted : f32 to i32
    %kv4_value_capped = scalar.minsi %kv4_value_trunc, %kv4_top : i32
    %kv4_value_code = scalar.maxsi %kv4_value_capped, %kv4_zero_i : i32
'''


def gen_prepare():
    # the per-lane arithmetic shared by both writers: %rotated (K after normalisation and RoPE) and %raw_value (V) exist,
    # %position (index, the token's cache row), %head, %lane, %head_base
    low_store = low_pack = ""
    if P:
        per = 32 // P
        low_store = f"""    %kv4_low_stage = buffer.alloca<workgroup> align(16) %kv4_stat_bytes : buffer
    %kv4_low_view = buffer.view %kv4_low_stage[%c0_offset] : buffer -> view<2x256xi32>
    %kv4_low_mask = scalar.constant {(1 << P) - 1} : i32
    %kv4_low_per = index.constant {per} : index
    %kv4_low_slot = index.rem %lane, %kv4_low_per : index
    %kv4_low_p_index = index.constant {P} : index
    %kv4_low_shift_index = index.mul %kv4_low_slot, %kv4_low_p_index : index
    %kv4_low_shift = index.cast %kv4_low_shift_index : index to i32
    %kv4_key_low0 = scalar.andi %kv4_key_code, %kv4_low_mask : i32
    %kv4_value_low0 = scalar.andi %kv4_value_code, %kv4_low_mask : i32
    %kv4_key_low = scalar.shli %kv4_key_low0, %kv4_low_shift : i32
    %kv4_value_low = scalar.shli %kv4_value_low0, %kv4_low_shift : i32
    view.store %kv4_key_low, %kv4_low_view[%kv4_c0, %lane] : i32, view<2x256xi32>
    view.store %kv4_value_low, %kv4_low_view[%kv4_c1, %lane] : i32, view<2x256xi32>
"""
        low_pack = f"""    %kv4_low_leader = index.cmp eq, %kv4_low_slot, %kv4_c0 : index
    scf.if %kv4_low_leader {{
      %kv4_low_zero = scalar.constant 0 : i32
      %kv4_key_low_word, %kv4_value_low_word = scf.for %kv4_low_part = [%kv4_c0 to %kv4_low_per step %kv4_c1](%kv4_klw = %kv4_low_zero : i32, %kv4_vlw = %kv4_low_zero : i32) -> (i32, i32) {{
        %kv4_low_part_lane0 = index.add %lane, %kv4_low_part : index
        %kv4_low_part_lane = index.assume %kv4_low_part_lane0 [range(%kv4_low_part_lane0, 0, 255)] : index
        %kv4_klb = view.load %kv4_low_view[%kv4_c0, %kv4_low_part_lane] : view<2x256xi32> -> i32
        %kv4_vlb = view.load %kv4_low_view[%kv4_c1, %kv4_low_part_lane] : view<2x256xi32> -> i32
        %kv4_klw1 = scalar.ori %kv4_klw, %kv4_klb : i32
        %kv4_vlw1 = scalar.ori %kv4_vlw, %kv4_vlb : i32
        scf.yield %kv4_klw1, %kv4_vlw1 : i32, i32
      }}
      %kv4_head_low = index.mul %head, %kv4_c256 : index
      %kv4_low_number = index.add %kv4_head_low, %lane : index
      %kv4_low_word0 = index.div %kv4_low_number, %kv4_low_per : index
      %kv4_low_base = index.constant {LOW_BASE} : index
      %kv4_low_word_index = index.add %kv4_low_word0, %kv4_low_base : index
      view.store %kv4_key_low_word, %kv4_key_view[%position, %kv4_low_word_index] : i32, {KEY_TY}
      view.store %kv4_value_low_word, %kv4_value_view[%position, %kv4_low_word_index] : i32, {KEY_TY}
    }}
"""
    def fwht_stages(value, row0, stages, prefix):
        """straight-line Walsh-Hadamard butterflies over the 256 lanes of the workgroup through shared memory (rows row0 / row0 + 1 of
        %kv4_had_view alternate); `stages` = 8: one 256-point transform, 6: four 64-point ones.  Returns (text, name of the result)."""
        t = f"    view.store {value}, %kv4_had_view[%kv4_h{row0}, %lane] : f32, view<4x256xf32>\n    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
        cur = value
        for st in range(stages):
            h = 1 << st; a, b = row0 + st % 2, row0 + (st + 1) % 2; n = f"%{prefix}{st}"
            t += (f"    %{prefix}_h{st} = index.constant {h} : index\n    %{prefix}_q{st} = index.div %lane, %{prefix}_h{st} : index\n    %{prefix}_bit{st} = index.rem %{prefix}_q{st}, %kv4_h2 : index\n"
                  f"    %{prefix}_up{st} = index.add %lane, %{prefix}_h{st} : index\n    %{prefix}_two{st} = index.mul %{prefix}_bit{st}, %{prefix}_h{st} : index\n    %{prefix}_two2{st} = index.mul %{prefix}_two{st}, %kv4_h2 : index\n"
                  f"    %{prefix}_p0{st} = index.sub %{prefix}_up{st}, %{prefix}_two2{st} : index\n    %{prefix}_p{st} = index.assume %{prefix}_p0{st} [range(%{prefix}_p0{st}, 0, 255)] : index\n"
                  f"    %{prefix}_o{st} = view.load %kv4_had_view[%kv4_h{a}, %{prefix}_p{st}] : view<4x256xf32> -> f32\n"
                  f"    %{prefix}_sum{st} = scalar.addf {cur}, %{prefix}_o{st} : f32\n    %{prefix}_dif{st} = scalar.subf %{prefix}_o{st}, {cur} : f32\n"
                  f"    %{prefix}_hi{st} = index.cmp eq, %{prefix}_bit{st}, %kv4_h1 : index\n    {n} = scf.select %{prefix}_hi{st}, %{prefix}_dif{st}, %{prefix}_sum{st} : f32\n")
            cur = n
            if st + 1 < stages: t += f"    view.store {cur}, %kv4_had_view[%kv4_h{b}, %lane] : f32, view<4x256xf32>\n    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
        return t, cur
    rotate = ""; kin, vin = "%rotated", "%raw_value"
    if ROT:
        tk, rk = fwht_stages("%rotated", 0, 8, "kv4_fk"); tv, rv = fwht_stages("%raw_value", 2, 6, "kv4_fv")
        rotate = (f"""    // ---- rotation: K by the orthonormal 256-point Walsh-Hadamard matrix, V by the 64-point one (blocks of 64)
    %kv4_had_bytes = index.constant 4096 : offset
    %kv4_had = buffer.alloca<workgroup> align(16) %kv4_had_bytes : buffer
    %kv4_had_view = buffer.view %kv4_had[%c0_offset] : buffer -> view<4x256xf32>
    %kv4_h0 = index.constant 0 : index
    %kv4_h1 = index.constant 1 : index
    %kv4_h2 = index.constant 2 : index
    %kv4_h3 = index.constant 3 : index
""" + tk + tv + f"""    %kv4_sixteenth = scalar.constant 0.0625 : f32
    %kv4_eighth = scalar.constant 0.125 : f32
    %kv4_kin = scalar.mulf {rk}, %kv4_sixteenth : f32
    %kv4_vin = scalar.mulf {rv}, %kv4_eighth : f32
""")
        kin, vin = "%kv4_kin", "%kv4_vin"
    half = 1 << (BITS - 1)
    if ROT:
        coding = NEW_RULE.replace("KIN", kin).replace("VIN", vin).replace("NEGINV", repr(-1.0 / half)).replace("BIAS", repr(half + 0.5)).replace("TOP", str(2 * half - 1))
    else:
        coding = OLD_RULE.replace("KIN", kin).replace("VIN", vin).replace("FACTOR", repr(STEP_FRACTION / CENTER)).replace("LOW", repr(-float(half))).replace("HIGH", repr(float(half - 1))).replace("HALF", str(half))
    quant = rotate + f"""    // ---- coded records: one F16 step per block of 32 numbers, then 2^B symmetric levels
    %kv4_c0 = index.constant 0 : index
    %kv4_c1 = index.constant 1 : index
    %kv4_c4 = index.constant 4 : index
    %kv4_c8 = index.constant 8 : index
    %kv4_c32 = index.constant 32 : index
    %kv4_c128 = index.constant 128 : index
    %kv4_c256 = index.constant 256 : index
    %kv4_stat_bytes = index.constant 2048 : offset
    %kv4_stat = buffer.alloca<workgroup> align(16) %kv4_stat_bytes : buffer
    %kv4_stat_view = buffer.view %kv4_stat[%c0_offset] : buffer -> view<2x256xf32>
    %kv4_pack = buffer.alloca<workgroup> align(16) %kv4_stat_bytes : buffer
    %kv4_pack_view = buffer.view %kv4_pack[%c0_offset] : buffer -> view<2x256xi32>
{coding}    %kv4_slot = index.rem %lane, %kv4_c8 : index
    %kv4_shift_index = index.mul %kv4_slot, %kv4_c4 : index
    %kv4_shift = index.cast %kv4_shift_index : index to i32
    %kv4_p = scalar.constant {P} : i32
    %kv4_key_high = scalar.shrui %kv4_key_code, %kv4_p : i32
    %kv4_value_high = scalar.shrui %kv4_value_code, %kv4_p : i32
    %kv4_key_bits = scalar.shli %kv4_key_high, %kv4_shift : i32
    %kv4_value_bits = scalar.shli %kv4_value_high, %kv4_shift : i32
    view.store %kv4_key_bits, %kv4_pack_view[%kv4_c0, %lane] : i32, view<2x256xi32>
    view.store %kv4_value_bits, %kv4_pack_view[%kv4_c1, %lane] : i32, view<2x256xi32>
{low_store}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %kv4_key_view = buffer.view %key_cache[%c0_offset] : buffer -> {KEY_TY}
    %kv4_key_steps = buffer.view %key_cache[%c0_offset] : buffer -> {STEP_TY}
    %kv4_value_view = buffer.view %value_cache[%c0_offset] : buffer -> {KEY_TY}
    %kv4_value_steps = buffer.view %value_cache[%c0_offset] : buffer -> {STEP_TY}
    %kv4_word_leader = index.cmp eq, %kv4_slot, %kv4_c0 : index
    scf.if %kv4_word_leader {{
      %kv4_zero_i32 = scalar.constant 0 : i32
      %kv4_key_word, %kv4_value_word = scf.for %kv4_part = [%kv4_c0 to %kv4_c8 step %kv4_c1](%kv4_kw = %kv4_zero_i32 : i32, %kv4_vw = %kv4_zero_i32 : i32) -> (i32, i32) {{
        %kv4_part_lane0 = index.add %lane, %kv4_part : index
        %kv4_part_lane = index.assume %kv4_part_lane0 [range(%kv4_part_lane0, 0, 255)] : index
        %kv4_kb = view.load %kv4_pack_view[%kv4_c0, %kv4_part_lane] : view<2x256xi32> -> i32
        %kv4_vb = view.load %kv4_pack_view[%kv4_c1, %kv4_part_lane] : view<2x256xi32> -> i32
        %kv4_kw1 = scalar.ori %kv4_kw, %kv4_kb : i32
        %kv4_vw1 = scalar.ori %kv4_vw, %kv4_vb : i32
        scf.yield %kv4_kw1, %kv4_vw1 : i32, i32
      }}
      %kv4_head_word = index.mul %head, %kv4_c32 : index
      %kv4_lane_word = index.div %lane, %kv4_c8 : index
      %kv4_word_index = index.add %kv4_head_word, %kv4_lane_word : index
      view.store %kv4_key_word, %kv4_key_view[%position, %kv4_word_index] : i32, {KEY_TY}
      view.store %kv4_value_word, %kv4_value_view[%position, %kv4_word_index] : i32, {KEY_TY}
    }}
{low_pack}    %kv4_block_slot = index.rem %lane, %kv4_c32 : index
    %kv4_block_leader = index.cmp eq, %kv4_block_slot, %kv4_c0 : index
    scf.if %kv4_block_leader {{
      %kv4_head_block = index.mul %head, %kv4_c8 : index
      %kv4_step_index0 = index.add %kv4_head_block, %kv4_block : index
      %kv4_step_base = index.constant {STEP_BASE} : index
      %kv4_step_index = index.add %kv4_step_index0, %kv4_step_base : index
      view.store %kv4_key_step16, %kv4_key_steps[%position, %kv4_step_index] : f16, {STEP_TY}
      view.store %kv4_value_step16, %kv4_value_steps[%position, %kv4_step_index] : f16, {STEP_TY}
    }}
"""
    norm = """    %square = scalar.mulf<reassoc|nnan|ninf|nsz|contract> %raw_key, %raw_key : f32
    %sum = kernel.workgroup.reduce<addf> %square : f32
    %head_size_f32 = scalar.constant 256.0 : f32
    %mean = scalar.divf<nnan|ninf|nsz|arcp> %sum, %head_size_f32 : f32
    %biased_mean = scalar.addf<nnan|ninf|nsz> %mean, %epsilon : f32
    %inverse_rms = scalar.rsqrtf<nnan|ninf|nsz|afn> %biased_mean : f32
    %weight = view.load %weight_view[%lane] : view<256xf32> -> f32
    %normalized0 = scalar.mulf<nnan|ninf|nsz> %raw_key, %inverse_rms : f32
    %normalized = scalar.mulf<nnan|ninf|nsz> %normalized0, %weight : f32
    %scratch_bytes = index.constant 1024 : offset
    %scratch = buffer.alloca<workgroup> align(16) %scratch_bytes : buffer
    %scratch_view = buffer.view %scratch[%c0_offset] : buffer -> view<256xf32>
    view.store %normalized, %scratch_view[%lane] : f32, view<256xf32>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %rotated = template.apply<@qwen38.attention.rope_text_value>(%position_i32, %lane, %scratch) : (i32, index, buffer) -> (f32)
"""
    prefill = f"""// Normalises and rotates every key head of N tokens (AMD's qwen38_attention_kv_prepare_prefill, text positions, cache
// not paged), then publishes K and V as coded records at the tokens' absolute positions.
kernel.def export("manito_kvq_prepare_prefill") @manito_kvq_prepare_prefill(%token_count: index) {{
  %bounded_token_count = index.assume %token_count [range(%token_count, 1, 512)] : index
  %unit = index.constant 1 : index
  %head_count = index.constant 4 : index
  %workgroup_size = index.constant 256 : index
  kernel.launch.config workgroups(%head_count, %bounded_token_count, %unit) workgroup_size(%workgroup_size, %unit, %unit) : index
}} launch(%control: buffer, %epsilon: f32, %key_projection: buffer, %value_projection: buffer, %norm_weight: buffer, %key_cache: buffer, %value_cache: buffer) {{
  %head0 = kernel.workgroup.id<x> : index
  %head = index.assume %head0 [range(%head0, 0, 3)] : index
  %token0 = kernel.workgroup.id<y> : index
  %lane0 = kernel.workitem.id<x> : index
  %lane = index.assume %lane0 [range(%lane0, 0, 255)] : index
  %c0_offset = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cache_capacity = config.get @qwen38.attention.cache_capacity : index
  %control_view = buffer.view %control[%c0_offset] : buffer -> view<2xi32>
  %token_count_i32 = view.load %control_view[%c0] : view<2xi32> -> i32
  %token_count1 = index.cast %token_count_i32 : i32 to index
  %token_count2 = index.assume %token_count1 [range(%token_count1, 1, 512)] : index
  %token_active = index.cmp ult, %token0, %token_count2 : index
  scf.if %token_active {{
    %token = index.assume %token0 [lt(%token0, %token_count2)] : index
    %position_base_i32 = view.load %control_view[%c1] : view<2xi32> -> i32
    %position_base0 = index.cast %position_base_i32 : i32 to index
    %position_base = index.assume %position_base0 [range(%position_base0, 0, 262143)] : index
    %position0 = index.add %position_base, %token : index
    %position = index.assume %position0 [lt(%position0, %cache_capacity)] : index
    %position_i32 = index.cast %position : index to i32
    %key_projection_view = buffer.view %key_projection[%c0_offset] : buffer -> view<[%token_count2]x1024xf32>
    %value_projection_view = buffer.view %value_projection[%c0_offset] : buffer -> view<[%token_count2]x1024xf32>
    %weight_view = buffer.view %norm_weight[%c0_offset] : buffer -> view<256xf32>
    %head_base = index.mul %head, %c256 : index
    %projection_index = index.add %head_base, %lane : index
    %raw_key = view.load %key_projection_view[%token, %projection_index] : view<[%token_count2]x1024xf32> -> f32
    %raw_value = view.load %value_projection_view[%token, %projection_index] : view<[%token_count2]x1024xf32> -> f32
{norm}{quant}  }}
  kernel.return
}}
"""
    decode = f"""// One token (AMD's qwen38_attention_kv_prepare_decode): position from the first control word.
kernel.def export("manito_kvq_prepare_decode") @manito_kvq_prepare_decode() {{
  %unit = index.constant 1 : index
  %head_count = index.constant 4 : index
  %workgroup_size = index.constant 256 : index
  kernel.launch.config workgroups(%head_count, %unit, %unit) workgroup_size(%workgroup_size, %unit, %unit) : index
}} launch(%epsilon: f32, %control: buffer, %key_projection: buffer, %value_projection: buffer, %norm_weight: buffer, %key_cache: buffer, %value_cache: buffer) {{
  %cache_capacity = config.get @qwen38.attention.cache_capacity : index
  %head0 = kernel.workgroup.id<x> : index
  %head = index.assume %head0 [range(%head0, 0, 3)] : index
  %lane0 = kernel.workitem.id<x> : index
  %lane = index.assume %lane0 [range(%lane0, 0, 255)] : index
  %c0_offset = index.constant 0 : offset
  %c256 = index.constant 256 : index
  %always = index.cmp ult, %lane, %c256 : index
  scf.if %always {{
    %key_projection_view = buffer.view %key_projection[%c0_offset] : buffer -> view<1024xf32>
    %value_projection_view = buffer.view %value_projection[%c0_offset] : buffer -> view<1024xf32>
    %weight_view = buffer.view %norm_weight[%c0_offset] : buffer -> view<256xf32>
    %control_view = buffer.view %control[%c0_offset] : buffer -> view<1xi32>
    %head_base = index.mul %head, %c256 : index
    %projection_index = index.add %head_base, %lane : index
    %raw_key = view.load %key_projection_view[%projection_index] : view<1024xf32> -> f32
    %raw_value = view.load %value_projection_view[%projection_index] : view<1024xf32> -> f32
    %position_i32 = view.load %control_view[0] : view<1xi32> -> i32
    %position0 = index.cast %position_i32 : i32 to index
    %position = index.assume %position0 [range(%position0, 0, 262143), lt(%position0, %cache_capacity)] : index
{norm}{quant}  }}
  kernel.return
}}
"""
    return prefill + "\n" + decode


def gen_rot():
    """The two kernels around the attention kernels of the rotated coding (both: one 256-lane workgroup per (row, query head))."""
    def stages(value, n, prefix):
        t = f"  view.store {value}, %had_view[%h0, %lane] : f32, view<2x256xf32>\n  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"; cur = value
        for st in range(n):
            h = 1 << st; a, b = st % 2, (st + 1) % 2; r = f"%{prefix}{st}"
            t += (f"  %{prefix}_h{st} = index.constant {h} : index\n  %{prefix}_q{st} = index.div %lane, %{prefix}_h{st} : index\n  %{prefix}_bit{st} = index.rem %{prefix}_q{st}, %h2 : index\n"
                  f"  %{prefix}_up{st} = index.add %lane, %{prefix}_h{st} : index\n  %{prefix}_two{st} = index.mul %{prefix}_bit{st}, %{prefix}_h{st} : index\n  %{prefix}_two2{st} = index.mul %{prefix}_two{st}, %h2 : index\n"
                  f"  %{prefix}_p0{st} = index.sub %{prefix}_up{st}, %{prefix}_two2{st} : index\n  %{prefix}_p{st} = index.assume %{prefix}_p0{st} [range(%{prefix}_p0{st}, 0, 255)] : index\n"
                  f"  %{prefix}_o{st} = view.load %had_view[%h{a}, %{prefix}_p{st}] : view<2x256xf32> -> f32\n"
                  f"  %{prefix}_sum{st} = scalar.addf {cur}, %{prefix}_o{st} : f32\n  %{prefix}_dif{st} = scalar.subf %{prefix}_o{st}, {cur} : f32\n"
                  f"  %{prefix}_hi{st} = index.cmp eq, %{prefix}_bit{st}, %h1 : index\n  {r} = scf.select %{prefix}_hi{st}, %{prefix}_dif{st}, %{prefix}_sum{st} : f32\n")
            cur = r
            if st + 1 < n: t += f"  view.store {cur}, %had_view[%h{b}, %lane] : f32, view<2x256xf32>\n  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
        return t, cur
    head = """  %c0_offset = index.constant 0 : offset
  %token_count = index.assume %token_count_l [range(%token_count_l, 1, 512)] : index
  %h0 = index.constant 0 : index
  %h1 = index.constant 1 : index
  %h2 = index.constant 2 : index
  %c256 = index.constant 256 : index
  %query_head0 = kernel.workgroup.id<x> : index
  %query_head = index.assume %query_head0 [range(%query_head0, 0, 23)] : index
  %row0 = kernel.workgroup.id<y> : index
  %row = index.assume %row0 [ge(%row0, 0), lt(%row0, %token_count)] : index
  %lane0 = kernel.workitem.id<x> : index
  %lane = index.assume %lane0 [range(%lane0, 0, 255)] : index
  %element0 = index.madd %query_head, %c256, %lane : index
  %element = index.assume %element0 [range(%element0, 0, 6143)] : index
  %had_bytes = index.constant 2048 : offset
  %had = buffer.alloca<workgroup> align(16) %had_bytes : buffer
  %had_view = buffer.view %had[%c0_offset] : buffer -> view<2x256xf32>
"""
    config = """  %bounded = index.assume %token_count [range(%token_count, 1, 512)] : index
  %c1 = index.constant 1 : index
  %c24 = index.constant 24 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c24, %bounded, %c1) workgroup_size(%c256, %c1, %c1) : index
"""
    tq, rq = stages("%q", 8, "fq"); to, ro = stages("%o", 6, "fo")
    return ("""// Rotated coding, before the attention kernels: every query row is rotated like the stored keys (orthonormal 256-point
// Walsh-Hadamard: q . k is unchanged), and the output gate moves to `gate_saved` while `gate` becomes 1 - the attention kernels
// then leave the (still rotated) output ungated, and manito_kvq_post rotates it back before the gate applies.
kernel.def export("manito_kvq_qprep") @manito_kvq_qprep(%token_count: index) {
""" + config + """} launch(%token_count_l: index, %query: buffer, %gate: buffer, %gate_saved: buffer) {
""" + head + """  %query_view = buffer.view %query[%c0_offset] : buffer -> view<[%token_count]x6144xf32>
  %gate_view = buffer.view %gate[%c0_offset] : buffer -> view<[%token_count]x6144xf32>
  %saved_view = buffer.view %gate_saved[%c0_offset] : buffer -> view<[%token_count]x6144xf32>
  %q = view.load %query_view[%row, %element] : view<[%token_count]x6144xf32> -> f32
""" + tq + f"""  %sixteenth = scalar.constant 0.0625 : f32
  %rotated = scalar.mulf {rq}, %sixteenth : f32
  view.store %rotated, %query_view[%row, %element] : f32, view<[%token_count]x6144xf32>
  %g = view.load %gate_view[%row, %element] : view<[%token_count]x6144xf32> -> f32
  %one = scalar.constant 1.0 : f32
  view.store %g, %saved_view[%row, %element] : f32, view<[%token_count]x6144xf32>
  view.store %one, %gate_view[%row, %element] : f32, view<[%token_count]x6144xf32>
  kernel.return
}}

// Rotated coding, after the attention kernels: the output (a weighted sum of rotated values) is rotated back with the 64-point
// Walsh-Hadamard matrix (its own inverse), then the saved gate applies.
kernel.def export("manito_kvq_post") @manito_kvq_post(%token_count: index) {{
""" + config + """} launch(%token_count_l: index, %gate_saved: buffer, %output: buffer) {
""" + head + """  %saved_view = buffer.view %gate_saved[%c0_offset] : buffer -> view<[%token_count]x6144xf32>
  %output_view = buffer.view %output[%c0_offset] : buffer -> view<[%token_count]x6144xf32>
  %o = view.load %output_view[%row, %element] : view<[%token_count]x6144xf32> -> f32
""" + to + f"""  %eighth = scalar.constant 0.125 : f32
  %back = scalar.mulf {ro}, %eighth : f32
  %g = view.load %saved_view[%row, %element] : view<[%token_count]x6144xf32> -> f32
  %gated = scalar.mulf %back, %g : f32
  view.store %gated, %output_view[%row, %element] : f32, view<[%token_count]x6144xf32>
  kernel.return
}}
""")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bits", type=int, default=6, choices=[4, 5, 6, 8]); ap.add_argument("--rot", action="store_true", help="the rotated coding (see ROT above) -> kernels/kvq<bits>r.loom")
    ap.add_argument("--wide", action="store_true", help="4 bits only: the attention kernels read a quarter record (64 numbers) per load instead of 8 numbers (see wide_load) -> file name + 'w'")
    ap.add_argument("--pre2", action="store_true", help="the prompt attention kernel serves two query heads per staged K/V tile (see prefill_two) -> file name + '2'")
    ap.add_argument("--quad", action="store_true", help="with --pair --wide: four window rows per cache traversal (see quad_rows) -> file name + 'q'")
    ap.add_argument("--pair", action="store_true", help="the generation kernel serves two window rows per cache traversal (see pair_rows) -> file name + 'p'")
    a = ap.parse_args()
    setup(a.bits, a.rot, a.pair, a.wide, a.quad, a.pre2)
    s = open(os.path.join(SRC, "attention_decode_split.loom")).read()
    decls = "\n\n".join(l for l in s.split("\n") if l.startswith(("template.decl @qwen38.attention.softmax_tile", "template.decl @tensor.matrix.f16_16x16x16.operand_elements", "template.decl @tensor.matrix.f16_16x16.accumulate_f32",
                                                                   "config.decl @qwen38.attention.cache_capacity", "config.decl @qwen38.attention.decode_split_count")))
    assert decls.count("\n\n") == 4, decls
    text = (f"// GENERATED by kernels/gen_kvq.py --bits {BITS} - do not edit.\n// Contains AMD hrx-loom-library attention code (MIT, Copyright (c) 2026 AMD ROCm Software): see THIRD_PARTY_NOTICES.md.\n// {BITS}-bit key/value cache ({RECORD_BYTES} bytes per token and cache instead of 2,048): writers and the two attention kernels that read it\n// (record layout: see the generator).\n\n"
            + decls + "\n\ntemplate.decl @qwen38.attention.rope_text_value(%position: i32, %lane0: index, %normalized_head: buffer) -> (f32)\n\n"
            + (softmax16() + "\n" if QUAD or PRE2 else "") + gen_prepare() + "\n" + gen_decode_split() + "\n" + (prefill_two(gen_prefill()) if PRE2 else gen_prefill()) + (gen_rot() if ROT else ""))
    out = os.path.join(ROOT, f"kernels/kvq{BITS}{'r' if ROT else ''}{'p' if PAIR else ''}{'w' if WIDE else ''}{'q' if QUAD else ''}{'2' if PRE2 else ''}.loom"); open(out, "w").write(text)
    print(f"wrote {out}: {len(text.splitlines())} lines; record {RECORD_BYTES} bytes per token and cache (F16: 2048)")


if __name__ == "__main__":
    main()
