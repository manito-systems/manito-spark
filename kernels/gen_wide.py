#!/usr/bin/env python3
"""Generate the WIDE linear kernels: 16 activation rows (tokens) x one weight matrix through native 16x16x16 F16
matrix instructions, for prompt processing in wide passes.

Structure follows hrx-loom-library motif/linear/ggml/q5_k_f16_small.loom (one workgroup = 64 output channels,
four subgroups of 16 channels; per 32-wide K group the weights are decoded once into workgroup-local memory as
F16 and the activations are staged as F16; products accumulate in F32 across all of K), with OUR weight formats:
the per-format group loaders of kernels/format/*.loom decode the raw GGUF rows, so no weight is re-quantized.
value = scale * code - offset is rounded to F16 (11-bit mantissa), activations F32 -> F16.
This is NOT bit-compatible with the integer-dot kernels (those use Q8 activations): prefill only.

  kernels/wide/<fmt>_f16_wide.loom:  @manito_linear_<fmt>_f16_wide{R}[input_size, output_size](..., %input, %weight, %output[, %table])
  input: 16 x K F32 rows, output: 16 x N F32 rows, N a multiple of 64, K a multiple of 256.
Run: python3 -I kernels/gen_wide.py
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ABLATE = [x for x in os.environ.get("WIDE_ABLATE", "").split(",") if x]
assert all(x in ("nodecode", "nomma") for x in ABLATE), ABLATE
OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else f"{HERE}/wide"
assert not ABLATE or OUT != f"{HERE}/wide", "ablated kernels go to their own folder (--out)"
TILE256 = tuple(int(v) for v in os.environ.get("WIDE_TILE", "256x32").split("x"))     # experiments: shape of the 256-row kernel of the main formats, channels x positions per step (tile_kernel_b)
assert TILE256 == (256, 32) or OUT != f"{HERE}/wide", "another tile shape goes to its own folder (--out)"
MAIN = {"iq4_xs": 136, "iq3_s": 110, "iq3_xxs": 98}                      # block bytes per 256 weights; table-buffer chunk loaders
GENERIC = {"q4_k": 144, "q6_k": 210, "q2_k": 84, "iq2_xxs": 66, "iq2_xs": 74, "iq2_s": 82, "iq1_m": 56}


def kernel(n, block_bytes, main, R=16):
    S = R // 4                      # subgroups: four 16-channel columns x R/16 token rows
    table_param = ", %table: buffer" if main else ""
    if main:
        decl = f"func.decl @ggml_{n}_load_chunk16_tb(%weight: buffer, %row_origin: offset, %block: index, %group_value: index, %half_value: index, %table: buffer) -> (vector<16xi8>, f32)"
        decode = f"""      // work items 0..127 decode one 16-value chunk each: row = workitem mod 64, half = workitem / 64
      %c128 = index.constant 128 : index
      %decodes = index.cmp ult, %workitem, %c128 : index
      scf.if %decodes {{
        %row0 = index.rem %workitem, %c64 : index
        %row = index.assume %row0 [range(%row0, 0, 63)] : index
        %half0 = index.div %workitem, %c64 : index
        %half = index.assume %half0 [range(%half0, 0, 1)] : index
        %channel0 = index.add %channel_base, %row : index
        %channel = index.assume %channel0 [lt(%channel0, %output_size)] : index
        %row_origin = index.scale %channel, %row_bytes : index, offset -> offset
        %codes, %scale = func.call @ggml_{n}_load_chunk16_tb(%weight_noalias, %row_origin, %block, %group, %half, %table) : (buffer, offset, index, index, index, buffer) -> (vector<16xi8>, f32)
        %code_values = vector.sitofp %codes : vector<16xi8> to vector<16xf32>
        %scales = vector.splat %scale : vector<16xf32>
        %coefficients = vector.mulf %code_values, %scales : vector<16xf32>
        %decoded = vector.fptrunc %coefficients : vector<16xf32> to vector<16xf16>
        %stage_k = index.mul %half, %c16 : index
        vector.store %decoded, %weight_stage_view[%row, %stage_k] : vector<16xf16>, view<64x40xf16>
      }}
"""
    else:
        decl = f"func.decl @ggml_{n}_load_group32o(%weight: buffer, %row_origin: offset, %block: index, %group_value: index) -> (vector<32xi8>, f32, f32, f32, f32)"
        decode = f"""      // workitems 0..63 decode one 32-value group each (value = scale * code - offset per 16-value half)
      %decodes = index.cmp ult, %workitem, %c64 : index
      scf.if %decodes {{
        %row = index.assume %workitem [range(%workitem, 0, 63)] : index
        %channel0 = index.add %channel_base, %row : index
        %channel = index.assume %channel0 [lt(%channel0, %output_size)] : index
        %row_origin = index.scale %channel, %row_bytes : index, offset -> offset
        %codes, %scale_lo, %scale_hi, %offset_lo, %offset_hi = func.call @ggml_{n}_load_group32o(%weight_noalias, %row_origin, %block, %group) : (buffer, offset, index, index) -> (vector<32xi8>, f32, f32, f32, f32)
        %codes_lo = vector.slice %codes[0] : vector<32xi8> -> vector<16xi8>
        %codes_hi = vector.slice %codes[16] : vector<32xi8> -> vector<16xi8>
        %values_lo = vector.sitofp %codes_lo : vector<16xi8> to vector<16xf32>
        %values_hi = vector.sitofp %codes_hi : vector<16xi8> to vector<16xf32>
        %scales_lo = vector.splat %scale_lo : vector<16xf32>
        %scales_hi = vector.splat %scale_hi : vector<16xf32>
        %offsets_lo = vector.splat %offset_lo : vector<16xf32>
        %offsets_hi = vector.splat %offset_hi : vector<16xf32>
        %scaled_lo = vector.mulf %values_lo, %scales_lo : vector<16xf32>
        %scaled_hi = vector.mulf %values_hi, %scales_hi : vector<16xf32>
        %centered_lo = vector.subf %scaled_lo, %offsets_lo : vector<16xf32>
        %centered_hi = vector.subf %scaled_hi, %offsets_hi : vector<16xf32>
        %decoded_lo = vector.fptrunc %centered_lo : vector<16xf32> to vector<16xf16>
        %decoded_hi = vector.fptrunc %centered_hi : vector<16xf32> to vector<16xf16>
        vector.store %decoded_lo, %weight_stage_view[%row, %c0] : vector<16xf16>, view<64x40xf16>
        vector.store %decoded_hi, %weight_stage_view[%row, %c16] : vector<16xf16>, view<64x40xf16>
      }}
"""
    return f"""// GENERATED by kernels/gen_wide.py - edit the generator.
// {n.upper()} weights x {R} F32 activation rows through F16 16x16x16 matrix instructions (see kernels/gen_wide.py).

{decl}

kernel.def export("manito_linear_{n}_f16_wide{R}") @manito_linear_{n}_f16_wide{R}(%input_size: index, %output_size: index) {{
  %outputs = index.assume %output_size [range(%output_size, 64, 32768), multiple_of(%output_size, 64)] : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c64 = index.constant 64 : index
  %subgroup_size = target.subgroup.size : index
  %subgroups = index.constant {S} : index
  %threads = index.mul %subgroups, %subgroup_size : index
  %groups = index.div %outputs, %c64 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%threads, %c1, %c1) : index
}} launch(%input_size_l: index, %output_size_l: index, %input: buffer, %weight: buffer, %output: buffer{table_param}) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %c40 = index.constant 40 : index
  %c64 = index.constant 64 : index
  %c256 = index.constant 256 : index
  %c0_offset = index.constant 0 : offset
  %m = index.constant 16 : index
  %n = index.constant 16 : index
  %k = index.constant 16 : index
  %subgroup_size = target.subgroup.size : index
  %operand_elements = index.div %c256, %subgroup_size : index
  %subgroups = index.constant {S} : index
  %rows = index.constant {R} : index
  %workgroup_size = index.mul %subgroups, %subgroup_size : index
  %input_size = index.assume %input_size_l [range(%input_size_l, 256, 32768), multiple_of(%input_size_l, 256)] : index
  %output_size = index.assume %output_size_l [range(%output_size_l, 64, 32768), multiple_of(%output_size_l, 64)] : index
  %last_input_pair_start = index.sub %input_size, %c1 : index
  %c3 = index.constant 3 : index
  %last_channel_packet_start = index.sub %output_size, %c3 : index
  %block_count = index.div %input_size, %c256 : index
  %block_bytes = index.constant {block_bytes} : offset
  %row_bytes = index.scale %block_count, %block_bytes : index, offset -> offset
  %tile = kernel.workgroup.id<x> : index
  %workitem0 = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem0 [ge(%workitem0, 0), lt(%workitem0, %workgroup_size)] : index
  %subgroup0 = kernel.subgroup.id : index
  %subgroup = index.assume %subgroup0 [range(%subgroup0, 0, {S - 1})] : index
  %subgroup_column = index.rem %subgroup, %c4 : index
  %subgroup_row = index.div %subgroup, %c4 : index
  %subgroup_token_base = index.mul %subgroup_row, %c16 : index
  %lane = kernel.subgroup.lane.id : index
  %channel_base = index.mul %tile, %c64 : index
  %subgroup_channel_add = index.mul %subgroup_column, %c16 : index
  %subgroup_channel_base = index.add %channel_base, %subgroup_channel_add : index
  %input_noalias, %weight_noalias, %output_noalias = buffer.assume.noalias %input, %weight, %output : buffer, buffer, buffer
  %input_view = buffer.view %input_noalias[%c0_offset] : buffer -> view<{R}x[%input_size]xf32>
  %output_view = buffer.view %output_noalias[%c0_offset] : buffer -> view<{R}x[%output_size]xf32>
  %weight_stage_bytes = index.constant 5120 : offset
  %activation_stage_bytes = index.constant {R * 80} : offset
  %result_stage_bytes = index.constant {S * 1024} : offset
  %subgroup_result_bytes = index.constant 1024 : offset
  %weight_stage = buffer.alloca<workgroup> align(16) %weight_stage_bytes : buffer
  %activation_stage = buffer.alloca<workgroup> align(16) %activation_stage_bytes : buffer
  %result_stage = buffer.alloca<workgroup> align(16) %result_stage_bytes : buffer
  %weight_stage_view = buffer.view %weight_stage[%c0_offset] : buffer -> view<64x40xf16>
  %activation_stage_view = buffer.view %activation_stage[%c0_offset] : buffer -> view<{R}x40xf16>
  %weight_fragment_layout = encoding.layout.strided [1, %c40] : encoding<layout>
  %weight_fragment_view = buffer.view %weight_stage[%c0_offset] : buffer -> view<32x64xf16, %weight_fragment_layout>
  %activation_fragment_layout = encoding.layout.strided [%c40, 1] : encoding<layout>
  %activation_fragment_view = buffer.view %activation_stage[%c0_offset] : buffer -> view<{R}x32xf16, %activation_fragment_layout>
  %subgroup_result_offset = index.scale %subgroup, %subgroup_result_bytes : index, offset -> offset
  %result_view = buffer.view %result_stage[%subgroup_result_offset] : buffer -> view<16x16xf32>
  %zero_accumulator = vector.splatf 0.0 : vector<[%operand_elements]xf32>
  %init = vector.fragment<init> %zero_accumulator shape [%m, %n] : vector<[%operand_elements]xf32>
  %activation_pair0 = index.rem %workitem, %c16 : index
  %activation_pair = index.assume %activation_pair0 [range(%activation_pair0, 0, 15)] : index
  %activation_k = index.mul %activation_pair, %c2 : index
  %activation_row_base = index.div %workitem, %c16 : index
  %activation_row_stride = index.div %workgroup_size, %c16 : index
  %result = scf.for %block = [%c0 to %block_count step %c1](%block_acc = %init : vector<[%operand_elements]xf32>) -> (vector<[%operand_elements]xf32>) {{
    %block_result = scf.for %group = [%c0 to %c8 step %c1](%acc = %block_acc : vector<[%operand_elements]xf32>) -> (vector<[%operand_elements]xf32>) unroll {{
      %block_k_base = index.mul %block, %c256 : index
      %group_k_add = index.mul %group, %c32 : index
      %k_origin = index.add %block_k_base, %group_k_add : index
{decode}      scf.for %activation_row_offset = [%c0 to %rows step %activation_row_stride] unroll {{
        %activation_row0 = index.add %activation_row_base, %activation_row_offset : index
        %activation_row = index.assume %activation_row0 [range(%activation_row0, 0, {R - 1})] : index
        %input_k0 = index.add %k_origin, %activation_k : index
        %input_k = index.assume %input_k0 [range(%input_k0, 0, 32766), multiple_of(%input_k0, 2), lt(%input_k0, %last_input_pair_start)] : index
        %loaded = vector.load %input_view[%activation_row, %input_k] : view<{R}x[%input_size]xf32> -> vector<2xf32>
        %activation_values = vector.fptrunc %loaded : vector<2xf32> to vector<2xf16>
        vector.store %activation_values, %activation_stage_view[%activation_row, %activation_k] : vector<2xf16>, view<{R}x40xf16>
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %next = scf.for %matrix_offset = [%c0 to %c32 step %k](%matrix_acc = %acc : vector<[%operand_elements]xf32>) -> (vector<[%operand_elements]xf32>) unroll {{
        %lhs = vector.fragment.load<lhs> %activation_fragment_view[%subgroup_token_base, %matrix_offset] shape [%m, %k] : view<{R}x32xf16, %activation_fragment_layout> -> vector<[%operand_elements]xf16>
        %rhs = vector.fragment.load<rhs> %weight_fragment_view[%matrix_offset, %subgroup_channel_add] shape [%k, %n] : view<32x64xf16, %weight_fragment_layout> -> vector<[%operand_elements]xf16>
        %product = vector.mma %lhs, %rhs, %matrix_acc : vector<[%operand_elements]xf16>, vector<[%operand_elements]xf16>, vector<[%operand_elements]xf32>
        scf.yield %product : vector<[%operand_elements]xf32>
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      scf.yield %next : vector<[%operand_elements]xf32>
    }}
    scf.yield %block_result : vector<[%operand_elements]xf32>
  }}
  vector.fragment.store<result> %result, %result_view[%c0, %c0] shape [%m, %n] : vector<[%operand_elements]xf32>, view<16x16xf32>
  kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)
  // publish 16 tokens x 16 channels of this subgroup (token rows subgroup_token_base ..): 64 packets of four channels
  scf.for %publish = [%lane to %c64 step %subgroup_size] unroll {{
    %result_row0 = index.div %publish, %c4 : index
    %result_row = index.assume %result_row0 [range(%result_row0, 0, 15)] : index
    %token0 = index.add %subgroup_token_base, %result_row : index
    %token = index.assume %token0 [range(%token0, 0, {R - 1})] : index
    %packet = index.rem %publish, %c4 : index
    %column = index.mul %packet, %c4 : index
    %out_channel0 = index.add %subgroup_channel_base, %column : index
    %out_channel = index.assume %out_channel0 [range(%out_channel0, 0, 32764), multiple_of(%out_channel0, 4), lt(%out_channel0, %last_channel_packet_start)] : index
    %values = vector.load %result_view[%result_row, %column] : view<16x16xf32> -> vector<4xf32>
    vector.store %values, %output_view[%token, %out_channel] : vector<4xf32>, view<{R}x[%output_size]xf32>
  }}
  kernel.return
}}
"""


def tile_kernel(n, block_bytes, main, R):
    """Second structure: one workgroup = 256 output channels and all R token rows; 8 subgroups of 32 work items.
    Activations are read as F16 fragments straight from a pre-converted global buffer (no per-tile staging), all
    work items decode weights, and each subgroup carries R/8 result fragments (16 tokens x 16 channels each)."""
    TB = R // 16                    # token blocks of 16 rows
    S = 8 if R <= 32 else 16        # subgroups of 32 work items
    CW = 16 * TB // S               # channel columns (of 16 channels) per subgroup: S subgroups x CW = 16 columns x TB
    W = S * 32                      # work items per workgroup
    table_param = ", %table: buffer" if main else ""
    if main:
        decode = f"""      scf.for %decode_round = [%c0 to %c512 step %workgroup_size] unroll {{
        %task = index.add %workitem, %decode_round : index
        %row0 = index.rem %task, %c256 : index
        %row = index.assume %row0 [range(%row0, 0, 255)] : index
        %half0 = index.div %task, %c256 : index
        %half = index.assume %half0 [range(%half0, 0, 1)] : index
        %channel0 = index.add %channel_base, %row : index
        %channel = index.assume %channel0 [lt(%channel0, %output_size)] : index
        %row_origin = index.scale %channel, %row_bytes : index, offset -> offset
        %codes, %scale = func.call @ggml_{n}_load_chunk16_tb(%weight_noalias, %row_origin, %block, %group, %half, %table) : (buffer, offset, index, index, index, buffer) -> (vector<16xi8>, f32)
        %code_values = vector.sitofp %codes : vector<16xi8> to vector<16xf32>
        %scales = vector.splat %scale : vector<16xf32>
        %coefficients = vector.mulf %code_values, %scales : vector<16xf32>
        %decoded = vector.fptrunc %coefficients : vector<16xf32> to vector<16xf16>
        %stage_k = index.mul %half, %c16 : index
        vector.store %decoded, %weight_stage_view[%row, %stage_k] : vector<16xf16>, view<256x40xf16>
      }}
"""
    else:
        decode = f"""      %decodes = index.cmp ult, %workitem, %c256 : index
      scf.if %decodes {{
      %row = index.assume %workitem [range(%workitem, 0, 255)] : index
      %channel0 = index.add %channel_base, %row : index
      %channel = index.assume %channel0 [lt(%channel0, %output_size)] : index
      %row_origin = index.scale %channel, %row_bytes : index, offset -> offset
      %codes, %scale_lo, %scale_hi, %offset_lo, %offset_hi = func.call @ggml_{n}_load_group32o(%weight_noalias, %row_origin, %block, %group) : (buffer, offset, index, index) -> (vector<32xi8>, f32, f32, f32, f32)
      %codes_lo = vector.slice %codes[0] : vector<32xi8> -> vector<16xi8>
      %codes_hi = vector.slice %codes[16] : vector<32xi8> -> vector<16xi8>
      %values_lo = vector.sitofp %codes_lo : vector<16xi8> to vector<16xf32>
      %values_hi = vector.sitofp %codes_hi : vector<16xi8> to vector<16xf32>
      %scales_lo = vector.splat %scale_lo : vector<16xf32>
      %scales_hi = vector.splat %scale_hi : vector<16xf32>
      %offsets_lo = vector.splat %offset_lo : vector<16xf32>
      %offsets_hi = vector.splat %offset_hi : vector<16xf32>
      %scaled_lo = vector.mulf %values_lo, %scales_lo : vector<16xf32>
      %scaled_hi = vector.mulf %values_hi, %scales_hi : vector<16xf32>
      %centered_lo = vector.subf %scaled_lo, %offsets_lo : vector<16xf32>
      %centered_hi = vector.subf %scaled_hi, %offsets_hi : vector<16xf32>
      %decoded_lo = vector.fptrunc %centered_lo : vector<16xf32> to vector<16xf16>
      %decoded_hi = vector.fptrunc %centered_hi : vector<16xf32> to vector<16xf16>
      vector.store %decoded_lo, %weight_stage_view[%row, %c0] : vector<16xf16>, view<256x40xf16>
      vector.store %decoded_hi, %weight_stage_view[%row, %c16] : vector<16xf16>, view<256x40xf16>
      }}
"""
    # TIMING EXPERIMENTS ONLY (WIDE_ABLATE=nodecode|nomma, with --out <dir>): wrong results on purpose, to split one
    # prompt pass into "decode the weights" and "multiply".  nodecode = no weight reads and no decoding (zeros are
    # staged), nomma = no activation reads and no matrix products.  The kernels in kernels/wide/ are never ablated.
    if "nodecode" in ABLATE:
        decode = decode.replace("vector.store %decoded, %weight_stage_view[%row, %stage_k]", "vector.store %ablate_zero16, %weight_stage_view[%row, %stage_k]")
        decode = decode.replace("vector.store %decoded_lo, %weight_stage_view", "vector.store %ablate_zero16, %weight_stage_view").replace("vector.store %decoded_hi, %weight_stage_view", "vector.store %ablate_zero16, %weight_stage_view")
        assert decode.count("%ablate_zero16") in (1, 2)
    A = "vector<[%operand_elements]xf32>"
    accs = range(CW)
    carried = ", ".join(f"%b{j} = %init{j} : {A}" for j in accs); carried2 = ", ".join(f"%a{j} = %b{j} : {A}" for j in accs); carried3 = ", ".join(f"%m{j} = %a{j} : {A}" for j in accs)
    types = ", ".join([A] * CW)
    inits = "".join(f"  %init{j} = vector.fragment<init> %zero_accumulator shape [%m, %n] : {A}\n" for j in accs)
    columns = "".join(f"  %column{j} = index.constant {j * 16} : index\n  %channel_add{j} = index.add %subgroup_channel_add, %column{j} : index\n" for j in accs)
    mmas = "".join(f"""        %rhs{j} = vector.fragment.load<rhs> %weight_fragment_view[%matrix_offset, %channel_add{j}] shape [%k, %n] : view<32x256xf16, %weight_fragment_layout> -> vector<[%operand_elements]xf16>
        %p{j} = vector.mma %lhs, %rhs{j}, %m{j} : vector<[%operand_elements]xf16>, vector<[%operand_elements]xf16>, {A}
""" for j in accs)
    publish = ""
    for j in accs:
        publish += f"""  vector.fragment.store<result> %r{j}, %result_view[%c0, %c0] shape [%m, %n] : {A}, view<16x16xf32>
  kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)
  scf.for %publish{j} = [%lane to %c64 step %subgroup_size] unroll {{
    %result_row0 = index.div %publish{j}, %c4 : index
    %result_row = index.assume %result_row0 [range(%result_row0, 0, 15)] : index
    %token0 = index.add %subgroup_token_base, %result_row : index
    %token = index.assume %token0 [range(%token0, 0, {R - 1})] : index
    %packet = index.rem %publish{j}, %c4 : index
    %column = index.mul %packet, %c4 : index
    %out_base = index.add %channel_base, %channel_add{j} : index
    %out_channel0 = index.add %out_base, %column : index
    %out_channel = index.assume %out_channel0 [range(%out_channel0, 0, 32764), multiple_of(%out_channel0, 4), lt(%out_channel0, %last_channel_packet_start)] : index
    %values = vector.load %result_view[%result_row, %column] : view<16x16xf32> -> vector<4xf32>
    vector.store %values, %output_view[%token, %out_channel] : vector<4xf32>, view<{R}x[%output_size]xf32>
  }}
  kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)
"""
    res = ", ".join(f"%r{j}" for j in accs); blk = ", ".join(f"%g{j}" for j in accs); nxt = ", ".join(f"%x{j}" for j in accs); prod = ", ".join(f"%p{j}" for j in accs)
    if "nomma" in ABLATE: prod = ", ".join(f"%m{j}" for j in accs)
    return f"""
// ---- {R} rows, 256 channels per workgroup, activations as F16 fragments from global memory.
kernel.def export("manito_linear_{n}_f16_tile{R}") @manito_linear_{n}_f16_tile{R}(%input_size: index, %output_size: index) {{
  %outputs = index.assume %output_size [range(%output_size, 256, 32768), multiple_of(%output_size, 256)] : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c256 = index.constant 256 : index
  %subgroup_size = target.subgroup.size : index
  %subgroup_count = index.constant {S} : index
  %threads = index.mul %subgroup_count, %subgroup_size : index
  %groups = index.div %outputs, %c256 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%threads, %c1, %c1) : index
}} launch(%input_size_l: index, %output_size_l: index, %input_f16: buffer, %weight: buffer, %output: buffer{table_param}) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %c40 = index.constant 40 : index
  %c64 = index.constant 64 : index
  %c256 = index.constant 256 : index
  %c512 = index.constant 512 : index
  %c0_offset = index.constant 0 : offset
  %m = index.constant 16 : index
  %n = index.constant 16 : index
  %k = index.constant 16 : index
  %subgroup_size = target.subgroup.size : index
  %operand_elements = index.div %c256, %subgroup_size : index
  %subgroup_count = index.constant {S} : index
  %workgroup_size = index.mul %subgroup_count, %subgroup_size : index
  %input_size = index.assume %input_size_l [range(%input_size_l, 256, 32768), multiple_of(%input_size_l, 256)] : index
  %output_size = index.assume %output_size_l [range(%output_size_l, 256, 32768), multiple_of(%output_size_l, 256)] : index
  %last_channel_packet_start = index.sub %output_size, %c3 : index
  %last_k_fragment_start = index.sub %input_size, %c16 : index
  %block_count = index.div %input_size, %c256 : index
  %block_bytes = index.constant {block_bytes} : offset
  %row_bytes = index.scale %block_count, %block_bytes : index, offset -> offset
  %tile = kernel.workgroup.id<x> : index
  %workitem0 = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem0 [range(%workitem0, 0, {W - 1})] : index
  %subgroup0 = kernel.subgroup.id : index
  %subgroup = index.assume %subgroup0 [range(%subgroup0, 0, {S - 1})] : index
  %lane = kernel.subgroup.lane.id : index
  %channel_base = index.mul %tile, %c256 : index
  %token_blocks = index.constant {TB} : index
  %columns_per_subgroup = index.constant {CW * 16} : index
  %token_block = index.rem %subgroup, %token_blocks : index
  %column_group = index.div %subgroup, %token_blocks : index
  %subgroup_token_base = index.mul %token_block, %c16 : index
  %subgroup_channel_add = index.mul %column_group, %columns_per_subgroup : index
{columns}  %input_noalias, %weight_noalias, %output_noalias = buffer.assume.noalias %input_f16, %weight, %output : buffer, buffer, buffer
  %activation_view = buffer.view %input_noalias[%c0_offset] : buffer -> view<{R}x[%input_size]xf16>
  %output_view = buffer.view %output_noalias[%c0_offset] : buffer -> view<{R}x[%output_size]xf32>
  %weight_stage_bytes = index.constant 20480 : offset
  %result_stage_bytes = index.constant {S * 1024} : offset
  %subgroup_result_bytes = index.constant 1024 : offset
  %weight_stage = buffer.alloca<workgroup> align(16) %weight_stage_bytes : buffer
  %result_stage = buffer.alloca<workgroup> align(16) %result_stage_bytes : buffer
  %weight_stage_view = buffer.view %weight_stage[%c0_offset] : buffer -> view<256x40xf16>
  %weight_fragment_layout = encoding.layout.strided [1, %c40] : encoding<layout>
  %weight_fragment_view = buffer.view %weight_stage[%c0_offset] : buffer -> view<32x256xf16, %weight_fragment_layout>
  %subgroup_result_offset = index.scale %subgroup, %subgroup_result_bytes : index, offset -> offset
  %result_view = buffer.view %result_stage[%subgroup_result_offset] : buffer -> view<16x16xf32>
  %zero_accumulator = vector.splatf 0.0 : {A}
{"  %ablate_zero16 = vector.splatf 0.0 : vector<16xf16>" + chr(10) if "nodecode" in ABLATE else ""}{inits}  {res} = scf.for %block = [%c0 to %block_count step %c1]({carried}) -> ({types}) {{
    {blk} = scf.for %group = [%c0 to %c8 step %c1]({carried2}) -> ({types}) unroll {{
      %block_k_base = index.mul %block, %c256 : index
      %group_k_add = index.mul %group, %c32 : index
      %k_origin = index.add %block_k_base, %group_k_add : index
{decode}      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      {nxt} = scf.for %matrix_offset = [%c0 to %c32 step %k]({carried3}) -> ({types}) unroll {{
        %k_position0 = index.add %k_origin, %matrix_offset : index
        %k_position = index.assume %k_position0 [range(%k_position0, 0, 32752), multiple_of(%k_position0, 16), le(%k_position0, %last_k_fragment_start)] : index
        %lhs = vector.fragment.load<lhs> %activation_view[%subgroup_token_base, %k_position] shape [%m, %k] : view<{R}x[%input_size]xf16> -> vector<[%operand_elements]xf16>
{mmas}        scf.yield {prod} : {types}
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      scf.yield {nxt} : {types}
    }}
    scf.yield {blk} : {types}
  }}
{publish}  kernel.return
}}
"""


def tile_kernel_b(n, block_bytes, main, R, CH, KG):
    """Second structure: one workgroup = 256 output channels and all R token rows; 8 subgroups of 32 work items.
    Activations are read as F16 fragments straight from a pre-converted global buffer (no per-tile staging), all
    work items decode weights, and each subgroup carries R/8 result fragments (16 tokens x 16 channels each)."""
    TB = R // 16                    # token blocks of 16 rows
    S = 8 if R <= 32 else 16        # subgroups of 32 work items
    CW = (CH // 16) * TB // S       # channel columns (of 16 channels) per subgroup: S subgroups x CW = CH/16 columns x TB
    # CH output channels per workgroup, KG input positions per decoded group (default 256 x 32).  256 rows with 256
    # channels need 16 result fragments per subgroup; 128 channels x 64 positions (WIDE_TILE=128x64) keeps 8 and
    # decodes the same 8,192 weights per step.
    assert CH * KG == 8192 and 256 % KG == 0 and (CH // 16) * TB % S == 0, (CH, KG)
    SUB = 512 // CH                 # 16-value chunks per channel and step (main formats)
    GPB = 256 // KG                 # decoded groups per 256-value weight block
    W = S * 32                      # work items per workgroup
    table_param = ", %table: buffer" if main else ""
    if main:
        decode = f"""      scf.for %decode_round = [%c0 to %c512 step %workgroup_size] unroll {{
        %task = index.add %workitem, %decode_round : index
        %row0 = index.rem %task, %tile_channels : index
        %row = index.assume %row0 [range(%row0, 0, {CH - 1})] : index
        %sub0 = index.div %task, %tile_channels : index
        %sub = index.assume %sub0 [range(%sub0, 0, {SUB - 1})] : index
{"        %half = index.assume %sub [range(%sub, 0, 1)] : index" if KG == 32 else "        %half0 = index.rem %sub, %c2 : index" + chr(10) + "        %half = index.assume %half0 [range(%half0, 0, 1)] : index" + chr(10) + "        %sub_group = index.div %sub, %c2 : index" + chr(10) + "        %group32_0 = index.madd %group, %groups32_per_step, %sub_group : index" + chr(10) + "        %group32 = index.assume %group32_0 [range(%group32_0, 0, 7)] : index"}
        %channel0 = index.add %channel_base, %row : index
        %channel = index.assume %channel0 [lt(%channel0, %output_size)] : index
        %row_origin = index.scale %channel, %row_bytes : index, offset -> offset
        %codes, %scale = func.call @ggml_{n}_load_chunk16_tb(%weight_noalias, %row_origin, %block, {"%group" if KG == 32 else "%group32"}, %half, %table) : (buffer, offset, index, index, index, buffer) -> (vector<16xi8>, f32)
        %code_values = vector.sitofp %codes : vector<16xi8> to vector<16xf32>
        %scales = vector.splat %scale : vector<16xf32>
        %coefficients = vector.mulf %code_values, %scales : vector<16xf32>
        %decoded = vector.fptrunc %coefficients : vector<16xf32> to vector<16xf16>
        %stage_k = index.mul %{"half" if KG == 32 else "sub"}, %c16 : index
        vector.store %decoded, %weight_stage_view[%row, %stage_k] : vector<16xf16>, view<{CH}x{KG + 8}xf16>
      }}
"""
    else:
        assert (CH, KG) == (256, 32), "the generic-format loader is written for 256 x 32 only"
        decode = f"""      %decodes = index.cmp ult, %workitem, %c256 : index
      scf.if %decodes {{
      %row = index.assume %workitem [range(%workitem, 0, 255)] : index
      %channel0 = index.add %channel_base, %row : index
      %channel = index.assume %channel0 [lt(%channel0, %output_size)] : index
      %row_origin = index.scale %channel, %row_bytes : index, offset -> offset
      %codes, %scale_lo, %scale_hi, %offset_lo, %offset_hi = func.call @ggml_{n}_load_group32o(%weight_noalias, %row_origin, %block, %group) : (buffer, offset, index, index) -> (vector<32xi8>, f32, f32, f32, f32)
      %codes_lo = vector.slice %codes[0] : vector<32xi8> -> vector<16xi8>
      %codes_hi = vector.slice %codes[16] : vector<32xi8> -> vector<16xi8>
      %values_lo = vector.sitofp %codes_lo : vector<16xi8> to vector<16xf32>
      %values_hi = vector.sitofp %codes_hi : vector<16xi8> to vector<16xf32>
      %scales_lo = vector.splat %scale_lo : vector<16xf32>
      %scales_hi = vector.splat %scale_hi : vector<16xf32>
      %offsets_lo = vector.splat %offset_lo : vector<16xf32>
      %offsets_hi = vector.splat %offset_hi : vector<16xf32>
      %scaled_lo = vector.mulf %values_lo, %scales_lo : vector<16xf32>
      %scaled_hi = vector.mulf %values_hi, %scales_hi : vector<16xf32>
      %centered_lo = vector.subf %scaled_lo, %offsets_lo : vector<16xf32>
      %centered_hi = vector.subf %scaled_hi, %offsets_hi : vector<16xf32>
      %decoded_lo = vector.fptrunc %centered_lo : vector<16xf32> to vector<16xf16>
      %decoded_hi = vector.fptrunc %centered_hi : vector<16xf32> to vector<16xf16>
      vector.store %decoded_lo, %weight_stage_view[%row, %c0] : vector<16xf16>, view<256x40xf16>
      vector.store %decoded_hi, %weight_stage_view[%row, %c16] : vector<16xf16>, view<256x40xf16>
      }}
"""
    # TIMING EXPERIMENTS ONLY (WIDE_ABLATE=nodecode|nomma, with --out <dir>): wrong results on purpose, to split one
    # prompt pass into "decode the weights" and "multiply".  nodecode = no weight reads and no decoding (zeros are
    # staged), nomma = no activation reads and no matrix products.  The kernels in kernels/wide/ are never ablated.
    if "nodecode" in ABLATE:
        decode = decode.replace("vector.store %decoded, %weight_stage_view[%row, %stage_k]", "vector.store %ablate_zero16, %weight_stage_view[%row, %stage_k]")
        decode = decode.replace("vector.store %decoded_lo, %weight_stage_view", "vector.store %ablate_zero16, %weight_stage_view").replace("vector.store %decoded_hi, %weight_stage_view", "vector.store %ablate_zero16, %weight_stage_view")
        assert decode.count("%ablate_zero16") in (1, 2)
    A = "vector<[%operand_elements]xf32>"
    accs = range(CW)
    carried = ", ".join(f"%b{j} = %init{j} : {A}" for j in accs); carried2 = ", ".join(f"%a{j} = %b{j} : {A}" for j in accs); carried3 = ", ".join(f"%m{j} = %a{j} : {A}" for j in accs)
    types = ", ".join([A] * CW)
    inits = "".join(f"  %init{j} = vector.fragment<init> %zero_accumulator shape [%m, %n] : {A}\n" for j in accs)
    columns = "".join(f"  %column{j} = index.constant {j * 16} : index\n  %channel_add{j} = index.add %subgroup_channel_add, %column{j} : index\n" for j in accs)
    mmas = "".join(f"""        %rhs{j} = vector.fragment.load<rhs> %weight_fragment_view[%matrix_offset, %channel_add{j}] shape [%k, %n] : view<{KG}x{CH}xf16, %weight_fragment_layout> -> vector<[%operand_elements]xf16>
        %p{j} = vector.mma %lhs, %rhs{j}, %m{j} : vector<[%operand_elements]xf16>, vector<[%operand_elements]xf16>, {A}
""" for j in accs)
    publish = ""
    for j in accs:
        publish += f"""  vector.fragment.store<result> %r{j}, %result_view[%c0, %c0] shape [%m, %n] : {A}, view<16x16xf32>
  kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)
  scf.for %publish{j} = [%lane to %c64 step %subgroup_size] unroll {{
    %result_row0 = index.div %publish{j}, %c4 : index
    %result_row = index.assume %result_row0 [range(%result_row0, 0, 15)] : index
    %token0 = index.add %subgroup_token_base, %result_row : index
    %token = index.assume %token0 [range(%token0, 0, {R - 1})] : index
    %packet = index.rem %publish{j}, %c4 : index
    %column = index.mul %packet, %c4 : index
    %out_base = index.add %channel_base, %channel_add{j} : index
    %out_channel0 = index.add %out_base, %column : index
    %out_channel = index.assume %out_channel0 [range(%out_channel0, 0, 32764), multiple_of(%out_channel0, 4), lt(%out_channel0, %last_channel_packet_start)] : index
    %values = vector.load %result_view[%result_row, %column] : view<16x16xf32> -> vector<4xf32>
    vector.store %values, %output_view[%token, %out_channel] : vector<4xf32>, view<{R}x[%output_size]xf32>
  }}
  kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)
"""
    res = ", ".join(f"%r{j}" for j in accs); blk = ", ".join(f"%g{j}" for j in accs); nxt = ", ".join(f"%x{j}" for j in accs); prod = ", ".join(f"%p{j}" for j in accs)
    if "nomma" in ABLATE: prod = ", ".join(f"%m{j}" for j in accs)
    return f"""
// ---- {R} rows, {CH} channels per workgroup, activations as F16 fragments from global memory.
kernel.def export("manito_linear_{n}_f16_tile{R}") @manito_linear_{n}_f16_tile{R}(%input_size: index, %output_size: index) {{
  %outputs = index.assume %output_size [range(%output_size, 256, 32768), multiple_of(%output_size, 256)] : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c256 = index.constant 256 : index
  %subgroup_size = target.subgroup.size : index
  %subgroup_count = index.constant {S} : index
  %threads = index.mul %subgroup_count, %subgroup_size : index
  %tile_channels = index.constant {CH} : index
  %groups = index.div %outputs, %tile_channels : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%threads, %c1, %c1) : index
}} launch(%input_size_l: index, %output_size_l: index, %input_f16: buffer, %weight: buffer, %output: buffer{table_param}) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %c40 = index.constant 40 : index
  %c64 = index.constant 64 : index
  %c256 = index.constant 256 : index
  %c512 = index.constant 512 : index
  %c0_offset = index.constant 0 : offset
  %m = index.constant 16 : index
  %n = index.constant 16 : index
  %k = index.constant 16 : index
  %subgroup_size = target.subgroup.size : index
  %operand_elements = index.div %c256, %subgroup_size : index
  %subgroup_count = index.constant {S} : index
  %workgroup_size = index.mul %subgroup_count, %subgroup_size : index
  %input_size = index.assume %input_size_l [range(%input_size_l, 256, 32768), multiple_of(%input_size_l, 256)] : index
  %output_size = index.assume %output_size_l [range(%output_size_l, 256, 32768), multiple_of(%output_size_l, 256)] : index
  %last_channel_packet_start = index.sub %output_size, %c3 : index
  %last_k_fragment_start = index.sub %input_size, %c16 : index
  %block_count = index.div %input_size, %c256 : index
  %block_bytes = index.constant {block_bytes} : offset
  %row_bytes = index.scale %block_count, %block_bytes : index, offset -> offset
  %tile = kernel.workgroup.id<x> : index
  %workitem0 = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem0 [range(%workitem0, 0, {W - 1})] : index
  %subgroup0 = kernel.subgroup.id : index
  %subgroup = index.assume %subgroup0 [range(%subgroup0, 0, {S - 1})] : index
  %lane = kernel.subgroup.lane.id : index
  %tile_channels = index.constant {CH} : index
  %c2 = index.constant 2 : index
  %groups32_per_step = index.constant {KG // 32} : index
  %step_groups = index.constant {GPB} : index
  %step_k = index.constant {KG} : index
  %stage_stride = index.constant {KG + 8} : index
  %channel_base = index.mul %tile, %tile_channels : index
  %token_blocks = index.constant {TB} : index
  %columns_per_subgroup = index.constant {CW * 16} : index
  %token_block = index.rem %subgroup, %token_blocks : index
  %column_group = index.div %subgroup, %token_blocks : index
  %subgroup_token_base = index.mul %token_block, %c16 : index
  %subgroup_channel_add = index.mul %column_group, %columns_per_subgroup : index
{columns}  %input_noalias, %weight_noalias, %output_noalias = buffer.assume.noalias %input_f16, %weight, %output : buffer, buffer, buffer
  %activation_view = buffer.view %input_noalias[%c0_offset] : buffer -> view<{R}x[%input_size]xf16>
  %output_view = buffer.view %output_noalias[%c0_offset] : buffer -> view<{R}x[%output_size]xf32>
  %weight_stage_bytes = index.constant {CH * (KG + 8) * 2} : offset
  %result_stage_bytes = index.constant {S * 1024} : offset
  %subgroup_result_bytes = index.constant 1024 : offset
  %weight_stage = buffer.alloca<workgroup> align(16) %weight_stage_bytes : buffer
  %result_stage = buffer.alloca<workgroup> align(16) %result_stage_bytes : buffer
  %weight_stage_view = buffer.view %weight_stage[%c0_offset] : buffer -> view<{CH}x{KG + 8}xf16>
  %weight_fragment_layout = encoding.layout.strided [1, %stage_stride] : encoding<layout>
  %weight_fragment_view = buffer.view %weight_stage[%c0_offset] : buffer -> view<{KG}x{CH}xf16, %weight_fragment_layout>
  %subgroup_result_offset = index.scale %subgroup, %subgroup_result_bytes : index, offset -> offset
  %result_view = buffer.view %result_stage[%subgroup_result_offset] : buffer -> view<16x16xf32>
  %zero_accumulator = vector.splatf 0.0 : {A}
{"  %ablate_zero16 = vector.splatf 0.0 : vector<16xf16>" + chr(10) if "nodecode" in ABLATE else ""}{inits}  {res} = scf.for %block = [%c0 to %block_count step %c1]({carried}) -> ({types}) {{
    {blk} = scf.for %group = [%c0 to %step_groups step %c1]({carried2}) -> ({types}) unroll {{
      %block_k_base = index.mul %block, %c256 : index
      %group_k_add = index.mul %group, %step_k : index
      %k_origin = index.add %block_k_base, %group_k_add : index
{decode}      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      {nxt} = scf.for %matrix_offset = [%c0 to %step_k step %k]({carried3}) -> ({types}) unroll {{
        %k_position0 = index.add %k_origin, %matrix_offset : index
        %k_position = index.assume %k_position0 [range(%k_position0, 0, 32752), multiple_of(%k_position0, 16), le(%k_position0, %last_k_fragment_start)] : index
        %lhs = vector.fragment.load<lhs> %activation_view[%subgroup_token_base, %k_position] shape [%m, %k] : view<{R}x[%input_size]xf16> -> vector<[%operand_elements]xf16>
{mmas}        scf.yield {prod} : {types}
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      scf.yield {nxt} : {types}
    }}
    scf.yield {blk} : {types}
  }}
{publish}  kernel.return
}}
"""

def main():
    os.makedirs(OUT, exist_ok=True)
    for group, main_ in ((MAIN, True), (GENERIC, False)):
        for n, b in group.items():
            texts = [kernel(n, b, main_, R) for R in (16, 32)]
            body = texts[0] + "\n" + texts[1].split("\n\n", 2)[2]      # one header and loader declaration, two kernels
            body += "".join(tile_kernel_b(n, b, main_, R, *TILE256) if R == 256 and main_ and TILE256 != (256, 32) else tile_kernel(n, b, main_, R) for R in (16, 32, 64, 128, 256))
            open(f"{OUT}/{n}_f16_wide.loom", "w").write(body)
    print("generated wide kernels:", ", ".join(list(MAIN) + list(GENERIC)))


if __name__ == "__main__":
    main()
