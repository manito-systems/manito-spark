"""Text generators for the shared-weight ("mN") schedule: one lane decodes a weight chunk
once and contracts it with N activation rows. Used by kernels/gen.py."""

ROW = """      %q8_values{t}, %q8_d{t}, %q8_s{t} = func.call @ggml_q8_1_x4_block(%q8_input, %q8_row_origin{t}, %q8_block) : (buffer, offset, index) -> (vector<32xi8>, f32, f32)
      %integer{t} = func.call @manito_{n}_dot32(%codes, %q8_values{t}) : (vector<32xi8>, vector<32xi8>) -> (i32)
      %floating{t} = scalar.sitofp %integer{t} : i32 to f32
      %scales{t} = scalar.mulf<reassoc|nnan|ninf|nsz> %scale, %q8_d{t} : f32
      %value{t} = scalar.mulf<reassoc|nnan|ninf|nsz> %scales{t}, %floating{t} : f32
"""
DOT = """  %w{i} = vector.slice %codes[{o}] : vector<32xi8> -> vector<4xi8>
  %a{i} = vector.slice %q8_values[{o}] : vector<32xi8> -> vector<4xi8>
  %dot{i} = vector.dot4i<s8s8> %w{i}, %a{i}, %dot{p} : vector<4xi8>, vector<4xi8>, vector<1xi32>
"""
# Diagnostic: token t starts t Q8 groups (144 bytes, 128 values) into row 0, so tokens read
# distinct data (no CSE) from about one row of activation footprint.
ORIGIN_SAME = "  %q8_row_origin{t} = index.constant {near} : offset\n"
ORIGIN = "  %token{t} = index.constant {t} : index\n  %q8_row_origin{t} = index.scale %token{t}, %q8_row_bytes : index, offset -> offset\n"
NEXT = "    %next{t} = scalar.addf<reassoc|nnan|ninf|nsz> %acc{t}, %contribution{t} : f32\n"
REDUCE = "  %dot{t} = kernel.subgroup.reduce<addf> %lane_acc{t} : f32\n"
STORE = "      %row{t} = index.constant {t} : index\n      view.store %dot{t}, %output_view[%row{t}, %channel0] : f32, view<{m}x[%bounded_output_size]xf32>\n"
E_NEXT = "      %next{t} = scalar.addf %acc{t}, %value{t} : f32\n"
E_STORE = "    %row{t} = index.constant {t} : index\n    view.store %sum{t}, %output_view[%row{t}, %channel] : f32, view<{m}x[%output_size]xf32>\n"


SHARED_FIRST = 1  # the dot32 helper is emitted once, with the first shared entry


def _h(m):
    T = range(m)
    f32s = ", ".join(["f32"] * m)
    j = lambda fmt: "".join(fmt.format(t=t, m=m, n=_h.n, near=144 * t) for t in T)
    c = lambda fmt: ", ".join(fmt.format(t=t) for t in T)
    return f32s, j, c


def shared(n, block_bytes, m, same_row=False, tb=False):
    """same_row=True emits a DIAGNOSTIC entry (suffix _samerow) where token t reads row 0
    shifted by t groups: same instructions, about one token's activation footprint."""
    _h.n = n
    sfx = "_samerow" if same_row else ("_tb" if tb else "")
    targ, tdecl, ttype = (", %table", ", %table: buffer", ", buffer") if tb else ("", "", "")
    gsfx = "_tb" if tb else ""
    f32s, j, c = _h(m)
    dots = "".join(DOT.format(i=i, o=4 * i, p=i - 1 if i else "_zero") for i in range(8))
    dot32 = "" if (m != SHARED_FIRST or same_row or tb) else f"""
// Exact I32 dot of one 32-value group: eight chained native 4x8-bit dots.
func.def public inline @manito_{n}_dot32(%codes: vector<32xi8>, %q8_values: vector<32xi8>) -> (i32) {{
  %dot_zero = vector.splati 0 : vector<1xi32>
{dots}  %result = vector.extract %dot7[0] : vector<1xi32> -> i32
  func.return %result : i32
}}
"""
    return dot32 + f"""
// ---- {m} token(s) per dispatch: each lane owns one 32-value group of a block, decodes it
// once and contracts it with {m} activation row(s); scales are applied once per group.

func.def public inline @manito_{n}_q8_row_lane_m{m}{sfx}(%input_size: index, %weight: buffer, %weight_row_origin: offset, %q8_input: buffer, %q8_row_bytes: offset, %subgroup_size: index, %lane: index{tdecl}) -> ({f32s}) {{
  %bounded_input_size = index.assume %input_size [range(%input_size, 256, 32768), multiple_of(%input_size, 256)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c256 = index.constant 256 : index
  %zero = scalar.constant 0.0 : f32
{j(ORIGIN_SAME if same_row else ORIGIN)}  %block_count = index.div %bounded_input_size, %c256 : index
  %blocks_per_iteration = index.div %subgroup_size, %c8 : index
  %iteration_padding = index.sub %blocks_per_iteration, %c1 : index
  %padded_blocks = index.add %block_count, %iteration_padding : index
  %iteration_count = index.div %padded_blocks, %blocks_per_iteration : index
  %group1 = index.rem %lane, %c8 : index
  %group = index.assume %group1 [range(%group1, 0, 7)] : index
  %lane_block = index.div %lane, %c8 : index
  {c("%sum{t}")} = scf.for %iteration = [%c0 to %iteration_count step %c1]({c("%acc{t} = %zero : f32")}) -> ({f32s}) {{
    %iteration_block = index.mul %iteration, %blocks_per_iteration : index
    %block0 = index.add %iteration_block, %lane_block : index
    %valid = index.cmp ult, %block0, %block_count : index
    {c("%contribution{t}")} = scf.if %valid -> ({f32s}) {{
      %block = index.assume %block0 [lt(%block0, %block_count)] : index
      %q8_block = index.madd %block, %c8, %group : index
      %codes, %scale = func.call @ggml_{n}_load_group32{gsfx}(%weight, %weight_row_origin, %block, %group{targ}) : (buffer, offset, index, index{ttype}) -> (vector<32xi8>, f32)
{j(ROW)}      scf.yield {c("%value{t}")} : {f32s}
    }} else {{
      scf.yield {c("%zero")} : {f32s}
    }}
{j(NEXT)}    scf.yield {c("%next{t}")} : {f32s}
  }}
  func.return {c("%sum{t}")} : {f32s}
}}

kernel.def export("manito_linear_{n}_q8_1_x4_m{m}{sfx}") @manito_linear_{n}_q8_1_x4_m{m}{sfx}(%input_size: index, %output_size: index) {{
  %bounded_output_size = index.assume %output_size [range(%output_size, 1, 262144)] : index
  %subgroup_size = target.subgroup.size : index
  %workgroup_size = index.constant 256 : index
  %unit = index.constant 1 : index
  %subgroups_per_workgroup = index.div %workgroup_size, %subgroup_size : index
  %output_padding = index.sub %subgroups_per_workgroup, %unit : index
  %padded_output_size = index.add %bounded_output_size, %output_padding : index
  %output_tiles = index.div %padded_output_size, %subgroups_per_workgroup : index
  kernel.launch.config workgroups(%output_tiles, %unit, %unit) workgroup_size(%workgroup_size, %unit, %unit) : index
}} launch(%input_size: index, %output_size: index, %q8_input: buffer, %weight: buffer, %output: buffer{tdecl}) {{
  %q8_noalias, %weight_noalias, %output_noalias = buffer.assume.noalias %q8_input, %weight, %output : buffer, buffer, buffer
  %bounded_input_size = index.assume %input_size [range(%input_size, 256, 32768), multiple_of(%input_size, 256)] : index
  %bounded_output_size = index.assume %output_size [range(%output_size, 1, 262144)] : index
  %subgroup_size = target.subgroup.size : index
  %workgroup_size = index.constant 256 : index
  %c0 = index.constant 0 : index
  %c128 = index.constant 128 : index
  %c256 = index.constant 256 : index
  %weight_block_bytes = index.constant {block_bytes} : offset
  %q8_group_bytes = index.constant 144 : offset
  %subgroups_per_workgroup = index.div %workgroup_size, %subgroup_size : index
  %channel_tile = kernel.workgroup.id<x> : index
  %subgroup = kernel.subgroup.id : index
  %lane = kernel.subgroup.lane.id : index
  %channel_base = index.mul %channel_tile, %subgroups_per_workgroup : index
  %channel0 = index.add %channel_base, %subgroup : index
  %valid_channel = index.cmp ult, %channel0, %bounded_output_size : index
  %safe_channel0 = scf.select %valid_channel, %channel0, %c0 : index
  %safe_channel = index.assume %safe_channel0 [lt(%safe_channel0, %bounded_output_size)] : index
  %block_count = index.div %bounded_input_size, %c256 : index
  %weight_row_bytes = index.scale %block_count, %weight_block_bytes : index, offset -> offset
  %weight_row_origin = index.scale %safe_channel, %weight_row_bytes : index, offset -> offset
  %q8_group_count = index.div %bounded_input_size, %c128 : index
  %q8_row_bytes = index.scale %q8_group_count, %q8_group_bytes : index, offset -> offset
  {c("%lane_acc{t}")} = scf.if %valid_channel -> ({f32s}) {{
    {c("%value{t}")} = func.call @manito_{n}_q8_row_lane_m{m}{sfx}(%bounded_input_size, %weight_noalias, %weight_row_origin, %q8_noalias, %q8_row_bytes, %subgroup_size, %lane{targ}) : (index, buffer, offset, buffer, offset, index, index{ttype}) -> ({f32s})
    scf.yield {c("%value{t}")} : {f32s}
  }} else {{
    %zero = scalar.constant 0.0 : f32
    scf.yield {c("%zero")} : {f32s}
  }}
{j(REDUCE)}  %is_lane_zero = index.cmp eq, %lane, %c0 : index
  scf.if %valid_channel {{
    scf.if %is_lane_zero {{
      %origin = index.constant 0 : offset
      %output_view = buffer.view %output_noalias[%origin] : buffer -> view<{m}x[%bounded_output_size]xf32>
{j(STORE)}    }}
  }}
  kernel.return
}}
"""


def shared_emulate(n, block_bytes, m):
    _h.n = n
    f32s, j, c = _h(m)
    return f"""
func.decl @manito_{n}_q8_row_lane_m{m}(%input_size: index, %weight: buffer, %weight_row_origin: offset, %q8_input: buffer, %q8_row_bytes: offset, %subgroup_size: index, %lane: index) -> ({f32s})

func.def @manito_{n}_q8_emulate_m{m}(%input_size: index, %output_size: index, %q8_input: buffer, %weight: buffer, %output: buffer) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  %c128 = index.constant 128 : index
  %c256 = index.constant 256 : index
  %weight_block_bytes = index.constant {block_bytes} : offset
  %q8_group_bytes = index.constant 144 : offset
  %origin = index.constant 0 : offset
  %zero = scalar.constant 0.0 : f32
  %block_count = index.div %input_size, %c256 : index
  %weight_row_bytes = index.scale %block_count, %weight_block_bytes : index, offset -> offset
  %q8_group_count = index.div %input_size, %c128 : index
  %q8_row_bytes = index.scale %q8_group_count, %q8_group_bytes : index, offset -> offset
  %output_view = buffer.view %output[%origin] : buffer -> view<{m}x[%output_size]xf32>
  scf.for %channel = [%c0 to %output_size step %c1] {{
    %weight_row_origin = index.scale %channel, %weight_row_bytes : index, offset -> offset
    {c("%sum{t}")} = scf.for %lane = [%c0 to %c32 step %c1]({c("%acc{t} = %zero : f32")}) -> ({f32s}) {{
      {c("%value{t}")} = func.call @manito_{n}_q8_row_lane_m{m}(%input_size, %weight, %weight_row_origin, %q8_input, %q8_row_bytes, %c32, %lane) : (index, buffer, offset, buffer, offset, index, index) -> ({f32s})
{j(E_NEXT)}      scf.yield {c("%next{t}")} : {f32s}
    }}
{j(E_STORE)}  }}
  func.return
}}
"""


# ---------------------------------------------------------------------------------------
# Row-shared schedule ("mN_rR"): one wave owns R output channels. Each lane loads its
# activation group once per token and contracts it with R decoded weight groups, so the
# activation traffic per output channel drops by R (llama.cpp's Vulkan integer kernels do
# the same from 5 columns up on RDNA3/4). Added next to the mN entries, which stay as is.

def shared_rows(n, block_bytes, m, R, tb=False):
    targ, tdecl, ttype = (", %table", ", %table: buffer", ", buffer") if tb else ("", "", "")
    gsfx = "_tb" if tb else ""
    T, RR = range(m), range(R)
    f32s = ", ".join(["f32"] * (m * R))
    rt = lambda fmt: ", ".join(fmt.format(r=r, t=t) for r in RR for t in T)
    jrt = lambda fmt: "".join(fmt.format(r=r, t=t, m=m, R=R) for r in RR for t in T)
    origins = ", ".join(f"%weight_row_origin{r}: offset" for r in RR)
    origin_args = ", ".join(f"%weight_row_origin{r}" for r in RR)
    origin_types = ", ".join(["offset"] * R)
    q8_origin = "".join(ORIGIN.format(t=t) for t in T)
    q8_load = "".join(f"      %q8_values{t}, %q8_d{t}, %q8_s{t} = func.call @ggml_q8_1_x4_block(%q8_input, %q8_row_origin{t}, %q8_block) : (buffer, offset, index) -> (vector<32xi8>, f32, f32)\n" for t in T)
    rows = ""
    for r in RR:
        rows += f"      %codes{r}, %scale{r} = func.call @ggml_{n}_load_group32{gsfx}(%weight, %weight_row_origin{r}, %block, %group{targ}) : (buffer, offset, index, index{ttype}) -> (vector<32xi8>, f32)\n"
        for t in T:
            rows += (f"      %integer{r}_{t} = func.call @manito_{n}_dot32(%codes{r}, %q8_values{t}) : (vector<32xi8>, vector<32xi8>) -> (i32)\n"
                     f"      %floating{r}_{t} = scalar.sitofp %integer{r}_{t} : i32 to f32\n"
                     f"      %scales{r}_{t} = scalar.mulf<reassoc|nnan|ninf|nsz> %scale{r}, %q8_d{t} : f32\n"
                     f"      %value{r}_{t} = scalar.mulf<reassoc|nnan|ninf|nsz> %scales{r}_{t}, %floating{r}_{t} : f32\n")
    chan = ""
    for r in RR:
        chan += (f"  %row_offset{r} = index.constant {r} : index\n"
                 f"  %channel{r} = index.add %channel_base, %row_offset{r} : index\n"
                 f"  %valid{r} = index.cmp ult, %channel{r}, %bounded_output_size : index\n"
                 f"  %safe{r}_0 = scf.select %valid{r}, %channel{r}, %c0 : index\n"
                 f"  %safe{r} = index.assume %safe{r}_0 [lt(%safe{r}_0, %bounded_output_size)] : index\n"
                 f"  %weight_row_origin{r} = index.scale %safe{r}, %weight_row_bytes : index, offset -> offset\n")
    stores = ""
    for r in RR:
        stores += f"    scf.if %valid{r} {{\n" + "".join(
            f"      %token{r}_{t} = index.constant {t} : index\n      view.store %dot{r}_{t}, %output_view[%token{r}_{t}, %channel{r}] : f32, view<{m}x[%bounded_output_size]xf32>\n" for t in T) + "    }\n"
    name = f"m{m}_r{R}" + ("_tb" if tb else "")
    return f"""
// ---- {m} token(s), {R} output channels per wave{", table as buffer argument" if tb else ""}.

func.def public inline @manito_{n}_q8_row_lane_{name}(%input_size: index, %weight: buffer, {origins}, %q8_input: buffer, %q8_row_bytes: offset, %subgroup_size: index, %lane: index{tdecl}) -> ({f32s}) {{
  %bounded_input_size = index.assume %input_size [range(%input_size, 256, 32768), multiple_of(%input_size, 256)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c256 = index.constant 256 : index
  %zero = scalar.constant 0.0 : f32
{q8_origin}  %block_count = index.div %bounded_input_size, %c256 : index
  %blocks_per_iteration = index.div %subgroup_size, %c8 : index
  %iteration_padding = index.sub %blocks_per_iteration, %c1 : index
  %padded_blocks = index.add %block_count, %iteration_padding : index
  %iteration_count = index.div %padded_blocks, %blocks_per_iteration : index
  %group1 = index.rem %lane, %c8 : index
  %group = index.assume %group1 [range(%group1, 0, 7)] : index
  %lane_block = index.div %lane, %c8 : index
  {rt("%sum{r}_{t}")} = scf.for %iteration = [%c0 to %iteration_count step %c1]({rt("%acc{r}_{t} = %zero : f32")}) -> ({f32s}) {{
    %iteration_block = index.mul %iteration, %blocks_per_iteration : index
    %block0 = index.add %iteration_block, %lane_block : index
    %valid = index.cmp ult, %block0, %block_count : index
    {rt("%contribution{r}_{t}")} = scf.if %valid -> ({f32s}) {{
      %block = index.assume %block0 [lt(%block0, %block_count)] : index
      %q8_block = index.madd %block, %c8, %group : index
{q8_load}{rows}      scf.yield {rt("%value{r}_{t}")} : {f32s}
    }} else {{
      scf.yield {rt("%zero")} : {f32s}
    }}
{jrt("    %next{r}_{t} = scalar.addf<reassoc|nnan|ninf|nsz> %acc{r}_{t}, %contribution{r}_{t} : f32" + chr(10))}    scf.yield {rt("%next{r}_{t}")} : {f32s}
  }}
  func.return {rt("%sum{r}_{t}")} : {f32s}
}}

kernel.def export("manito_linear_{n}_q8_1_x4_{name}") @manito_linear_{n}_q8_1_x4_{name}(%input_size: index, %output_size: index) {{
  %bounded_output_size = index.assume %output_size [range(%output_size, 1, 262144)] : index
  %subgroup_size = target.subgroup.size : index
  %workgroup_size = index.constant 256 : index
  %unit = index.constant 1 : index
  %rows = index.constant {R} : index
  %subgroups_per_workgroup = index.div %workgroup_size, %subgroup_size : index
  %channels_per_workgroup = index.mul %subgroups_per_workgroup, %rows : index
  %output_padding = index.sub %channels_per_workgroup, %unit : index
  %padded_output_size = index.add %bounded_output_size, %output_padding : index
  %output_tiles = index.div %padded_output_size, %channels_per_workgroup : index
  kernel.launch.config workgroups(%output_tiles, %unit, %unit) workgroup_size(%workgroup_size, %unit, %unit) : index
}} launch(%input_size: index, %output_size: index, %q8_input: buffer, %weight: buffer, %output: buffer{tdecl}) {{
  %q8_noalias, %weight_noalias, %output_noalias = buffer.assume.noalias %q8_input, %weight, %output : buffer, buffer, buffer
  %bounded_input_size = index.assume %input_size [range(%input_size, 256, 32768), multiple_of(%input_size, 256)] : index
  %bounded_output_size = index.assume %output_size [range(%output_size, 1, 262144)] : index
  %subgroup_size = target.subgroup.size : index
  %workgroup_size = index.constant 256 : index
  %c0 = index.constant 0 : index
  %c128 = index.constant 128 : index
  %c256 = index.constant 256 : index
  %rows = index.constant {R} : index
  %weight_block_bytes = index.constant {block_bytes} : offset
  %q8_group_bytes = index.constant 144 : offset
  %subgroups_per_workgroup = index.div %workgroup_size, %subgroup_size : index
  %channel_tile = kernel.workgroup.id<x> : index
  %subgroup = kernel.subgroup.id : index
  %lane = kernel.subgroup.lane.id : index
  %wave = index.madd %channel_tile, %subgroups_per_workgroup, %subgroup : index
  %channel_base = index.mul %wave, %rows : index
  %block_count = index.div %bounded_input_size, %c256 : index
  %weight_row_bytes = index.scale %block_count, %weight_block_bytes : index, offset -> offset
{chan}  %q8_group_count = index.div %bounded_input_size, %c128 : index
  %q8_row_bytes = index.scale %q8_group_count, %q8_group_bytes : index, offset -> offset
  {rt("%lane_acc{r}_{t}")} = scf.if %valid0 -> ({f32s}) {{
    {rt("%value{r}_{t}")} = func.call @manito_{n}_q8_row_lane_{name}(%bounded_input_size, %weight_noalias, {origin_args}, %q8_noalias, %q8_row_bytes, %subgroup_size, %lane{targ}) : (index, buffer, {origin_types}, buffer, offset, index, index{ttype}) -> ({f32s})
    scf.yield {rt("%value{r}_{t}")} : {f32s}
  }} else {{
    %zero = scalar.constant 0.0 : f32
    scf.yield {rt("%zero")} : {f32s}
  }}
{jrt("  %dot{r}_{t} = kernel.subgroup.reduce<addf> %lane_acc{r}_{t} : f32" + chr(10))}  %is_lane_zero = index.cmp eq, %lane, %c0 : index
  scf.if %is_lane_zero {{
    %origin = index.constant 0 : offset
    %output_view = buffer.view %output_noalias[%origin] : buffer -> view<{m}x[%bounded_output_size]xf32>
{stores}  }}
  kernel.return
}}
"""


def shared_rows_emulate(n, block_bytes, m, R):
    T, RR = range(m), range(R)
    f32s = ", ".join(["f32"] * (m * R))
    rt = lambda fmt: ", ".join(fmt.format(r=r, t=t) for r in RR for t in T)
    jrt = lambda fmt: "".join(fmt.format(r=r, t=t) for r in RR for t in T)
    origin_args = ", ".join(f"%weight_row_origin{r}" for r in RR)
    origin_types = ", ".join(["offset"] * R)
    origins = ", ".join(f"%weight_row_origin{r}: offset" for r in RR)
    chan = ""
    for r in RR:
        chan += (f"    %row_offset{r} = index.constant {r} : index\n"
                 f"    %channel{r} = index.add %channel_base, %row_offset{r} : index\n"
                 f"    %valid{r} = index.cmp ult, %channel{r}, %output_size : index\n"
                 f"    %safe{r} = scf.select %valid{r}, %channel{r}, %c0 : index\n"
                 f"    %weight_row_origin{r} = index.scale %safe{r}, %weight_row_bytes : index, offset -> offset\n")
    stores = ""
    for r in RR:
        stores += f"    scf.if %valid{r} {{\n" + "".join(
            f"      %token{r}_{t} = index.constant {t} : index\n      view.store %sum{r}_{t}, %output_view[%token{r}_{t}, %channel{r}] : f32, view<{m}x[%output_size]xf32>\n" for t in T) + "    }\n"
    name = f"m{m}_r{R}"
    return f"""
func.decl @manito_{n}_q8_row_lane_{name}(%input_size: index, %weight: buffer, {origins}, %q8_input: buffer, %q8_row_bytes: offset, %subgroup_size: index, %lane: index) -> ({f32s})

func.def @manito_{n}_q8_emulate_{name}(%input_size: index, %output_size: index, %q8_input: buffer, %weight: buffer, %output: buffer) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  %c128 = index.constant 128 : index
  %c256 = index.constant 256 : index
  %rows = index.constant {R} : index
  %weight_block_bytes = index.constant {block_bytes} : offset
  %q8_group_bytes = index.constant 144 : offset
  %origin = index.constant 0 : offset
  %zero = scalar.constant 0.0 : f32
  %block_count = index.div %input_size, %c256 : index
  %weight_row_bytes = index.scale %block_count, %weight_block_bytes : index, offset -> offset
  %q8_group_count = index.div %input_size, %c128 : index
  %q8_row_bytes = index.scale %q8_group_count, %q8_group_bytes : index, offset -> offset
  %output_view = buffer.view %output[%origin] : buffer -> view<{m}x[%output_size]xf32>
  scf.for %channel_base = [%c0 to %output_size step %rows] {{
{chan}    {rt("%sum{r}_{t}")} = scf.for %lane = [%c0 to %c32 step %c1]({rt("%acc{r}_{t} = %zero : f32")}) -> ({f32s}) {{
      {rt("%value{r}_{t}")} = func.call @manito_{n}_q8_row_lane_{name}(%input_size, %weight, {origin_args}, %q8_input, %q8_row_bytes, %c32, %lane) : (index, buffer, {origin_types}, buffer, offset, index, index) -> ({f32s})
{jrt("      %next{r}_{t} = scalar.addf %acc{r}_{t}, %value{r}_{t} : f32" + chr(10))}      scf.yield {rt("%next{r}_{t}")} : {f32s}
    }}
{stores}  }}
  func.return
}}
"""


# ---------------------------------------------------------------------------------------
# Generic schedule for the less common formats ("correct first"): same lane layout as the
# shared mN entries, but a format returns per-half scales and offsets,
#   value = scale_h * code - offset_h   (h = which 16-value half of the 32-value group),
# which covers Q4_K/Q2_K (affine), Q6_K/IQ2_XS/IQ2_S/IQ1_M (one scale per 16 values) and
# IQ2_XXS. Offsets need the per-half activation code sums, taken with a dot against ones.

def shared_generic(n, block_bytes, m, has_offset):
    T = range(m)
    f32s = ", ".join(["f32"] * m)
    c = lambda fmt: ", ".join(fmt.format(t=t) for t in T)
    j = lambda fmt: "".join(fmt.format(t=t, m=m, n=n) for t in T)
    half = ""
    for h, base in (("lo", 0), ("hi", 16)):
        half += f"  %zero_{h} = vector.splati 0 : vector<1xi32>\n"
        prev = f"zero_{h}"
        for k in range(4):
            o = base + 4 * k
            half += (f"  %w_{h}{k} = vector.slice %codes[{o}] : vector<32xi8> -> vector<4xi8>\n"
                     f"  %a_{h}{k} = vector.slice %q8_values[{o}] : vector<32xi8> -> vector<4xi8>\n"
                     f"  %d_{h}{k} = vector.dot4i<s8s8> %w_{h}{k}, %a_{h}{k}, %{prev} : vector<4xi8>, vector<4xi8>, vector<1xi32>\n")
            prev = f"d_{h}{k}"
        half += f"  %dot_{h} = vector.extract %{prev}[0] : vector<1xi32> -> i32\n"
    sums = ""
    for h, base in (("lo", 0), ("hi", 16)):
        sums += f"  %szero_{h} = vector.splati 0 : vector<1xi32>\n"
        prev = f"szero_{h}"
        for k in range(4):
            o = base + 4 * k
            sums += (f"  %sa_{h}{k} = vector.slice %q8_values[{o}] : vector<32xi8> -> vector<4xi8>\n"
                     f"  %sd_{h}{k} = vector.dot4i<s8s8> %ones, %sa_{h}{k}, %{prev} : vector<4xi8>, vector<4xi8>, vector<1xi32>\n")
            prev = f"sd_{h}{k}"
        sums += f"  %sum_{h} = vector.extract %{prev}[0] : vector<1xi32> -> i32\n"
    helper = "" if m != SHARED_FIRST else f"""
// Exact I32 dots of the two 16-value halves of one group.
func.def public inline @manito_{n}_dot16x2(%codes: vector<32xi8>, %q8_values: vector<32xi8>) -> (i32, i32) {{
{half}  func.return %dot_lo, %dot_hi : i32, i32
}}

// Sums of the activation codes of the two halves (for affine weight offsets).
func.def public inline @manito_{n}_sum16x2(%q8_values: vector<32xi8>) -> (i32, i32) {{
  %ones = vector.splati 1 : vector<4xi8>
{sums}  func.return %sum_lo, %sum_hi : i32, i32
}}
"""
    row = """      %q8_values{t}, %q8_d{t}, %q8_s{t} = func.call @ggml_q8_1_x4_block(%q8_input, %q8_row_origin{t}, %q8_block) : (buffer, offset, index) -> (vector<32xi8>, f32, f32)
      %int_lo{t}, %int_hi{t} = func.call @manito_{n}_dot16x2(%codes, %q8_values{t}) : (vector<32xi8>, vector<32xi8>) -> (i32, i32)
      %flt_lo{t} = scalar.sitofp %int_lo{t} : i32 to f32
      %flt_hi{t} = scalar.sitofp %int_hi{t} : i32 to f32
      %part_lo{t} = scalar.mulf %scale_lo, %flt_lo{t} : f32
      %part_hi{t} = scalar.mulf %scale_hi, %flt_hi{t} : f32
      %parts{t} = scalar.addf %part_lo{t}, %part_hi{t} : f32
"""
    if has_offset:
        row += """      %isum_lo{t}, %isum_hi{t} = func.call @manito_{n}_sum16x2(%q8_values{t}) : (vector<32xi8>) -> (i32, i32)
      %fsum_lo{t} = scalar.sitofp %isum_lo{t} : i32 to f32
      %fsum_hi{t} = scalar.sitofp %isum_hi{t} : i32 to f32
      %corr_lo{t} = scalar.mulf %offset_lo, %fsum_lo{t} : f32
      %corr_hi{t} = scalar.mulf %offset_hi, %fsum_hi{t} : f32
      %corr{t} = scalar.addf %corr_lo{t}, %corr_hi{t} : f32
      %centered{t} = scalar.subf %parts{t}, %corr{t} : f32
"""
    else:
        row += "      %centered{t} = scalar.addf %parts{t}, %zero : f32\n"
    row += "      %value{t} = scalar.mulf %centered{t}, %q8_d{t} : f32\n"
    return helper + f"""
// ---- {m} token(s) per dispatch, generic (per-half scale{" and offset" if has_offset else ""}) schedule.

func.def public inline @manito_{n}_q8_row_lane_m{m}(%input_size: index, %weight: buffer, %weight_row_origin: offset, %q8_input: buffer, %q8_row_bytes: offset, %subgroup_size: index, %lane: index) -> ({f32s}) {{
  %bounded_input_size = index.assume %input_size [range(%input_size, 256, 32768), multiple_of(%input_size, 256)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c256 = index.constant 256 : index
  %zero = scalar.constant 0.0 : f32
{j(ORIGIN)}  %block_count = index.div %bounded_input_size, %c256 : index
  %blocks_per_iteration = index.div %subgroup_size, %c8 : index
  %iteration_padding = index.sub %blocks_per_iteration, %c1 : index
  %padded_blocks = index.add %block_count, %iteration_padding : index
  %iteration_count = index.div %padded_blocks, %blocks_per_iteration : index
  %group1 = index.rem %lane, %c8 : index
  %group = index.assume %group1 [range(%group1, 0, 7)] : index
  %lane_block = index.div %lane, %c8 : index
  {c("%sum{t}")} = scf.for %iteration = [%c0 to %iteration_count step %c1]({c("%acc{t} = %zero : f32")}) -> ({f32s}) {{
    %iteration_block = index.mul %iteration, %blocks_per_iteration : index
    %block0 = index.add %iteration_block, %lane_block : index
    %valid = index.cmp ult, %block0, %block_count : index
    {c("%contribution{t}")} = scf.if %valid -> ({f32s}) {{
      %block = index.assume %block0 [lt(%block0, %block_count)] : index
      %q8_block = index.madd %block, %c8, %group : index
      %codes, %scale_lo, %scale_hi, %offset_lo, %offset_hi = func.call @ggml_{n}_load_group32o(%weight, %weight_row_origin, %block, %group) : (buffer, offset, index, index) -> (vector<32xi8>, f32, f32, f32, f32)
{j(row)}      scf.yield {c("%value{t}")} : {f32s}
    }} else {{
      scf.yield {c("%zero")} : {f32s}
    }}
{j("    %next{t} = scalar.addf %acc{t}, %contribution{t} : f32" + chr(10))}    scf.yield {c("%next{t}")} : {f32s}
  }}
  func.return {c("%sum{t}")} : {f32s}
}}
""" + _kernel_only(n, block_bytes, m)


def _kernel_only(n, block_bytes, m):
    """The mN kernel.def text of shared(), which only depends on the row-lane signature."""
    full = shared(n, block_bytes, m)
    return 'kernel.def export("manito_linear_%s_q8_1_x4_m%d")' % (n, m) + full.split('kernel.def export("manito_linear_%s_q8_1_x4_m%d")' % (n, m), 1)[1]
