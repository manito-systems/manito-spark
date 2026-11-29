#!/usr/bin/env python3
"""Tests of the repeated-execution structure that need no GPU (run by tests/test_serve.sh):
  accept   kernels/serve.loom manito_serve_accept on the CPU device: termination and counters
  resume   kernels/serve.loom manito_serve_resume_state: which stopped requests may continue, and with what budget
  cache    kernels/serve.loom prompt-cache kernels: probe, context bookkeeping, the state a continuing request starts from
  params   several stage programs sharing one loaded checkpoint: accepted only when every stage claims all tensors
  proto    engine/serve/gen_service.py with a tiny device program on the CPU device: epochs driven by the device's
           own state record (feedback), state kept in the persistent root, continuing a request, device-side gate, fixed-length runs,
           runaway guard, rejected requests, repeated requests
"""
import glob, json, os, subprocess, sys, time, urllib.request
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = f"{ROOT}/third_party/loom-venv/bin"
OUT = sys.argv[2]; E = 248046
fails = []
def expect(name, got, want):
    if got != want: fails.append(f"{name}: got {got}, want {want}")

def accept():
    D = f"{OUT}/accept"; os.makedirs(D, exist_ok=True)
    def st(pos=50, emitted=7, max_new=100, active=1, flags=0):
        s = np.zeros(16, np.int32); s[0] = pos; s[1] = emitted; s[2] = 2; s[9] = max_new; s[10] = active; s[12] = 10; s[15] = flags; return s
    # name: (tokens, predictions, state, context capacity, program force) -> expected
    # (next row 0, position, emitted, active, stop reason, carry row, window emitted, inactive windows, commit record, new tokens in the log)
    cases = {
        "all":        (([100, 11, 12, 13], [11, 12, 13, 14], st(), 4096, 0), (14, 54, 11, 1, 0, 3, 4, 0, [4, 50, -1], [11, 12, 13, 14])),
        "budget":     (([100, 11, 12, 13], [11, 12, 13, 14], st(max_new=9), 4096, 0), (12, 52, 9, 0, 1, 1, 2, 0, [2, 50, -1], [11, 12])),
        "eos":        (([100, 11, E, 13], [11, E, 13, 14], st(), 4096, 0), (E, 52, 9, 0, 2, 1, 2, 0, [2, 50, -1], [11, E])),
        "eos_later":  (([100, 11, 99, 13], [11, 12, E, 14], st(), 4096, 0), (12, 52, 9, 1, 0, 1, 2, 0, [2, 50, -1], [11, 12])),
        "inactive":   (([100, 11, 12, 13], [11, 12, 13, 14], st(active=0), 4096, 0), (100, 50, 7, 0, 0, 0, 0, 1, [0, 0, 0], [])),
        "context":    (([100, 11, 12, 13], [11, 12, 13, 14], st(), 60, 0), (14, 54, 11, 0, 3, 3, 4, 0, [4, 50, -1], [11, 12, 13, 14])),
        "forced":     (([100, 11, 12, 13], [11, 12, 13, 14], st(), 4096, 1), (11, 51, 8, 1, 0, 0, 1, 0, [1, 50, -1], [11])),
        "forced_req": (([100, 11, 12, 13], [11, 12, 13, 14], st(flags=1), 4096, 0), (11, 51, 8, 1, 0, 0, 1, 0, [1, 50, -1], [11])),
        "eos_first":  (([100, 11, 12, 13], [E, 12, 13, 14], st(), 4096, 0), (E, 51, 8, 0, 2, 0, 1, 0, [1, 50, -1], [E])),
        "eos_other":  (([100, 11, 12, 13], [11, 248044, 13, 14], st(), 4096, 0), (248044, 52, 9, 0, 2, 1, 2, 0, [2, 50, -1], [11, 248044])),
        "last_one":   (([100, 11, 12, 13], [11, 12, 13, 14], st(max_new=8), 4096, 0), (11, 51, 8, 0, 1, 0, 1, 0, [1, 50, -1], [11])),
    }
    sig = ("%output_capacity: index, %end_token0: index, %end_token1: index, %context_capacity: index, %force_reject: index, %tokens: buffer, %predictions: buffer, "
           "%state: buffer, %verify_control: buffer, %commit_control: buffer, %head_control0: buffer, %head_control1: buffer, %head_control2: buffer, %head_control3: buffer, %output: buffer")
    body = f"kernel.decl @manito_serve_accept() launch({sig})\n"
    for n, ((tok, pred, s, cap, force), _) in cases.items():
        np.save(f"{D}/{n}_tok.npy", np.array(tok, np.int32)); np.save(f"{D}/{n}_pred.npy", np.array(pred, np.int32)); np.save(f"{D}/{n}_state.npy", s)
        fills = "".join(f"  %{v} = check.generate.fill value(0) : tensor<3xi32>\n" for v in ("vc", "cc", "h0", "h1", "h2", "h3"))
        writes = "".join(f'  check.file.write.npy value(%{v}) path("{n}_o_{v}.npy") mode(always) : {ty}\n' for v, ty in
                         (("tok", "tensor<4xi32>"), ("state", "tensor<16xi32>"), ("vc", "tensor<3xi32>"), ("cc", "tensor<3xi32>"), ("h0", "tensor<3xi32>"), ("h3", "tensor<3xi32>"), ("out", "tensor<64xf32>")))
        body += f'''
check.case public @accept_{n} {{
  %cap = check.literal value(64) : index
  %e0 = check.literal value({E}) : index
  %e1 = check.literal value(248044) : index
  %ctx = check.literal value({cap}) : index
  %force = check.literal value({force}) : index
  %tok = check.file.read.npy path("{n}_tok.npy") : tensor<4xi32>
  %pred = check.file.read.npy path("{n}_pred.npy") : tensor<4xi32>
  %state = check.file.read.npy path("{n}_state.npy") : tensor<16xi32>
{fills}  %out = check.generate.fill value(0.0) : tensor<64xf32>
  kernel.launch @manito_serve_accept(%cap, %e0, %e1, %ctx, %force, %tok, %pred, %state, %vc, %cc, %h0, %h1, %h2, %h3, %out) : (index, index, index, index, index, tensor<4xi32>, tensor<4xi32>, tensor<16xi32>, tensor<3xi32>, tensor<3xi32>, tensor<3xi32>, tensor<3xi32>, tensor<3xi32>, tensor<3xi32>, tensor<64xf32>)
{writes}  check.return
}}
'''
    open(f"{D}/test.loom", "w").write(body)
    subprocess.run([f"{B}/loom-link", "--mode=merge", "--to=text", f"--output={D}/linked.loom", f"{D}/test.loom", f"{ROOT}/kernels/serve.loom"], check=True, stdin=subprocess.DEVNULL)
    for n, (_, want) in cases.items():
        o = f"{D}/out_{n}"; os.makedirs(o, exist_ok=True)
        r = subprocess.run([f"{B}/loom-test", f"{D}/linked.loom", "--device=task", f"--case=@accept_{n}", f"--file-output-root={o}"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        try:
            d = json.loads(r.stdout); assert d["failed_sample_count"] == 0 and d["planning_issue_count"] == 0 and d["sample_count"] == 1
            g = lambda s: np.load(glob.glob(f"{o}/**/{n}_o_{s}.npy", recursive=True)[0])  # noqa: E731
            s, log, cc = g("state"), g("out"), g("cc").tolist()
            got = (int(g("tok")[0]), int(s[0]), int(s[1]), int(s[10]), int(s[11]), int(s[7]), int(s[13]), int(s[14]), cc, [int(v) for v in log[8 + 7:8 + int(s[1])]])
            expect(f"accept {n}", got, want)
            if want[6]:   # an active window: the next window's records follow the new position, the result header mirrors the state
                expect(f"accept {n} verify record", g("vc").tolist(), [4, want[1], -1])
                expect(f"accept {n} head positions", [int(g("h0")[0]), int(g("h3")[0])], [want[1], want[1] + 3])   # the other two words are set once by init
                expect(f"accept {n} result header", [int(log[0]), int(log[1]), int(log[6])], [want[2], 3, want[4]])
            print(f"  accept {n:10s} {'ok' if got == want else 'WRONG'}")
        except Exception as e:  # noqa: BLE001
            fails.append(f"accept {n}: no result ({e}) {r.stderr[:300]}")

def resume():
    D = f"{OUT}/resume"; os.makedirs(D, exist_ok=True)
    def st(emitted, max_new, active, reason, flags=0):
        s = np.zeros(16, np.int32); s[0] = 50; s[1] = emitted; s[9] = max_new; s[10] = active; s[11] = reason; s[15] = flags; return s
    # name: (input [L, more, flags, 0], state, token log capacity + 8) -> expected (max new, active, reason, no-speculation switch)
    cases = {"budget":   (([5, 40, 2, 0], st(20, 20, 0, 1), 4104), (60, 1, 0, 0)),
             "nospec":   (([5, 40, 3, 0], st(20, 20, 0, 1), 4104), (60, 1, 0, 1)),
             "eos":      (([5, 40, 2, 0], st(13, 20, 0, 2), 4104), (20, 0, 2, 0)),      # ended with an end token: stays finished
             "context":  (([5, 40, 2, 0], st(20, 900, 0, 3), 4104), (900, 0, 3, 0)),
             "running":  (([5, 40, 2, 0], st(10, 20, 1, 0), 4104), (20, 1, 0, 0)),      # not stopped: nothing changes
             "log_full": (([5, 40, 2, 0], st(20, 20, 0, 1), 58), (50, 1, 0, 0)),        # budget bounded by the token log (58 - 8)
             "no_room":  (([5, 40, 2, 0], st(50, 50, 0, 1), 58), (50, 0, 1, 0))}
    body = "kernel.decl @manito_serve_resume_state() launch(%output_capacity: index, %input: buffer, %state: buffer)\n"
    for n, ((inp, s, cap), _) in cases.items():
        np.save(f"{D}/{n}_in.npy", np.array(inp, np.int32)); np.save(f"{D}/{n}_state.npy", s)
        body += f'''
check.case public @resume_{n} {{
  %cap = check.literal value({cap}) : index
  %in = check.file.read.npy path("{n}_in.npy") : tensor<4xi32>
  %state = check.file.read.npy path("{n}_state.npy") : tensor<16xi32>
  kernel.launch @manito_serve_resume_state(%cap, %in, %state) : (index, tensor<4xi32>, tensor<16xi32>)
  check.file.write.npy value(%state) path("{n}_o_state.npy") mode(always) : tensor<16xi32>
  check.return
}}
'''
    open(f"{D}/test.loom", "w").write(body)
    subprocess.run([f"{B}/loom-link", "--mode=merge", "--to=text", f"--output={D}/linked.loom", f"{D}/test.loom", f"{ROOT}/kernels/serve.loom"], check=True, stdin=subprocess.DEVNULL)
    for n, ((_, s0, _), want) in cases.items():
        o = f"{D}/out_{n}"; os.makedirs(o, exist_ok=True)
        r = subprocess.run([f"{B}/loom-test", f"{D}/linked.loom", "--device=task", f"--case=@resume_{n}", f"--file-output-root={o}"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        try:
            d = json.loads(r.stdout); assert d["failed_sample_count"] == 0 and d["planning_issue_count"] == 0 and d["sample_count"] == 1
            s = np.load(glob.glob(f"{o}/**/{n}_o_state.npy", recursive=True)[0])
            got = (int(s[9]), int(s[10]), int(s[11]), int(s[15]))
            expect(f"resume {n}", got, want); expect(f"resume {n} position and count untouched", [int(s[0]), int(s[1])], [int(s0[0]), int(s0[1])])
            print(f"  resume {n:10s} {'ok' if got == want else 'WRONG'}")
        except Exception as e:  # noqa: BLE001
            fails.append(f"resume {n}: no result ({e}) {r.stderr[:300]}")

def params():
    """Shared weights: the finite service loads the checkpoint once and requires every stage program to use the
    same tensors. A stage that needs fewer must claim the rest (kernels/util.loom manito_claim, zero dispatch)."""
    import struct
    D = f"{OUT}/params"; os.makedirs(D, exist_ok=True); port = 8095
    s = lambda v: struct.pack("<Q", len(v.encode())) + v.encode()  # noqa: E731
    tensors = [("t.one", np.arange(8, dtype="<f4") + 1), ("t.three", np.arange(8, dtype="<f4") + 1000), ("t.two", np.arange(8, dtype="<f4") + 100)]
    h = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1) + s("general.architecture") + struct.pack("<I", 8) + s("test"); off = 0; blobs = b""
    for n, v in tensors:
        h += s(n) + struct.pack("<I", 1) + struct.pack("<Q", v.size) + struct.pack("<I", 0) + struct.pack("<Q", off); blobs += v.tobytes(); off += v.nbytes
    h += b"\0" * ((-len(h)) % 32); open(f"{D}/tiny.gguf", "wb").write(h + blobs)
    kernels = open(f"{ROOT}/tests/serve/params_kernels.loom").read() + open(f"{ROOT}/kernels/util.loom").read()[open(f"{ROOT}/kernels/util.loom").read().index("// Names a parameter tensor"):]
    keys = ["t.one", "t.two", "t.three"]
    claim = ("command.def @claim_all() launch(%parameters: buffer) {\n" + "".join(f'  %p{i} = command.parameter %parameters, "{k}" : view<8xf32>\n  kernel.launch @manito_claim(%p{i}) : (view<8xf32>)\n' for i, k in enumerate(sorted(keys)))
             + "  command.return\n}\n\n")
    def root(name, use, claimed):   # use: (result slot, tensor) pairs
        o = f"command.def public @{name}() launch(%parameters: buffer, %input: buffer, %output: buffer, %store: buffer) {{\n" + ("  command.launch @claim_all(%parameters) : (buffer)\n" if claimed else "")
        for slot, k in use:
            o += f'  %p{slot} = command.parameter %parameters, "{k}" : view<8xf32>\n  %s{slot} = index.constant {slot} : index\n  kernel.launch @p_sum_k(%s{slot}, %p{slot}, %store) : (index, view<8xf32>, buffer)\n'
        return o + "  kernel.launch @p_state_k(%store) : (buffer)\n  command.return\n}\n\n"
    uses = {"v_init": [], "v_prompt": [(3, "t.three")], "v_block": [(4, "t.two"), (5, "t.one")]}   # init uses no tensor at all
    for variant, claimed, want in (("claimed", True, "ready"), ("unclaimed", False, "failed")):
        V = f"{D}/{variant}"; os.makedirs(V, exist_ok=True)
        open(f"{V}/program.loom", "w").write(kernels + (claim if claimed else "") + "".join(root(n, u, claimed) for n, u in uses.items()))
        subprocess.run([sys.executable, "-I", f"{ROOT}/engine/serve/gen_service.py", "--out", V, "--name", "proto", "--stages", ",".join(uses), "--dims", "8", "--state-bytes", "8192", "--state-offset", "4096",
                        "--max-prompt", "8", "--max-blocks", "4", "--max-new", "16", "--epoch-blocks", "1", "--max-epoch-blocks", "4", "--weights", f"{os.path.abspath(D)}/tiny.gguf", "--source", f"{V}/program.loom"], check=True, stdout=subprocess.DEVNULL)
        server = subprocess.Popen([f"{B}/loom-serve", "--device=task", "--pool_backing=fixed", f"--model={V}", f"--listen=127.0.0.1:{port}"], stdout=open(f"{V}/serve.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            state, loom = "waiting", {}
            for _ in range(60):
                try:
                    loom = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/status", timeout=2))["data"][0]["loom"]
                    if loom["registration"] in ("ready", "failed"): state = loom["registration"]; break
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(0.5)
            expect(f"params {variant}: registration", state, want)
            if want == "failed":
                expect("params unclaimed: rejected for its layout", "differ" in json.dumps(loom.get("error")), True)
                print(f"  params {variant:10s} {'ok' if state == want else 'WRONG'} (rejected: {json.dumps(loom.get('error'))[:80]})")
            elif state == "ready":   # prompt runs L - 1 = 1 time, then one block: sums of t.three, t.two, t.one
                got = post(port, [1, 0, 0, 0, 5, 6]); expect("params claimed: values read through the shared weights", got, [0, 0, 0, 8028, 828, 36, 0, 0])
                print(f"  params {variant:10s} {'ok' if got == [0, 0, 0, 8028, 828, 36, 0, 0] else 'WRONG ' + str(got)}")
            else:
                print("  " + json.dumps(loom.get("error"))[:600])
        finally:
            server.terminate(); server.wait(timeout=20)

def cache():
    """Prompt-cache control kernels on the CPU device: probe (does the new request start with the kept context?),
    context bookkeeping, and the state a continuing request starts from."""
    D = f"{OUT}/cache"; os.makedirs(D, exist_ok=True); MAGIC = 1296979249
    def run(name, kernel, sig, args, files, outs):
        """args: list of ('lit', value) or ('npy', array, type); outs: {arg index: type} to write back."""
        body = f"kernel.decl @{kernel}() launch({sig})\n\ncheck.case public @{name} {{\n"; call, types = [], []
        for i, a in enumerate(args):
            if a[0] == "lit":
                body += f"  %a{i} = check.literal value({a[1]}) : index\n"; types.append("index")
            else:
                np.save(f"{D}/{name}_{i}.npy", a[1]); body += f'  %a{i} = check.file.read.npy path("{name}_{i}.npy") : {a[2]}\n'; types.append(a[2])
            call.append(f"%a{i}")
        body += f"  kernel.launch @{kernel}({', '.join(call)}) : ({', '.join(types)})\n"
        for i, ty in outs.items(): body += f'  check.file.write.npy value(%a{i}) path("{name}_o{i}.npy") mode(always) : {ty}\n'
        body += "  check.return\n}\n"
        open(f"{D}/{name}.loom", "w").write(body)
        subprocess.run([f"{B}/loom-link", "--mode=merge", "--to=text", f"--output={D}/{name}_linked.loom", f"{D}/{name}.loom", f"{ROOT}/kernels/serve.loom"], check=True, stdin=subprocess.DEVNULL)
        o = f"{D}/out_{name}"; os.makedirs(o, exist_ok=True)
        r = subprocess.run([f"{B}/loom-test", f"{D}/{name}_linked.loom", "--device=task", f"--case=@{name}", f"--file-output-root={o}"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        try:
            d = json.loads(r.stdout); assert d["failed_sample_count"] == 0 and d["planning_issue_count"] == 0 and d["sample_count"] == 1
            return {i: np.load(glob.glob(f"{o}/**/{name}_o{i}.npy", recursive=True)[0]) for i in outs}
        except Exception as e:  # noqa: BLE001
            fails.append(f"cache {name}: no result ({e}) {r.stderr[:300]}"); return None
    i32 = lambda v, n: np.array(list(v) + [0] * (n - len(v)), np.int32)  # noqa: E731
    MP, CAP = 12, 16                                    # input = 4 header words + 12 ids; context of 16 positions
    old = [11, 12, 13, 14, 15, 21, 22]                  # context positions 0..6; P = 6 is the newest committed token
    def state(p): s = np.zeros(16, np.int32); s[0] = p; return s
    psig = "%max_prompt: index, %context_capacity: index, %input: buffer, %state: buffer, %context: buffer, %probe: buffer"
    probes = {"match_longer": ([9, 50, 0, 0] + old + [31, 32], state(6), old, [0, 0, 1, MAGIC], 1),
              "match_exact": ([7, 50, 0, 0] + old, state(6), old, [0, 0, 1, MAGIC], 1),
              "token_differs": ([9, 50, 0, 0] + old[:3] + [99] + old[4:] + [31, 32], state(6), old, [0, 0, 1, MAGIC], 0),
              "pending_differs": ([9, 50, 0, 0] + old[:6] + [99, 31, 32], state(6), old, [0, 0, 1, MAGIC], 0),
              "shorter": ([5, 50, 0, 0] + old[:5], state(6), old, [0, 0, 1, MAGIC], 0),
              "unsealed": ([9, 50, 0, 0] + old + [31, 32], state(6), old, [0, 0, 0, MAGIC], 0),
              "no_magic": ([9, 50, 0, 0] + old + [31, 32], state(6), old, [0, 0, 1, 7], 0),
              "switched_off": ([9, 50, 8, 0] + old + [31, 32], state(6), old, [0, 0, 1, MAGIC], 0)}
    for n, (inp, st, ctx, pr, want) in probes.items():
        r = run(f"probe_{n}", "manito_serve_probe", psig, [("lit", MP), ("lit", CAP), ("npy", i32(inp, 16), "tensor<16xi32>"), ("npy", st, "tensor<16xi32>"), ("npy", i32(ctx, 16), "tensor<16xi32>"), ("npy", i32(pr, 4), "tensor<4xi32>")], None, {5: "tensor<4xi32>"})
        if r is not None:
            got = [int(r[5][0]), int(r[5][1])]; expect(f"cache probe {n}", got, [want, 6]); print(f"  cache probe {n:16s} {'ok' if got == [want, 6] else 'WRONG ' + str(got)}")
    r = run("context_init", "manito_serve_context_init", "%max_prompt: index, %context_capacity: index, %input: buffer, %context: buffer, %probe: buffer",
            [("lit", MP), ("lit", CAP), ("npy", i32([5, 50, 0, 0, 11, 12, 13, 14, 15], 16), "tensor<16xi32>"), ("npy", i32([7] * 16, 16), "tensor<16xi32>"), ("npy", i32([1, 9, 1, 0], 4), "tensor<4xi32>")], None, {3: "tensor<16xi32>", 4: "tensor<4xi32>"})
    if r is not None:
        got = (r[3][:7].tolist(), r[4].tolist()); want = ([11, 12, 13, 14, 15, 7, 7], [0, 9, 0, MAGIC]); expect("cache context_init", got, want); print(f"  cache context_init          {'ok' if got == want else 'WRONG ' + str(got)}")
    esig = ("%max_prompt: index, %context_capacity: index, %input: buffer, %state: buffer, %control: buffer, %verify_control: buffer, %commit_control: buffer, %head_control0: buffer, %head_control1: buffer, "
            "%head_control2: buffer, %head_control3: buffer, %current_token: buffer, %verify_tokens: buffer, %context: buffer, %probe: buffer")
    z3 = lambda: ("npy", np.zeros(3, np.int32), "tensor<3xi32>")  # noqa: E731
    r = run("extend", "manito_serve_extend_state", esig, [("lit", MP), ("lit", CAP), ("npy", i32([9, 50, 1, 0] + old + [31, 32], 16), "tensor<16xi32>"), ("npy", state(6) + 5, "tensor<16xi32>"), z3(), z3(), z3(), z3(), z3(), z3(), z3(),
                                                         ("npy", np.zeros(1, np.int32), "tensor<1xi32>"), ("npy", np.zeros(4, np.int32), "tensor<4xi32>"), ("npy", i32(old, 16), "tensor<16xi32>"), ("npy", i32([1, 6, 1, MAGIC], 4), "tensor<4xi32>")],
            None, {3: "tensor<16xi32>", 4: "tensor<3xi32>", 5: "tensor<3xi32>", 6: "tensor<3xi32>", 7: "tensor<3xi32>", 10: "tensor<3xi32>", 11: "tensor<1xi32>", 12: "tensor<4xi32>", 13: "tensor<16xi32>", 14: "tensor<4xi32>"})
    if r is not None:
        s = r[3]
        got = dict(position=int(s[0]), emitted=int(s[1]), consumed=int(s[8]), max_new=int(s[9]), active=int(s[10]), length=int(s[12]), no_spec=int(s[15]), control=r[4].tolist(), verify=r[5].tolist(), commit=r[6].tolist(),
                   head0=r[7].tolist(), head3=r[10].tolist(), current=int(r[11][0]), row0=int(r[12][0]), context=r[13][:10].tolist(), probe=r[14].tolist())
        want = dict(position=8, emitted=0, consumed=6, max_new=50, active=1, length=9, no_spec=1, control=[6, 1, -1], verify=[4, 8, -1], commit=[0, 8, -1], head0=[8, 1, -1], head3=[11, 1, -1], current=22, row0=32,
                    context=old + [31, 32, 0], probe=[0, 6, 0, MAGIC])
        expect("cache extend_state", got, want); print(f"  cache extend_state          {'ok' if got == want else 'WRONG'}")
    st = np.zeros(16, np.int32); st[0] = 10; st[1] = 5; st[13] = 2
    log = np.zeros(64, np.float32); log[8:13] = [1, 2, 3, 41, 42]
    r = run("append", "manito_serve_context_append", "%output_capacity: index, %context_capacity: index, %state: buffer, %result: buffer, %context: buffer",
            [("lit", 64), ("lit", CAP), ("npy", st, "tensor<16xi32>"), ("npy", log, "tensor<64xf32>"), ("npy", i32([7] * 16, 16), "tensor<16xi32>")], None, {4: "tensor<16xi32>"})
    if r is not None:
        got = r[4].tolist(); want = [7] * 9 + [41, 42] + [7] * 5; expect("cache context_append", got, want); print(f"  cache context_append        {'ok' if got == want else 'WRONG ' + str(got)}")
    r = run("seal", "manito_serve_seal", "%probe: buffer", [("npy", i32([0, 6, 0, MAGIC], 4), "tensor<4xi32>")], None, {0: "tensor<4xi32>"})
    if r is not None:
        got = r[0].tolist(); expect("cache seal", got, [0, 6, 1, MAGIC]); print(f"  cache seal                  {'ok' if got == [0, 6, 1, MAGIC] else 'WRONG ' + str(got)}")

def post(port, row, timeout=60):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/embeddings", json.dumps({"model": "proto", "input": [row]}).encode(), {"content-type": "application/json"})
    try:
        return [int(v) for v in json.load(urllib.request.urlopen(req, timeout=timeout))["data"][0]["embedding"]]
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code}"

def proto():
    D = f"{OUT}/proto"; os.makedirs(D, exist_ok=True); port = 8091
    subprocess.run([sys.executable, "-I", f"{ROOT}/engine/serve/gen_service.py", "--out", D, "--name", "proto", "--stages", "proto_init,proto_prompt,proto_block,proto_resume,proto_prompt4", "--dims", "8",
                    "--state-bytes", "8192", "--more-roots", "8192", "--state-offset", "4096", "--max-prompt", "64", "--max-blocks", "12", "--max-new", "512", "--epoch-blocks", "2", "--max-epoch-blocks", "16",
                    "--min-tokens-per-block", "6", "--prompt-groups", "4", "--source", f"{ROOT}/tests/serve/proto.loom"], check=True, stdout=subprocess.DEVNULL)
    server = subprocess.Popen([f"{B}/loom-serve", "--device=task", "--pool_backing=fixed", f"--model={D}", f"--listen=127.0.0.1:{port}"], stdout=open(f"{D}/serve.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    try:
        state = "waiting"; loom = {}
        for _ in range(60):
            try:
                loom = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/status", timeout=2))["data"][0]["loom"]
                if loom["registration"] in ("ready", "failed"): state = loom["registration"]; break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)
        expect("proto service registration", state, "ready")
        if state != "ready": print("  " + json.dumps(loom.get("error"))[:1500]); return
        # request [max_new, flags, epoch_blocks, fixed_blocks, ids...] -> [init count, prompt steps, blocks run, L, max_new, emitted, flags, windows that ran]
        # a block = 2 windows of 3 tokens; the service is built with 2 blocks per epoch and "at least 6 tokens per active block"
        first = ([20, 0, 0, 0, 11, 12, 13], [1, 2, 4, 3, 20, 20, 0, 7])                # 2 epochs of 2 blocks; the 8th window is gated off on the device
        checks = [first,
                  ([20, 0, 1, 0, 11, 12, 13], [1, 2, 4, 3, 20, 20, 0, 7]),             # the same request in epochs of one block
                  ([9, 0, 16, 0, 11], [1, 0, 2, 1, 9, 9, 0, 3]),                       # big epochs are clamped to what the token budget can need; one-token prompt
                  ([20, 0, 0, 1, 11, 12], [1, 1, 1, 2, 20, 6, 0, 2]),                  # exactly one block, then return unfinished
                  ([5, 0, 4, 10, 11], [1, 0, 10, 1, 5, 5, 0, 2]),                      # exactly 10 blocks although the device finished in the first
                  ([20, 1, 0, 0, 11], [1, 0, 12, 1, 20, 0, 1, 24]),                    # a device that never finishes: stopped by --max-blocks
                  ([9, 0, 0, 0] + [11] * 7, [1, 6, 2, 7, 9, 9, 0, 3]),                   # 6 prompt steps = one group of four + two singles
                  ([9, 0, 0, 0] + [11] * 9, [1, 8, 2, 9, 9, 9, 0, 3]),                   # 8 prompt steps = two groups of four
                  first,                                                               # nothing left over from the other requests
                  ([10, 2, 0, 0, 11], [1, 2, 6, 3, 30, 30, 0, 11]),                    # continue it: 10 more tokens on the kept state, no init, no prompt
                  ([4, 2, 1, 0, 11], [1, 2, 7, 3, 34, 34, 0, 13])]                     # and again
        for row, want in checks:
            got = post(port, row); expect(f"proto request {row}", got, want); print(f"  proto {str(row):30s} {'ok' if got == want else 'WRONG ' + str(got)}")
        for row in ([0, 0, 0, 0, 11], [513, 0, 0, 0, 11], [8, 4, 0, 0, 11], [8, 0, 17, 0, 11], [8, 0, 0, 13, 11], [8, 0, 0, 0], [8, 0, 0, 0, 248320], [8, 0, 0, 0] + [5] * 65):
            got = post(port, row); ok = isinstance(got, str); print(f"  proto rejects {str(row)[:30]:30s} {'ok' if ok else 'ACCEPTED'}")
            if not ok: fails.append(f"proto accepted invalid request {row[:6]}")
        got = post(port, first[0]); expect("proto after rejected requests", got, first[1])
    finally:
        server.terminate(); server.wait(timeout=20)

def proto_cache():
    """Service glue with the prompt-cache flow on the CPU device: probe epoch first, then either init or extend."""
    D = f"{OUT}/proto_cache"; os.makedirs(D, exist_ok=True); port = 8091
    subprocess.run([sys.executable, "-I", f"{ROOT}/engine/serve/gen_service.py", "--out", D, "--name", "proto", "--stages", "proto_init_cache,proto_prompt,proto_block,proto_resume,proto_prompt4", "--dims", "8",
                    "--state-bytes", "8192", "--more-roots", "8192", "--state-offset", "4096", "--max-prompt", "64", "--max-blocks", "12", "--max-new", "512", "--epoch-blocks", "2", "--max-epoch-blocks", "16",
                    "--min-tokens-per-block", "6", "--prompt-groups", "4", "--cache-stages", "proto_probe,proto_extend,proto_seal", "--probe-offset", "4224", "--source", f"{ROOT}/tests/serve/proto.loom"], check=True, stdout=subprocess.DEVNULL)
    server = subprocess.Popen([f"{ROOT}/tools/memrun.sh", "2G", f"{B}/loom-serve", "--device=task", "--pool_backing=fixed", f"--model={D}", f"--listen=127.0.0.1:{port}"], stdout=open(f"{D}/serve.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    try:
        state, loom = "waiting", {}
        for _ in range(60):
            try:
                loom = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/status", timeout=2))["data"][0]["loom"]
                if loom["registration"] in ("ready", "failed"): state = loom["registration"]; break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)
        expect("proto_cache service registration", state, "ready")
        if state != "ready": print("  " + json.dumps(loom.get("error"))[:1500]); return
        # result: [init count, prompt steps (kept on the second root, cleared only by init), blocks run, L, max_new, emitted, flags, windows that ran]
        checks = [([6, 0, 0, 0, 11, 12, 13], [1, 2, 1, 3, 6, 6, 0, 2], "fresh model: nothing kept, full init (2 prompt steps)"),
                  ([6, 0, 0, 0, 11, 12, 13, 14, 15], [1, 4, 2, 5, 6, 6, 0, 4], "same start, longer: continues - no init, only the 2 new prompt steps (2 + 2), blocks and windows keep counting"),
                  ([6, 0, 0, 0, 11, 12, 13, 14, 15], [1, 4, 3, 5, 6, 6, 0, 6], "same prompt again: continues with 0 prompt steps"),
                  ([6, 8, 0, 0, 11, 12, 13, 14, 15, 16], [1, 5, 12, 6, 6, 0, 8, 24], "cache switched off by the request: full init (5 prompt steps); any flag makes this toy silent, so the block guard ends it"),
                  ([6, 0, 0, 0, 21, 12, 13], [1, 2, 1, 3, 6, 6, 0, 2], "different first token: full init"),
                  ([6, 0, 0, 0, 21, 12], [1, 1, 1, 2, 6, 6, 0, 2], "shorter than the kept prompt: full init")]
        for row, want, why in checks:
            got = post(port, row); expect(f"proto_cache {why}", got, want); print(f"  proto_cache {'ok' if got == want else 'WRONG ' + str(got)}: {why}")
    finally:
        server.terminate(); server.wait(timeout=20)   # tools/memrun.sh execs the server, so this PID is the server itself

{"accept": accept, "resume": resume, "cache": cache, "proto": proto, "proto_cache": proto_cache, "params": params}[sys.argv[1]]()
if fails:
    print("FAILED:"); [print("  " + f) for f in fails]; sys.exit(1)
