#!/usr/bin/env python3
"""CPU-device tests of kernels/window.loom (wide verification windows): acceptance for 8 rows, the copy-source
search and plan, the window records.  No GPU.  usage: python3 -I tests/test_window.py <out dir>"""
import glob, json, os, subprocess, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = f"{ROOT}/third_party/loom-venv/bin"
OUT = sys.argv[1]; E = 248046
fails = []
def expect(name, got, want):
    ok = got == want
    if not ok: fails.append(f"{name}: got {got}, want {want}")
    print(f"  {'ok   ' if ok else 'WRONG'} {name}")

def run(D, name, text, cases):
    os.makedirs(D, exist_ok=True)
    open(f"{D}/{name}.loom", "w").write(text)
    subprocess.run([f"{B}/loom-link", "--mode=merge", "--to=text", f"--output={D}/{name}_linked.loom", f"{D}/{name}.loom", f"{ROOT}/kernels/window.loom"], check=True, stdin=subprocess.DEVNULL)
    res = {}
    for n in cases:
        o = f"{D}/out_{name}_{n}"; os.makedirs(o, exist_ok=True)
        r = subprocess.run([f"{B}/loom-test", f"{D}/{name}_linked.loom", "--device=task", f"--case=@{name}_{n}", f"--file-output-root={o}"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        try:
            d = json.loads(r.stdout); assert d["failed_sample_count"] == 0 and d["planning_issue_count"] == 0 and d["sample_count"] == 1, r.stdout[:300]
            res[n] = lambda s, o=o, n=n: np.load(glob.glob(f"{o}/**/{n}_o_{s}.npy", recursive=True)[0])
        except Exception as e:  # noqa: BLE001
            fails.append(f"{name} {n}: no result ({str(e)[:80]}) {r.stderr[:240]}"); print(f"  NO RESULT {name} {n}")
    return res

def st(pos=50, emitted=7, max_new=100, active=1, flags=0):
    s = np.zeros(32, np.int32); s[0] = pos; s[1] = emitted; s[2] = 2; s[9] = max_new; s[10] = active; s[12] = 10; s[15] = flags; s[16] = 1; return s

def streak(s, n=2):
    s[19] = n; return s

def need(s, n):
    s[26] = n; return s

def accept16():
    """Big window of 16 rows: statistics in words 24 / 25, the back-off of the streak it needs."""
    D = f"{OUT}/accept16"; os.makedirs(D, exist_ok=True)
    T = [100] + list(range(11, 26)); P = list(range(11, 27))
    bad = list(P); bad[3] = 999                     # only three drafts match: 4 tokens of 16
    cases = {"paid": ((T, P, streak(st(), 2)), (16, 3, 2, 1, 16)), "failed": ((T, bad, streak(st(), 2)), (4, 0, 4, 1, 4)), "failed_again": ((T, bad, need(streak(st(), 4), 4)), (4, 0, 8, 1, 4))}
    sig = "%output_capacity: index, %end_token0: index, %end_token1: index, %context_capacity: index, %force_reject: index, %window_room: index, %stat_slot: index, %tokens: buffer, %predictions: buffer, %state: buffer, %commit_control: buffer, %output: buffer"
    body = f"kernel.decl @manito_window_accept16() launch({sig})\n"
    for n, ((tok, pred, s), _) in cases.items():
        np.save(f"{D}/{n}_tok.npy", np.array(tok, np.int32)); np.save(f"{D}/{n}_pred.npy", np.array(pred, np.int32)); np.save(f"{D}/{n}_state.npy", s)
        body += f'''
check.case public @accept16_{n} {{
  %cap = check.literal value(64) : index
  %e0 = check.literal value({E}) : index
  %e1 = check.literal value(248044) : index
  %ctx = check.literal value(4096) : index
  %force = check.literal value(0) : index
  %room = check.literal value(12) : index
  %stat = check.literal value(60) : index
  %tok = check.file.read.npy path("{n}_tok.npy") : tensor<16xi32>
  %pred = check.file.read.npy path("{n}_pred.npy") : tensor<16xi32>
  %state = check.file.read.npy path("{n}_state.npy") : tensor<32xi32>
  %cc = check.generate.fill value(0) : tensor<3xi32>
  %out = check.generate.fill value(0.0) : tensor<64xf32>
  kernel.launch @manito_window_accept16(%cap, %e0, %e1, %ctx, %force, %room, %stat, %tok, %pred, %state, %cc, %out) : (index, index, index, index, index, index, index, tensor<16xi32>, tensor<16xi32>, tensor<32xi32>, tensor<3xi32>, tensor<64xf32>)
  check.file.write.npy value(%state) path("{n}_o_state.npy") mode(always) : tensor<32xi32>
  check.file.write.npy value(%out) path("{n}_o_out.npy") mode(always) : tensor<64xf32>
  check.return
}}
'''
    res = run(D, "accept16", body, cases)
    for n, (_, (emitted, streak_after, need_after, bigs, big_tokens)) in cases.items():
        if n not in res: continue
        s, log = res[n]("state"), res[n]("out")
        expect(f"accept16 {n}: tokens emitted, streak, streak needed next, big-window statistics (state and result)",
               [int(s[13]), int(s[19]), int(s[26]), int(s[24]), int(s[25]), int(log[60]), int(log[61]), int(s[17])], [emitted, streak_after, need_after, bigs, big_tokens, bigs, big_tokens, 0])

def accept():
    D = f"{OUT}/accept8"; os.makedirs(D, exist_ok=True)
    T = [100, 11, 12, 13, 14, 15, 16, 17]
    # name: (tokens, predictions, state, context capacity, force) -> (next row 0, position, emitted, active, reason, carry row, window emitted, histogram bucket hit, commit record, new tokens, wide windows, wide tokens)
    cases = {
        "all":      ((T, [11, 12, 13, 14, 15, 16, 17, 18], st(), 4096, 0), (18, 58, 15, 1, 0, 7, 8, 3, [8, 50, -1], [11, 12, 13, 14, 15, 16, 17, 18], 1, 8)),
        "five":     ((T, [11, 12, 13, 14, 99, 16, 17, 18], st(), 4096, 0), (99, 55, 12, 1, 0, 4, 5, 3, [5, 50, -1], [11, 12, 13, 14, 99], 1, 5)),
        "two":      ((T, [11, 77, 13, 14, 15, 16, 17, 18], st(), 4096, 0), (77, 52, 9, 1, 0, 1, 2, 1, [2, 50, -1], [11, 77], 1, 2)),
        "budget":   ((T, [11, 12, 13, 14, 15, 16, 17, 18], st(max_new=10), 4096, 0), (13, 53, 10, 0, 1, 2, 3, 3, [3, 50, -1], [11, 12, 13], 1, 3)),
        "eos":      (([100, 11, 12, E, 14, 15, 16, 17], [11, 12, E, 14, 15, 16, 17, 18], st(), 4096, 0), (E, 53, 10, 0, 2, 2, 3, 3, [3, 50, -1], [11, 12, E], 1, 3)),
        "eos_far":  ((T, [11, 12, 13, 14, 15, 16, E, 18], st(), 4096, 0), (E, 57, 14, 0, 2, 6, 7, 3, [7, 50, -1], [11, 12, 13, 14, 15, 16, E], 1, 7)),
        "context":  ((T, [11, 12, 13, 14, 15, 16, 17, 18], st(), 64, 0), (18, 58, 15, 0, 3, 7, 8, 3, [8, 50, -1], [11, 12, 13, 14, 15, 16, 17, 18], 1, 8)),
        "context_last": ((T, [11, 12, 13, 14, 15, 16, 17, 18], st(pos=52), 64, 0), (18, 60, 15, 0, 3, 7, 8, 3, [8, 52, -1], [11, 12, 13, 14, 15, 16, 17, 18], 1, 8)),   # the latest start a still-active request can have (64 - 12)
        "context_go":   ((T, [11, 77, 13, 14, 15, 16, 17, 18], st(pos=50), 64, 0), (77, 52, 9, 1, 0, 1, 2, 1, [2, 50, -1], [11, 77], 1, 2)),   # 52 + 12 = 64: still room for one more window
        "forced":   ((T, [11, 12, 13, 14, 15, 16, 17, 18], st(flags=1), 4096, 0), (11, 51, 8, 1, 0, 0, 1, 0, [1, 50, -1], [11], 1, 1)),
        "inactive": ((T, [11, 12, 13, 14, 15, 16, 17, 18], st(active=0), 4096, 0), (100, 50, 7, 0, 0, 0, 0, -1, [0, 0, 0], [], 0, 0)),
    }
    sig = "%output_capacity: index, %end_token0: index, %end_token1: index, %context_capacity: index, %force_reject: index, %window_room: index, %stat_slot: index, %tokens: buffer, %predictions: buffer, %state: buffer, %commit_control: buffer, %output: buffer"
    body = f"kernel.decl @manito_window_accept8() launch({sig})\n"
    for n, ((tok, pred, s, cap, force), _) in cases.items():
        np.save(f"{D}/{n}_tok.npy", np.array(tok, np.int32)); np.save(f"{D}/{n}_pred.npy", np.array(pred, np.int32)); np.save(f"{D}/{n}_state.npy", s)
        writes = "".join(f'  check.file.write.npy value(%{v}) path("{n}_o_{v}.npy") mode(always) : {ty}\n' for v, ty in
                         (("tok", "tensor<8xi32>"), ("state", "tensor<32xi32>"), ("cc", "tensor<3xi32>"), ("out", "tensor<64xf32>")))
        body += f'''
check.case public @accept8_{n} {{
  %cap = check.literal value(64) : index
  %e0 = check.literal value({E}) : index
  %e1 = check.literal value(248044) : index
  %ctx = check.literal value({cap}) : index
  %force = check.literal value({force}) : index
  %room = check.literal value(12) : index
  %stat = check.literal value(62) : index
  %tok = check.file.read.npy path("{n}_tok.npy") : tensor<8xi32>
  %pred = check.file.read.npy path("{n}_pred.npy") : tensor<8xi32>
  %state = check.file.read.npy path("{n}_state.npy") : tensor<32xi32>
  %cc = check.generate.fill value(0) : tensor<3xi32>
  %out = check.generate.fill value(0.0) : tensor<64xf32>
  kernel.launch @manito_window_accept8(%cap, %e0, %e1, %ctx, %force, %room, %stat, %tok, %pred, %state, %cc, %out) : (index, index, index, index, index, index, index, tensor<8xi32>, tensor<8xi32>, tensor<32xi32>, tensor<3xi32>, tensor<64xf32>)
{writes}  check.return
}}
'''
    res = run(D, "accept8", body, cases)
    for n, (_, want) in cases.items():
        if n not in res: continue
        g = res[n]; s, log = g("state"), g("out")
        bucket = next((b for b in range(4) if int(s[3 + b]) == 1), -1)
        got = (int(g("tok")[0]), int(s[0]), int(s[1]), int(s[10]), int(s[11]), int(s[7]), int(s[13]), bucket, g("cc").tolist(), [int(v) for v in log[8 + 7:8 + int(s[1])]], int(s[17]), int(s[18]))
        expect(f"accept8 {n}", got, want)
        cap_n = cases[n][0][3]
        if want[6]:
            # CONTEXT END invariants: whatever the window emitted, the three draft steps that follow (positions new .. new + 2)
            # stay below the capacity; and a request that stays active has room for a full wide window plus those drafts
            expect(f"accept8 {n}: drafts after this window stay inside the context", int(s[0]) + 2 < cap_n, True)
            if int(s[10]): expect(f"accept8 {n}: an active request has room for another wide window and its drafts", int(s[0]) + 8 + 2 < cap_n, True)
            expect(f"accept8 {n}: streak counts wide windows whose drafts were all accepted", int(s[19]), 1 if want[6] == 8 else 0)
            expect(f"accept8 {n}: next kind cleared, result header and wide statistics mirrored", [int(s[16]), int(log[0]), int(log[6]), int(log[62]), int(log[63])], [0, want[2], want[4], want[10], want[11]])

def plan():
    D = f"{OUT}/plan"; os.makedirs(D, exist_ok=True)
    CAP = 128
    def ctx(tokens):
        c = np.full(CAP, 900, np.int32); c[:len(tokens)] = tokens; return c
    base = [5, 6, 7, 8, 1, 2, 3, 4, 21, 22, 23, 24, 25, 26, 27, 9, 9, 1, 2, 3, 4]          # p = 20; earlier "1 2 3 4" ends at j = 7
    twice = [1, 2, 3, 4, 21, 22, 23, 31, 32, 33, 34, 1, 2, 3, 4, 21, 22, 23, 41, 42, 43, 44, 9, 1, 2, 3, 4]   # p = 26; sources end at 3 and 14
    run20 = [1, 2, 3, 4] + list(range(21, 41)) + [9, 1, 2, 3, 4]                              # p = 28; source j = 3 with 20 tokens after it
    def tok(d): return np.array([4] + d + [0] * 60, np.int32)
    # name: (context, state, tokens) -> (next kind, tokens[4..] the plan must write, or None)
    cases = {
        "found":     ((ctx(base), st(pos=20, emitted=0), tok([21, 22, 23])), (1, [24, 25, 26, 27])),
        "disagree":  ((ctx(base), st(pos=20, emitted=0), tok([21, 22, 99])), (0, None)),
        "latest":    ((ctx(twice), st(pos=26, emitted=0), tok([21, 22, 23])), (1, [41, 42, 43, 44])),
        "fits":      ((ctx(base[:4] + [1, 2, 3, 4, 21, 22, 23, 24, 1, 2, 3, 4]), st(pos=15, emitted=0), tok([21, 22, 23])), (1, [24, 1, 2, 3])),   # the source run ends exactly one before the newest token
        "too_close": ((ctx(base[:4] + [1, 2, 3, 4, 21, 22, 1, 2, 3, 4]), st(pos=13, emitted=0), tok([21, 22, 1])), (0, None)),   # the source run would pass the newest token
        "inactive":  ((ctx(base), st(pos=20, emitted=0, active=0), tok([21, 22, 23])), (0, None)),
        "no_spec":   ((ctx(base), st(pos=20, emitted=0, flags=1), tok([21, 22, 23])), (0, None)),
        "budget":    ((ctx(base), st(pos=20, emitted=96), tok([21, 22, 23])), (0, None)),
        "no_room":   ((ctx(base + [900] * 100 + [1, 2, 3, 4]), st(pos=124, emitted=0), tok([21, 22, 23])), (0, None)),   # 124 + 8 > 128
        "start":     ((ctx([1, 2, 3]), st(pos=2, emitted=0), tok([21, 22, 23])), (0, None)),
        # BIG windows (rows2 = 16): only in a streak, with a source run of 15 tokens, room for 16 + 4 positions and budget beyond a wide window
        "big":           ((ctx(run20), streak(st(pos=28, emitted=0)), tok([21, 22, 23])), (2, list(range(24, 36)))),
        "big_no_streak": ((ctx(run20), st(pos=28, emitted=0), tok([21, 22, 23])), (1, [24, 25, 26, 27])),
        "big_streak_1":  ((ctx(run20), streak(st(pos=28, emitted=0), 1), tok([21, 22, 23])), (1, [24, 25, 26, 27])),   # one full wide window is not enough
        "big_streak_5":  ((ctx(run20), streak(st(pos=28, emitted=0), 5), tok([21, 22, 23])), (2, list(range(24, 36)))),
        "big_backoff_no":  ((ctx(run20), need(streak(st(pos=28, emitted=0), 5), 8), tok([21, 22, 23])), (1, [24, 25, 26, 27])),   # after a failed big window the need was raised to 8
        "big_backoff_yes": ((ctx(run20), need(streak(st(pos=28, emitted=0), 8), 8), tok([21, 22, 23])), (2, list(range(24, 36)))),
        "big_short_run": ((ctx(base), streak(st(pos=20, emitted=0)), tok([21, 22, 23])), (1, [24, 25, 26, 27])),                 # j + 16 > p + 1: wide only
        "big_budget":    ((ctx(run20), streak(st(pos=28, emitted=92)), tok([21, 22, 23])), (1, [24, 25, 26, 27])),              # 8 tokens of budget left: wide only
        "big_no_room":   ((ctx([900] * 85 + run20), streak(st(pos=113, emitted=0)), tok([21, 22, 23])), (1, [24, 25, 26, 27])),   # 113 + 16 + 4 > 128, but 113 + 8 fits
    }
    sig = "%context_capacity: index, %rows: index, %state: buffer, %tokens: buffer, %context: buffer, %scan: buffer"
    sig2 = "%context_capacity: index, %rows: index, %rows2: index, %state: buffer, %tokens: buffer, %context: buffer, %scan: buffer"
    body = f"kernel.decl @manito_window_scan() launch({sig})\n\nkernel.decl @manito_window_plan() launch({sig2})\n"
    for n, ((c, s, t), _) in cases.items():
        np.save(f"{D}/{n}_ctx.npy", c); np.save(f"{D}/{n}_state.npy", s); np.save(f"{D}/{n}_tok.npy", t)
        ty = f"tensor<32xi32>, tensor<64xi32>, tensor<{CAP}xi32>, tensor<128xi32>"
        body += f'''
check.case public @plan_{n} {{
  %cap = check.literal value({CAP}) : index
  %rows = check.literal value(8) : index
  %rows2 = check.literal value(16) : index
  %state = check.file.read.npy path("{n}_state.npy") : tensor<32xi32>
  %tok = check.file.read.npy path("{n}_tok.npy") : tensor<64xi32>
  %ctx = check.file.read.npy path("{n}_ctx.npy") : tensor<{CAP}xi32>
  %scan = check.generate.fill value(7) : tensor<128xi32>
  kernel.launch @manito_window_scan(%cap, %rows, %state, %tok, %ctx, %scan) : (index, index, {ty})
  kernel.launch @manito_window_plan(%cap, %rows, %rows2, %state, %tok, %ctx, %scan) : (index, index, index, {ty})
  check.file.write.npy value(%state) path("{n}_o_state.npy") mode(always) : tensor<32xi32>
  check.file.write.npy value(%tok) path("{n}_o_tok.npy") mode(always) : tensor<64xi32>
  check.return
}}
'''
    res = run(D, "plan", body, cases)
    for n, ((c, s, t), (kind, extra)) in cases.items():
        if n not in res: continue
        g = res[n]; so, to = g("state"), g("tok")
        expect(f"plan {n}: next window kind", int(so[16]), kind)
        want = [int(v) for v in t[:4]] + (extra if extra else []); want += [int(v) for v in t[len(want):16]]
        expect(f"plan {n}: tokens", [int(v) for v in to[:16]], want)
        expect(f"plan {n}: nothing else in the state changed", [int(v) for v in so[:16]] + [int(so[19])], [int(v) for v in s[:16]] + [int(s[19])])

def records():
    D = f"{OUT}/records"; os.makedirs(D, exist_ok=True)
    np.save(f"{D}/a_state.npy", st(pos=123))
    # name: (position, rows, capacity) -> (pass base, row positions): never outside the context
    cases = {"a": (123, 8, 4096), "end8": (4090, 8, 4096), "end4": (4094, 4, 4096), "at_capacity": (4096, 4, 4096), "beyond": (5000, 8, 4096), "negative": (-3, 4, 4096)}
    body = "kernel.decl @manito_window_records() launch(%rows: index, %context_capacity: index, %state: buffer, %rows_control: buffer, %heads: buffer)\n"
    for n, (pos, rows, cap) in cases.items():
        np.save(f"{D}/{n}_state.npy", st(pos=pos))
        body += f'''
check.case public @records_{n} {{
  %rows = check.literal value({rows}) : index
  %cap = check.literal value({cap}) : index
  %state = check.file.read.npy path("{n}_state.npy") : tensor<32xi32>
  %rc = check.generate.fill value(0) : tensor<3xi32>
  %heads = check.generate.fill value(0) : tensor<8192xi32>
  kernel.launch @manito_window_records(%rows, %cap, %state, %rc, %heads) : (index, index, tensor<32xi32>, tensor<3xi32>, tensor<8192xi32>)
  check.file.write.npy value(%rc) path("{n}_o_rc.npy") mode(always) : tensor<3xi32>
  check.file.write.npy value(%heads) path("{n}_o_heads.npy") mode(always) : tensor<8192xi32>
  check.return
}}
'''
    res = run(D, "records", body, cases)
    for n, (pos, rows, cap) in cases.items():
        if n not in res: continue
        g = res[n]; h = g("heads").reshape(8, 1024); base = min(max(pos, 0), cap - rows)
        expect(f"records {n}: pass record inside the context", g("rc").tolist(), [rows, base, -1])
        expect(f"records {n}: one NextN record per row, every position below the capacity", [h[r, :3].tolist() for r in range(rows)], [[min(base + r, cap - 1), 1, -1] for r in range(rows)])

accept(); accept16(); plan(); records()
if fails:
    print("FAILED:\n  " + "\n  ".join(fails)); sys.exit(1)
print("window kernels: all checks passed")
