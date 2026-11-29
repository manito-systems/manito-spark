#!/usr/bin/env python3
"""Print the .loom source closure of hrx-loom-library Bazel labels (crude BUILD.bazel reader,
enough for loom_kernel_library / loom_library style rules: srcs + deps).
usage: python3 -I tools/loom_deps.py //pkg:name [//pkg:name ...]   -> space-separated paths"""
import os, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "src", "hrx-loom-library")


def rule(label):
    pkg, name = label.lstrip("/").split(":") if ":" in label else (label.lstrip("/"), label.rsplit("/", 1)[-1])
    txt = open(os.path.join(ROOT, pkg, "BUILD.bazel")).read()
    m = re.search(r'\(\s*name = "%s",(.*?)\n\)' % re.escape(name), txt, re.S)
    if not m:
        raise SystemExit(f"rule not found: {label}")
    body = m.group(1)
    def lst(key):
        mm = re.search(key + r" = \[(.*?)\]", body, re.S)
        return re.findall(r'"([^"]+)"', mm.group(1)) if mm else []
    srcs = [os.path.join(pkg, s) for s in lst("srcs") if s.endswith(".loom") and not s.startswith("//")]
    deps = [d if d.startswith("//") else "//" + pkg + d for d in lst("deps") if not d.startswith("@")]
    return srcs, deps


seen, files = [], []
def walk(label):
    if label in seen:
        return
    seen.append(label)
    s, d = rule(label)
    files.extend(s)
    for x in d:
        walk(x)

for l in sys.argv[1:]:
    walk(l)
print(" ".join(dict.fromkeys(os.path.join("third_party/src/hrx-loom-library", f) for f in files)))
