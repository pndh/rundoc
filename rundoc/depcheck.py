"""Dependency check: does the script's code match the library versions its Modal image really installs?

The most common way a training job dies in its first minute is code written for a different version
of a library: an argument that was removed (`warmup_ratio` in transformers 5), a renamed class, an
import that moved. Reading the script can't catch that; only the installed packages can.

So rundoc builds the job's own image and starts a small CPU Sandbox from it (no GPU, about a cent),
and inside it:
  - imports every library the job imports, and records its version
  - for every call to a library class or function with keyword arguments (GRPOConfig, LoraConfig,
    SamplingParams, ...), checks each keyword against the real signature, and suggests close names
  - creates config objects from their literal arguments, to catch deprecation warnings and
    arguments that don't fit together

The image build is cached, so the real launch reuses it: a broken image fails here, not on a GPU.
Only the target function's body and module-level code are checked, because other functions in the
file may run on other images.
"""
from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

SKIP_ROOTS = {"modal", "__future__"}
MARK = "@@RUNDOC_DEPS@@"

CHECKER = r'''
import dataclasses, difflib, importlib, importlib.metadata as md, inspect, json, re, sys, warnings
p = json.loads(sys.argv[1])
out = {"versions": {}, "import_errors": [], "calls": [], "docs": {}}

def arg_docs(obj, used):
    """The installed docs for the arguments a call uses, plus other entries that mention them."""
    blocks, name, buf = {}, None, []
    for line in (inspect.getdoc(obj) or "").splitlines():
        m = re.match(r"^\s{0,8}(\w+) \(`", line)
        if m:
            if name:
                blocks[name] = " ".join(buf)
            name, buf = m.group(1), [line.strip()]
        elif name:
            buf.append(line.strip())
    if name:
        blocks[name] = " ".join(buf)
    if dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            if f.name not in blocks and f.metadata.get("help"):
                blocks[f.name] = f"{f.name}: {f.metadata['help']}"
    keep = {k: blocks[k] for k in used if k in blocks}
    for k, text in blocks.items():
        if k not in keep and len(keep) < len(used) + 6 and any(u in text for u in used if len(u) > 5):
            keep[k] = text
    return {k: re.sub(r"\s+", " ", v)[:700] for k, v in keep.items()}
dists = md.packages_distributions()
for r in p["roots"]:
    try:
        importlib.import_module(r)
    except Exception as e:
        out["import_errors"].append({"module": r, "error": f"{type(e).__name__}: {e}"[:300]})
    for d in dists.get(r, [r]):
        try:
            out["versions"][r] = md.version(d)
            break
        except Exception:
            pass

def resolve(path):
    parts = path.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except Exception:
            continue
        for a in parts[i:]:
            obj = getattr(obj, a)
        return obj
    raise ImportError(f"no module for {path}")

for c in p["calls"]:
    r = {"target": c["target"], "line": c["line"]}
    try:
        obj = resolve(c["target"])
    except Exception as e:
        r["error"] = f"{type(e).__name__}: {e}"[:300]
        out["calls"].append(r)
        continue
    try:
        docs = arg_docs(obj, c["kwargs"])
        if docs:
            out["docs"][c["target"]] = docs
    except Exception:
        pass
    try:
        sig = inspect.signature(obj)
    except Exception:
        continue
    params = sig.parameters
    if any(x.kind == x.VAR_KEYWORD for x in params.values()):
        continue  # takes **kwargs: can't tell from the signature
    unknown = [k for k in c["kwargs"] if k not in params]
    if unknown:
        r["unknown"] = {k: difflib.get_close_matches(k, list(params), 3, 0.5) for k in unknown}
    elif inspect.isclass(obj) and c["literals"]:
        kw = {k: v for k, v in c["literals"].items() if k not in ("bf16", "fp16", "tf32", "use_cpu")}
        if "use_cpu" in params:  # configs default to GPU settings; a CPU sandbox would reject them
            kw.update(use_cpu=True, bf16=False) if "bf16" in params else kw.update(use_cpu=True)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                obj(**kw)
            except Exception as e:
                r["construct_error"] = f"{type(e).__name__}: {e}"[:300]
        dep = sorted({str(x.message)[:240] for x in w if issubclass(x.category, (FutureWarning, DeprecationWarning))
                      and any(k in str(x.message) for k in kw)})
        if dep:
            r["deprecated"] = dep[:3]
    if len(r) > 2:
        out["calls"].append(r)
print("''' + MARK + r'''" + json.dumps(out))
'''

RUNNER = r'''
import importlib.util, json, sys
from pathlib import Path
import modal
script, image_var, payload, checker = sys.argv[1], sys.argv[2], sys.argv[3], sys.stdin.read()
sys.path.insert(0, str(Path(script).parent))
spec = importlib.util.spec_from_file_location("_rundoc_target", script)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
image = getattr(mod, image_var)
app = modal.App.lookup("rundoc-deps", create_if_missing=True)
with modal.enable_output():
    sb = modal.Sandbox.create("python", "-c", checker, payload, image=image, app=app, timeout=600, cpu=2, memory=8192)
sb.wait()
print(sb.stdout.read())
err = sb.stderr.read()
if sb.returncode:
    print("SANDBOX_STDERR " + err[-2000:])
'''


def _literal(node):
    try:
        return True, ast.literal_eval(node)
    except Exception:  # noqa: BLE001
        return False, None


def collect(src: str, fn: str | None) -> dict:
    """Imports, library calls with keyword arguments, and the image the target function runs on."""
    tree = ast.parse(src)
    stmts = [s for s in tree.body
             if not (isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn and s.name != fn)]
    alias: dict[str, str] = {}
    image_var = None
    for s in tree.body:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and (fn is None or s.name == fn):
            for dec in s.decorator_list:
                for k in getattr(dec, "keywords", []):
                    if k.arg == "image" and isinstance(k.value, ast.Name) and image_var is None:
                        image_var = k.value.id
    nodes = [n for s in stmts for n in ast.walk(s)]
    for n in nodes:
        if isinstance(n, ast.Import):
            for a in n.names:
                alias[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            for a in n.names:
                if a.name != "*":
                    alias[a.asname or a.name] = f"{n.module}.{a.name}"

    def dotted(f) -> str | None:
        parts = []
        while isinstance(f, ast.Attribute):
            parts.append(f.attr)
            f = f.value
        if isinstance(f, ast.Name) and f.id in alias:
            return ".".join([alias[f.id]] + parts[::-1])
        return None

    calls = []
    for n in nodes:
        if not isinstance(n, ast.Call) or not n.keywords or any(k.arg is None for k in n.keywords):
            continue
        target = dotted(n.func)
        if not target or target.split(".")[0] in SKIP_ROOTS:
            continue
        lits = {}
        for k in n.keywords:
            ok, v = _literal(k.value)
            if ok:
                lits[k.arg] = v
        calls.append({"target": target, "line": n.lineno, "kwargs": [k.arg for k in n.keywords], "literals": lits})
    roots = sorted({v.split(".")[0] for v in alias.values()} - SKIP_ROOTS)
    return {"image_var": image_var, "roots": roots, "calls": calls}


def findings(out: dict) -> list[dict]:
    f = []

    def add(sev, what, fix):
        f.append({"severity": sev, "what": what, "fix": fix, "source": "deps"})
    v = out.get("versions", {})
    for e in out.get("import_errors", []):
        add("high", f"`import {e['module']}` fails in the job's image: {e['error']}",
            "add or pin the package in the image, or fix the import")
    for c in out.get("calls", []):
        root = c["target"].split(".")[0]
        ver = f"{root} {v[root]}" if root in v else "the installed version"
        name = c["target"].split(".")[-1]
        if c.get("error"):
            add("high", f"line {c['line']}: {c['target']} doesn't exist in {ver} ({c['error']})",
                "check where it moved in this version, or pin the version you wrote it for")
        for k, close in (c.get("unknown") or {}).items():
            add("high", f"line {c['line']}: {name}(..., {k}=...) - {ver} has no argument `{k}`, so the job "
                "crashes with a TypeError", f"use {' or '.join(f'`{x}`' for x in close)}" if close
                else f"check {name}'s arguments in {ver}, or pin the version you wrote it for")
        for d in c.get("deprecated") or []:
            add("medium", f"line {c['line']}: {name} in {ver}: {d}", "switch to the new name before it is removed")
        if c.get("construct_error"):
            add("low", f"line {c['line']}: {name}(...) with its literal arguments fails on a CPU: "
                f"{c['construct_error']}", "may be a CPU-only artifact; check if it mentions your settings")
    return f


def check(path: Path, src: str, fn: str | None, python: str) -> dict:
    """Run the check in a Sandbox built from the target function's image. Never raises."""
    info = collect(src, fn)
    if not info["image_var"]:
        return {"skipped": "no `image=` on the target function's @app.function"}
    payload = json.dumps({"roots": info["roots"], "calls": info["calls"]})
    try:
        p = subprocess.run([python, "-c", RUNNER, str(path.resolve()), info["image_var"], payload],
                           input=CHECKER, capture_output=True, text=True, timeout=1800)
    except Exception as e:  # noqa: BLE001
        return {"skipped": f"sandbox failed to start: {e}"}
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith(MARK)), None)
    if not line:
        tail = (p.stdout + p.stderr)[-1500:]
        if "Image build" in tail and ("failed" in tail or "Error" in tail):
            return {"image_error": tail, "findings": [{"severity": "high", "source": "deps",
                    "what": "the job's image fails to build", "fix": tail[-400:]}]}
        return {"skipped": f"no result from the sandbox: {tail[-600:]}"}
    out = json.loads(line[len(MARK):])
    out["findings"] = findings(out)
    out["checked_calls"] = len(info["calls"])
    return out
