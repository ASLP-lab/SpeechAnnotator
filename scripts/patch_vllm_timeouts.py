#!/usr/bin/env python3
"""Reapply the reference vLLM 0.21.0 timeout changes in a newly created env.

Without --apply this only reports changes. It never modifies another env.
Backups are created next to changed files. Repeated runs are idempotent.
"""
import argparse
import ast
import importlib.metadata
import importlib.util
from pathlib import Path
import re


def replace_nodes(text, nodes):
    offsets, total = [], 0
    for line in text.splitlines(keepends=True):
        offsets.append(total)
        total += len(line.encode("utf-8"))
    raw = text.encode("utf-8")
    for node, replacement in sorted(nodes, key=lambda p: (p[0].lineno, p[0].col_offset), reverse=True):
        start = offsets[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + node.end_col_offset
        raw = raw[:start] + replacement.encode() + raw[end:]
    return raw.decode()


def rewrite(name, text):
    tree = ast.parse(text)
    edits = []
    if name == "envs.py":
        result, count = re.subn(r'(os\.getenv\("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS",\s*")(?:300|1800)("\))', r'\g<1>1800\2', text)
        if count != 1:
            raise ValueError("Unexpected vllm/envs.py; timeout setting was not found exactly once")
        return result
    if name == "config/parallel.py":
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "distributed_timeout_seconds":
                edits.append((node.value, "3600"))
    elif name == "distributed/parallel_state.py":
        init = next(n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "GroupCoordinator" for n in c.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        for node in ast.walk(init):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "new_group":
                call = ast.get_source_segment(text, node)
                existing = next((k for k in node.keywords if k.arg == "timeout"), None)
                if existing:
                    edits.append((existing.value, "timedelta(seconds=3600)"))
                else:
                    call = call.rstrip()[:-1].rstrip().rstrip(",") + ", timeout=timedelta(seconds=3600))"
                    edits.append((node, call))
    elif name == "distributed/utils.py":
        funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and any(isinstance(x, ast.Name) and x.id == "get_tcp_uri" for x in ast.walk(n))]
        for func in funcs:
            for node in ast.walk(func):
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "timeout" for t in node.targets):
                    edits.append((node.value, "timedelta(seconds=3600)"))
    if not edits:
        raise ValueError(f"Unexpected vLLM source: no timeout targets in {name}")
    result = replace_nodes(text, edits)
    ast.parse(result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    if importlib.metadata.version("vllm") != "0.21.0":
        raise SystemExit("This patch is for the recorded vLLM 0.21.0 only")
    root = Path(importlib.util.find_spec("vllm").origin).parent
    changes = []
    for name in ["envs.py", "config/parallel.py", "distributed/parallel_state.py", "distributed/utils.py"]:
        path = root / name
        before = path.read_text()
        after = rewrite(name, before)
        if before != after:
            changes.append((path, before, after))
    for path, before, after in changes:
        print(("Updating " if args.apply else "Would update ") + str(path))
        if args.apply:
            backup = path.with_suffix(path.suffix + ".before_pipeline_patch")
            if backup.exists():
                raise SystemExit(f"Backup already exists; inspect before retrying: {backup}")
            backup.write_text(before)
            path.write_text(after)
    print(f"{len(changes)} files {'updated' if args.apply else 'need changes'}")


if __name__ == "__main__":
    main()
