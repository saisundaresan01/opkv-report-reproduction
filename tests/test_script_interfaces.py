"""Check local GPU-runner API wiring without importing the CUDA environment."""

import ast
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "filename,name,is_class",
    [
        ("vllm_adapter", "decode_adapter", False),
        ("op_pool", "OPPool", True),
        ("infinigen_plugin", "InfiniGenPlugin", True),
        ("cpu_recall", "CPURecallStore", True),
        ("canonical", "CanonicalCPU", True),
        ("recall_variants", "recall_variants", False),
        ("budget", "kv_capacity", False),
    ],
)
def test_local_runner_call_keywords_match_public_interfaces(filename, name, is_class):
    root = Path(__file__).resolve().parents[1]
    module = ast.parse((root / f"src/opkv_reproduction/{filename}.py").read_text())
    definition = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef if is_class else ast.FunctionDef)
        and node.name == name
    )
    if is_class:
        definition = next(node for node in definition.body if node.name == "__init__")
    parameters = {arg.arg for arg in definition.args.args + definition.args.kwonlyargs}
    for folder in (root / "scripts", root / "src/opkv_reproduction"):
        for path in folder.glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == name
                ):
                    unknown = {kw.arg for kw in node.keywords if kw.arg} - parameters
                    assert not unknown, (
                        f"{path.name}:{node.lineno}: unknown adapter arguments {unknown}"
                    )
