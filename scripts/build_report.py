"""Build and validate native libraries on an allocated L40."""

import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    python = os.getenv("OPKV_GPU_PYTHON", sys.executable)
    config = json.loads((ROOT / "configs/report.json").read_text())
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPKV_")}
    env.update(config["environment"])
    for key in config["path_settings"]:
        env[key] = str(ROOT / env[key])
    env.update(PYTHONPATH=str(ROOT / "src"), OPKV_CUDA_ARCH="sm_89")
    env.pop("OPKV_NATIVE_POOL_LIBRARY")
    output = ROOT / "results/native"

    def run(script, *args):
        subprocess.run(
            [python, "scripts/" + script, *map(str, args)], env=env, check=True
        )

    for name in ("pack", "mask", "bootstrap", "pool"):
        (output / name).mkdir(parents=True, exist_ok=True)
    run("build_host_pack.py", output / "pack")
    env["OPKV_ARTIFACT_DIR"] = str(output / "mask")
    mask_library = env.pop("OPKV_NATIVE_MASK_LIBRARY")
    run("build_native_mask.py")
    env["OPKV_NATIVE_MASK_LIBRARY"] = mask_library
    manifest = json.loads(Path(env["OPKV_PROMPT_MANIFEST"]).read_text())
    manifest["requests"] = manifest["requests"][10:12]
    bootstrap = output / "bootstrap"
    (bootstrap / "prompts.json").write_text(json.dumps(manifest))
    env.update(
        OPKV_ARTIFACT_DIR=str(bootstrap),
        OPKV_PROMPT_MANIFEST=str(bootstrap / "prompts.json"),
        OPKV_BATCH_SIZE="2",
    )
    run("capture_dense_selections.py")
    run(
        "build_native_pool.py",
        output / "pool",
        "--trace",
        bootstrap / "selection-trace.json.gz",
        "--ablation-checks",
    )


if __name__ == "__main__":
    main()
