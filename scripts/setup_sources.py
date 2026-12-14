"""Fetch the pinned upstream sources used by the selector and CUDA build."""

import json
from pathlib import Path
import subprocess


def main():
    pins = json.loads(Path("configs/sources.json").read_text())
    for name in ("infinigen", "vllm"):
        target = Path("third_party") / name
        if not target.exists():
            subprocess.run(["git", "clone", pins[name]["url"], str(target)], check=True)
        subprocess.run(
            ["git", "-C", str(target), "diff", "--quiet", "HEAD"], check=True
        )
        subprocess.run(
            ["git", "-C", str(target), "checkout", "--detach", pins[name]["revision"]],
            check=True,
        )


if __name__ == "__main__":
    main()
