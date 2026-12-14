"""Download only the pinned PyTorch checkpoint and tokenizer/config files."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

parser = argparse.ArgumentParser()
parser.add_argument("model", choices=["facebook/opt-125m", "facebook/opt-6.7b"])
args = parser.parse_args()
sources = json.loads(Path("configs/sources.json").read_text())
print(
    snapshot_download(
        args.model,
        revision=sources["models"][args.model],
        allow_patterns=["*.json", "*.txt", "pytorch_model*.bin"],
        max_workers=2,
    )
)
