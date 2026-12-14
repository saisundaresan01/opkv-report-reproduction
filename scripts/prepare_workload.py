"""Freeze a reproducible ShareGPT prompt sample; see docs/workload.md."""

import hashlib
import argparse
import json
import random
from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("data/sharegpt-opt-1920.json")
    )
    args = parser.parse_args()
    sources = json.loads(Path("configs/sources.json").read_text())
    dataset = sources["dataset"]
    source = hf_hub_download(
        dataset["repo"],
        dataset["file"],
        revision=dataset["revision"],
        repo_type="dataset",
    )
    tokenizer = AutoTokenizer.from_pretrained(
        "facebook/opt-6.7b", revision=sources["models"]["facebook/opt-6.7b"]
    )
    rows = json.loads(Path(source).read_text())
    order = list(range(len(rows)))
    if not args.no_shuffle:
        random.Random(592).shuffle(order)
    requests, seen = [], set()
    for index in order:
        row = rows[index]
        turns = row.get("conversations", [])
        if not turns or turns[0].get("from") != "human":
            continue
        text = turns[0].get("value")
        if not isinstance(text, str):
            continue
        tokens = tokenizer.encode(text, add_special_tokens=True, truncation=False)
        if len(tokens) < 1920:
            continue
        prompt = tokens[:1920]
        token_hash = digest(prompt)
        if token_hash in seen:
            continue
        seen.add(token_hash)
        requests.append(
            {
                "row_index": index,
                "source_id": row.get("id"),
                "original_tokens": len(tokens),
                "token_sha256": token_hash,
                "prompt_token_ids": prompt,
            }
        )
        if len(requests) == 50:
            break
    if len(requests) != 50:
        raise RuntimeError(f"Only {len(requests)} qualifying unique prompts")
    manifest = {
        "schema_version": 1,
        "seed": 592,
        "dataset": dataset,
        "tokenizer": {
            "repo": "facebook/opt-6.7b",
            "revision": sources["models"]["facebook/opt-6.7b"],
        },
        "policy": "first human turn; BOS included; >=1920; take first 1920; deduplicate token hashes",
        "requests": requests,
    }
    dest = args.output
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(manifest, indent=2) + "\n")
    summary = {k: v for k, v in manifest.items() if k != "requests"}
    summary["requests"] = [
        {k: v for k, v in r.items() if k != "prompt_token_ids"} for r in requests
    ]
    summary["manifest_sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
    if dest == Path("data/sharegpt-opt-1920.json"):
        Path("results/workload-summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
    else:
        summary_path = dest.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"PASS: {len(requests)} unique prompts of 1920 tokens; manifest sha256={summary['manifest_sha256']}"
    )


if __name__ == "__main__":
    main()
