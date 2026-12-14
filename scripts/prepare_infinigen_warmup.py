"""Freeze the official Figure 16(b) PG-19 warmup token IDs for local pilots."""

import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

TOKENIZER_REVISION = "ceea0a90ac0f6fae7c2c34bcb40477438c152546"
EXPECTED_TOKEN_HASH = "880ffa9cc4f9ef44f99111b9c83a1ccd63982243eb138c59dbe882a2943add9d"


def main():
    source = Path("third_party/infinigen/speedup/scripts/figure16b/pg19_firstbook.txt")
    tokenizer = AutoTokenizer.from_pretrained(
        "facebook/opt-30b", revision=TOKENIZER_REVISION, padding_side="left"
    )
    tokens = tokenizer([source.read_text()], padding="max_length", max_length=2048)[
        "input_ids"
    ][0][:2048]
    digest = hashlib.sha256(
        json.dumps(tokens, separators=(",", ":")).encode()
    ).hexdigest()
    if len(tokens) != 2048 or digest != EXPECTED_TOKEN_HASH:
        raise ValueError("official warmup tokens differ from the recorded pilot")
    output = Path("data/stock-infini-warmup.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        saved = json.loads(output.read_text())
        if saved["requests"][-1]["prompt_token_ids"] != tokens:
            raise FileExistsError("refusing to replace different warmup tokens")
        print(f"{output}: existing {len(tokens)} tokens, SHA256 {digest}")
        return
    output.write_text(
        json.dumps(
            {
                "tokenizer_revision": TOKENIZER_REVISION,
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "requests": [
                    {
                        "source_id": "official-figure16b-pg19-warmup",
                        "prompt_token_ids": tokens,
                        "token_sha256": digest,
                    }
                ],
            }
        )
        + "\n"
    )
    print(f"{output}: {len(tokens)} tokens, SHA256 {digest}")


if __name__ == "__main__":
    main()
