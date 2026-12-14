"""Compile the optional CPU packer and verify every output bit against tensor layouts."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import torch

from opkv_reproduction.host_pack import load_packer, pack


def build(folder):
    folder.mkdir(exist_ok=True, parents=True)
    lib = folder / "host-pack.so"
    src = Path("src/opkv_reproduction/native/host_pack.cpp")
    cmd = [
        "/usr/bin/g++",
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-shared",
        "-fopenmp",
        str(src),
        "-o",
        str(lib),
    ]
    subprocess.run(cmd, check=True)
    func = load_packer(str(lib.resolve()))
    gen = torch.Generator().manual_seed(592)
    for b in (8, 16, 32):
        for n in (1, b, b + 3, 3 * b):
            k, v = torch.randint(
                -32768, 32768, (2, 101, 3, 32), dtype=torch.int16, generator=gen
            ).view(torch.float16)
            ids = torch.randperm(101, generator=gen)[:n].clone()
            ids[::7] = -1
            pages = (n + b - 1) // b
            out = torch.full((2, pages + 2, b * 3 * 32), 12, dtype=torch.float16)
            pack(func, k, v, ids, out[:, 1:-1], b)
            flat = torch.full((pages * b,), -1, dtype=torch.int64)
            flat[:n] = ids
            gathered = (
                torch.stack((k, v)).index_select(1, flat.clamp_min(0)).view(torch.int16)
            )
            gathered[:, flat < 0] = 0
            for plane, expected in enumerate(
                (
                    gathered[0].view(pages, b, 3, 4, 8).permute(0, 2, 3, 1, 4),
                    gathered[1].view(pages, b, 3, 32).permute(0, 2, 3, 1),
                )
            ):
                assert torch.equal(
                    out[plane, 1:-1].view(torch.int16), expected.reshape(pages, -1)
                )
            assert (out[:, [0, -1]] == 12).all()
    receipt = dict(
        command=cmd,
        compiler=subprocess.check_output([cmd[0], "--version"], text=True).splitlines()[
            0
        ],
        source=str(src),
        source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        binary_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
        bitwise_cases=12,
    )
    lib.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    return lib


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(build(parser.parse_args().folder))
