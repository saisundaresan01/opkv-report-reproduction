"""Build a private masked vLLM v1 specialization without changing the wheel."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import torch
from torch.utils.cpp_extension import include_paths, library_paths

from provenance import record_provenance


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    upstream = Path("third_party/vllm").resolve()
    revision = json.loads(Path("configs/sources.json").read_text())["vllm"]["revision"]
    assert (
        subprocess.check_output(
            ["git", "-C", upstream, "rev-parse", "HEAD"], text=True
        ).strip()
        == revision
    )
    subprocess.run(
        ["git", "-C", upstream, "diff", "--quiet", "HEAD", "--", "csrc"], check=True
    )
    src = Path("src/opkv_reproduction/native").resolve()
    out = Path(os.environ["OPKV_ARTIFACT_DIR"]).resolve()
    library = out / "native-mask.so"
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("CUDA toolkit nvcc is required to build the native mask")
    gxx = "/usr/bin/g++"
    cuda_arch = os.getenv("OPKV_CUDA_ARCH", "sm_89")
    if cuda_arch not in ("sm_86", "sm_89"):
        raise ValueError("supported native mask targets are sm_86 and sm_89")
    with TemporaryDirectory(dir=out) as tmp:
        private = Path(tmp)
        shutil.copytree(upstream / "csrc/attention", private / "attention")
        shutil.copytree(
            upstream / "csrc/quantization/fp8", private / "quantization/fp8"
        )
        shutil.copy2(upstream / "csrc/cuda_compat.h", private)
        subprocess.run(
            ["patch", "--batch", "--fuzz=0", "-p1", "-i", src / "slot_mask.patch"],
            cwd=private / "attention",
            check=True,
        )
        command = [
            nvcc,
            "-std=c++17",
            "-O3",
            "-shared",
            "-Xcompiler=-fPIC",
            "--expt-relaxed-constexpr",
            f"-gencode=arch=compute_{cuda_arch[3:]},code={cuda_arch}",
            "-ccbin",
            gxx,
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
            f"-I{private / 'attention'}",
            *[f"-I{p}" for p in include_paths(cuda=True)],
            str(src / "attention.cu"),
            *[f"-L{p}" for p in library_paths(cuda=True)],
            "-ltorch",
            "-ltorch_cpu",
            "-ltorch_cuda",
            "-lc10",
            "-lc10_cuda",
            "-o",
            str(private / "native-mask.so"),
        ]
        subprocess.run(command, check=True)
        (private / "native-mask.so").replace(library)
        receipt = dict(
            upstream_revision=revision,
            torch_version=str(torch.__version__),
            torch_cuda=torch.version.cuda,
            cuda_arch=cuda_arch,
            nvcc=subprocess.check_output([nvcc, "--version"], text=True).strip(),
            host_compiler=subprocess.check_output(
                [gxx, "-dumpfullversion"], text=True
            ).strip(),
            command=command,
            patched_header_sha256=digest(private / "attention/attention_kernels.cuh"),
            upstream_header_sha256=digest(
                upstream / "csrc/attention/attention_kernels.cuh"
            ),
            inputs={
                name: digest(src / name) for name in ("attention.cu", "slot_mask.patch")
            },
            library_sha256=digest(library),
        )
        library.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    record_provenance()
    main()
