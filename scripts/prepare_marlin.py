"""Extract the matching vLLM native operators for the pinned Torch/CUDA environment."""
import argparse
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from email.parser import BytesParser
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="use an already downloaded vLLM 0.10.2 wheel")
    args = parser.parse_args()
    root = Path(os.environ["SPECDECODE_ROOT"])
    output = root / "cache" / "phase5-marlin"
    output.mkdir(parents=True, exist_ok=True)
    import torch

    if (platform.system(), platform.machine(), torch.__version__.split("+")[0], torch.version.cuda) != (
        "Linux", "x86_64", "2.8.0", "12.8"
    ):
        parser.error("this native wheel was selected for Linux x86_64, PyTorch 2.8.0 and CUDA 12.8")
    library = output / "_C.abi3.so"
    if not library.exists() or args.wheel:
        wheel = args.wheel
        if wheel is None:
            wheels = output / "wheels"
            wheels.mkdir(exist_ok=True)
            existing = sorted(wheels.glob("vllm-0.10.2-*x86_64.whl"))
            if not existing:
                subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps",
                                "--only-binary=:all:", "--dest", str(wheels),
                                "--index-url", os.environ.get("SPECDECODE_PYPI_INDEX", "https://pypi.org/simple"),
                                "vllm==0.10.2"], check=True)
            wheel, = wheels.glob("vllm-0.10.2-*x86_64.whl")
        with zipfile.ZipFile(wheel) as archive:
            metadata_name, = (name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
            metadata = BytesParser().parsebytes(archive.read(metadata_name))
            if (metadata["Name"], metadata["Version"]) != ("vllm", "0.10.2"):
                parser.error("expected the official vllm 0.10.2 wheel")
            with archive.open("vllm/_C.abi3.so") as source:
                with tempfile.NamedTemporaryFile(dir=output, delete=False) as dest:
                    temp_path = Path(dest.name)
                    try:
                        shutil.copyfileobj(source, dest, 4 * 1024 * 1024)
                    except BaseException:
                        temp_path.unlink(missing_ok=True)
                        raise
            os.replace(temp_path, library)
    torch.ops.load_library(str(library))
    for name in ("awq_marlin_repack", "gptq_marlin_gemm"):
        print(getattr(torch.ops._C, name).default._schema, flush=True)
    print(f"{library} ({library.stat().st_size} bytes), torch {importlib.metadata.version('torch')}")


if __name__ == "__main__":
    main()
