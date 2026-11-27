import os
import shutil
import sys
import sysconfig
from importlib.metadata import distribution
from pathlib import Path

from packaging.requirements import Requirement


source = Path(sysconfig.get_path("purelib")).resolve()
destination = Path(sys.argv[1]).resolve()
if source == destination or not destination.is_relative_to(Path(os.environ["SPECDECODE_VENV"])):
    raise SystemExit(f"Expected the new virtual environment, got {destination}")

pending = ["torch", "transformers", "huggingface_hub", "numpy", "setuptools", "wheel"]
copied_distributions = set()
roots = set()
while pending:
    dist = distribution(pending.pop())
    if dist.name in copied_distributions:
        continue
    copied_distributions.add(dist.name)
    print(f"seed {dist.name}=={dist.version}", flush=True)
    for text in dist.requires or []:
        requirement = Requirement(text)
        if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
            pending.append(requirement.name)
    for file in dist.files or []:
        if file.parts[0] not in ("..", "__pycache__") and not file.is_absolute():
            roots.add(file.parts[0])

for root in sorted(roots):
    origin = source / root
    if origin.is_dir():
        shutil.copytree(origin, destination / root, symlinks=True, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    elif origin.is_file():
        shutil.copy2(origin, destination / root, follow_symlinks=False)
