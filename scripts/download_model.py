import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, constants, hf_hub_download, snapshot_download


ROOT = Path(os.environ["SPECDECODE_ROOT"])
LOCAL_DIR = Path(os.environ["SPECDECODE_TARGET"])
STATE = ROOT / "STATE.json"
MANIFEST = ROOT / "manifests" / "models.json"
REPO = "Qwen/Qwen3-8B-AWQ"
ENDPOINT = "https://huggingface.co"
INDEX = "model.safetensors.index.json"


def write_json(path, data):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    Path(handle.name).replace(path)


def check_cache():
    for name in ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE", "HF_ASSETS_CACHE"):
        actual = Path(getattr(constants, name)).resolve()
        print(f"huggingface_hub.constants.{name}={actual}")
        if actual != Path(os.environ[name]).resolve() or not actual.is_relative_to(ROOT):
            raise RuntimeError(f"Unexpected Hugging Face cache: {name}={actual}")
    actual_tmp = Path(tempfile.gettempdir()).resolve()
    if actual_tmp != Path(os.environ["TMPDIR"]).resolve() or not actual_tmp.is_relative_to(ROOT):
        raise RuntimeError(f"Unexpected Python temporary directory: {actual_tmp}")


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check-cache", action="store_true")
    actions.add_argument("--config-only", action="store_true")
    args = parser.parse_args()
    check_cache()
    if args.check_cache:
        return

    state = json.loads(STATE.read_text(encoding="utf-8"))
    target = state["target"]
    pinned = target.get("revision")
    api = HfApi(endpoint=ENDPOINT)
    info = api.model_info(REPO, revision=pinned or "main", files_metadata=True)
    if not re.fullmatch(r"[0-9a-f]{40}", info.sha or "") or (pinned and info.sha != pinned):
        raise RuntimeError(f"Unexpected revision from Hugging Face: {info.sha}")
    revision = info.sha
    source = f"{ENDPOINT}/{REPO}/tree/{revision}"
    target.update(repo_id=REPO, revision=revision, source=source)
    write_json(STATE, state)
    print(f"revision={revision}\nsource={source}")

    download_options = {
        "repo_id": REPO,
        "revision": revision,
        "local_dir": LOCAL_DIR,
        "cache_dir": os.environ["HF_HUB_CACHE"],
        "endpoint": ENDPOINT,
    }
    config = Path(hf_hub_download(filename="config.json", **download_options))
    if config.resolve() != (LOCAL_DIR / "config.json").resolve():
        raise RuntimeError(f"Unexpected config path: {config}")
    print(f"config={config.resolve()} bytes={config.stat().st_size}")
    target["quantization_config"] = json.loads(config.read_text())["quantization_config"]
    if args.config_only:
        if state["status"] == "storage_verified":
            state["status"] = "config_downloaded"
        write_json(STATE, state)
        return

    siblings = {file.rfilename: file for file in info.siblings}
    files = {"LICENSE", "README.md", "config.json", "generation_config.json",
             INDEX, "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"}
    files.update(name for name in ("chat_template.jinja", "chat_template.json") if name in siblings)
    index_path = Path(hf_hub_download(filename=INDEX, **download_options))
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = set(index["weight_map"].values())
    if not shards or any(not re.fullmatch(r"model-\d+-of-\d+\.safetensors", shard) for shard in shards):
        raise RuntimeError(f"Unexpected shard names in the weight index: {sorted(shards)}")
    files.update(shards)
    if missing := files - siblings.keys():
        raise RuntimeError(f"Files missing from the pinned repository: {sorted(missing)}")
    print(f"indexed_shards={sorted(shards)} tensors={len(index['weight_map'])}")
    snapshot_download(allow_patterns=sorted(files), max_workers=3, **download_options)

    records = {}
    for name in sorted(files):
        expected = siblings[name]
        path = LOCAL_DIR / name
        size = path.stat().st_size
        if size != expected.size:
            raise RuntimeError(f"Incorrect size for {name}: {size} != {expected.size}")
        with path.open("rb") as handle:
            sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        if expected.lfs and sha256 != expected.lfs.sha256:
            raise RuntimeError(f"Publisher SHA-256 mismatch for {name}")
        records[name] = {"bytes": size, "sha256": sha256}
        print(f"{name}\t{size}\t{sha256}")

    tokenizer = json.loads((LOCAL_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))
    templates = sorted(name for name in files if name.startswith("chat_template."))
    if tokenizer.get("chat_template"):
        templates.append("tokenizer_config.json#chat_template")
    if not templates:
        raise RuntimeError("The pinned snapshot has no chat template")
    total = sum(record["bytes"] for record in records.values())
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest["target"] = {
        **target,
        "indexed_shards": sorted(shards),
        "indexed_tensors": len(index["weight_map"]),
        "weight_bytes": sum(records[shard]["bytes"] for shard in shards),
        "downloaded_file_bytes": total,
        "chat_template": templates,
        "files": records,
    }
    write_json(MANIFEST, manifest)
    target["downloaded_file_bytes"] = total
    if state["status"] != "completed":
        state["status"] = "target_verified"
    write_json(STATE, state)
    print(f"downloaded_file_bytes={total}")


if __name__ == "__main__":
    main()
