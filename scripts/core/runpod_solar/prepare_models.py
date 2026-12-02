"""Fetch exact checkpoint files and verify their byte identity before use."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(fetch):
    for name, model in json.loads((HERE / "models.json").read_text()).items():
        folder = ROOT / "models" / name
        for filename, expected in model["sha256"].items():
            path = folder / filename
            if not path.exists() and fetch:
                hf_hub_download(repo_id=model["repo"], revision=model["revision"],
                                filename=filename, local_dir=folder)
            if not path.is_file() or digest(path) != expected:
                raise ValueError(f"Missing or mismatched {name}/{filename}")
            print(f"Verified {name}/{filename}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    prepare(parser.parse_args().fetch)
