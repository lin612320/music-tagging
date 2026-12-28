"""Download and verify the original PyTorch checkpoints."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

BASE_URL = "https://github.com/lin612320/music-tagging/releases/download/v1.0.0"
ROOT = Path(__file__).resolve().parent
CHECKSUMS = {
    "optimized_multilabel_model.pth": "127bdec63becadb7e552b85e8865116603a867daf0cd424b2093c7a0c0ab34f0",
    "best_newdata_model.pth": "ee4c6d79e168dd4d587ffb7c3db428f2e548e8958cae1fbfa66e9c11861287d2",
}


def download(name, expected):
    dest = ROOT / "models" / name
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
            raise FileExistsError(f"Move the existing file with a different checksum first: {dest}")
        print(f"Verified {name}")
        return
    tmp = dest.with_suffix(".part")
    digest = hashlib.sha256()
    try:
        with urlopen(f"{BASE_URL}/{name}", timeout=90) as response, tmp.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {name}")
        tmp.replace(dest)
        print(f"Downloaded and verified {name}")
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Include the training checkpoint")
    args = parser.parse_args()
    for filename, checksum in CHECKSUMS.items():
        download(filename, checksum)
        if not args.all:
            break
