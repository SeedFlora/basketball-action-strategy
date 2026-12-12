"""Fetch the small 2D primary-class archive from its original publisher."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


URL = "https://cse.hkust.edu.hk/haa4d/dataset/skeletons_2d/primary_classes.zip"
DIGEST = "a63801fd7eb0a6eed1780b65549bcee413956394e686b79b1602c9139742f8ff"


def verify(path):
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != DIGEST:
        raise ValueError(f"SHA-256 {path} berbeda dari arsip eksperimen. Periksa versi di {URL}.")


def download(path):
    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with urlopen(URL, timeout=90) as source, temporary.open("wb") as output:
            while chunk := source.read(1024 * 1024):
                output.write(chunk)
        verify(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/haa4d_primary_2d.zip"))
    target = parser.parse_args().output
    download(target)
    print(f"HAA4D terverifikasi: {target}")
