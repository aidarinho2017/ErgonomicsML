"""Download and extract the open SAFELIFT dataset from Zenodo."""

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path


RECORD = "https://zenodo.org/records/18243098/files/"
FILES = {
    "annotations.json": "64d85b200dd175c07f567062db8ab055",
    "video_env_1_anonymized.zip": "b64b99fb500339795bd29a88f3170228",
    "video_env_1_oblique_anonymized.zip": "45c6297b1429c09c6b59d8a09242b453",
    "video_env_2_anonymized.zip": "8aaeca97486306041eeb0c4ae5d94f5c",
    "video_env_2_oblique_anonymized.zip": "72a8eb85cb334e1c7697fbee6e9f41eb",
    "video_env_3_anonymized.zip": "41e00dcadada70dba903647ff66d1949",
    "video_env_3_oblique_anonymized.zip": "077fd7284bc6b764d38d341efe1cab5e",
    "video_env_4_anonymized.zip": "a83c7ba3a7f3271429762085a14eb7c9",
    "video_env_4_oblique_anonymized.zip": "a0c0e734f180d2d287c4b384a0a25309",
}


def main():
    target = Path("data/raw/safelift")
    target.mkdir(parents=True, exist_ok=True)
    for name, checksum in FILES.items():
        path = target / name
        if not path.exists() or hashlib.md5(path.read_bytes()).hexdigest() != checksum:
            print(f"Downloading {name}")
            urllib.request.urlretrieve(RECORD + name, path)
        if name.endswith(".zip"):
            with zipfile.ZipFile(path) as archive:
                root = (target / "videos").resolve()
                if any(root not in (root / member).resolve().parents for member in archive.namelist()):
                    raise ValueError(f"Unsafe path in {name}")
                archive.extractall(root)
    annotations = json.loads((target / "annotations.json").read_text())
    print(f"Ready: {len(annotations)} annotations")


if __name__ == "__main__":
    main()
