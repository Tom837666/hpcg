"""Obtain two fixed SuiteSparse Matrix Market inputs. Uses only Python's stdlib."""

import argparse
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
from urllib.request import Request, urlopen


# (collection group, matrix, SHA-256 of archive, SHA-256 of original .mtx)
MATRICES = (
    ("Williams", "mac_econ_fwd500",
     "0dec2952b2908e3d59e4179289245db7f2c84f9e5e6543e818491deed5978f82",
     "af42fcc1e72ef6c470ed247358cd7dd19dcf4d3e05acd354087717b66abc1684"),
    ("SNAP", "email-EuAll",
     "fe5fff38616d06744afb1c49ab1600aacf6a0160afb3960c30fb335750d42ec8",
     "45b93a767f37105dee48d6ba0689a27b34458139239d1a309d4f5cc1e0834344"),
)


def verify(label, data, expected):
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{label} has SHA-256 {actual}, expected {expected}")


def fetch(directory, verify_only=False):
    if not verify_only:
        directory.mkdir(parents=True, exist_ok=True)
    for group, name, archive_sha, matrix_sha in MATRICES:
        target = directory / f"{name}.mtx"
        if target.is_file() or verify_only:
            verify(target, target.read_bytes(), matrix_sha)
        else:
            archive = directory / f"{name}.tar.gz"
            if archive.is_file():
                compressed = archive.read_bytes()
            else:
                url = f"https://sparse.tamu.edu/MM/{group}/{name}.tar.gz"
                print(f"Downloading {url}", flush=True)
                request = Request(url, headers={"User-Agent": "SpMV-matrix-fetch/1.0"})
                with urlopen(request, timeout=90) as response:
                    compressed = response.read(16 * 1024 * 1024)
            verify(archive.name, compressed, archive_sha)
            with tarfile.open(fileobj=io.BytesIO(compressed), mode="r:gz") as group_tar:
                member = group_tar.getmember(f"{name}/{name}.mtx")
                if not member.isfile():
                    raise ValueError(f"Unexpected tar member {member.name}")
                with group_tar.extractfile(member) as matrix:
                    original = matrix.read()
            verify(target.name, original, matrix_sha)
            # Preserve line endings and the original comments with citation metadata.
            with tempfile.TemporaryDirectory(dir=directory) as staging:
                temporary = Path(staging) / target.name
                temporary.write_bytes(original)
                temporary.replace(target)
        print(f"Verified {target}  {matrix_sha}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument("directory", type=Path, nargs="?", help="destination (default data)")
    paths.add_argument("--out", "--out-dir", type=Path, help="destination (default data)")
    parser.add_argument("--verify-only", action="store_true",
                        help="verify existing .mtx files without downloading or writing")
    args = parser.parse_args()
    fetch(args.out or args.directory or Path("data"), args.verify_only)


if __name__ == "__main__":
    main()
