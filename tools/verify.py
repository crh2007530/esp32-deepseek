"""Verify every handoff file after extraction, or directly from the ZIP."""

import argparse
from contextlib import nullcontext
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="verify an unopened handoff ZIP")
    archive = parser.parse_args().archive
    root = Path(__file__).resolve().parents[1]
    with (ZipFile(archive) if archive else nullcontext()) as bundle:
        entries = bundle.namelist() if bundle else ()
        open_file = bundle.open if bundle else lambda name: (root / name).open("rb")
        with open_file("SHA256SUMS.txt") as stream:
            lines = stream.read().decode("utf-8").splitlines()
        expected = dict(line.split("  ", 1)[::-1] for line in lines)
        if not expected or len(expected) != len(lines) or "sd/dseek.bin" not in expected:
            raise SystemExit("Invalid hash manifest")
        if bundle and (len(entries) != len(set(entries)) or set(entries) != {*expected, "SHA256SUMS.txt"}):
            raise SystemExit("ZIP members differ from the hash manifest")
        for name, digest in expected.items():
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
                raise SystemExit(f"Invalid archive path: {name}")
            with open_file(name) as stream:
                actual = file_digest(stream, "sha256").hexdigest()
            if actual != digest:
                raise SystemExit(f"SHA-256 mismatch: {name}")
        print(f"Verified {len(expected)} files by SHA-256.")


if __name__ == "__main__":
    main()
