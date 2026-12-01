"""Download, verify, and unpack the versioned Liwa project data from GitHub."""

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urljoin
from urllib.request import urlopen


RELEASE = "https://github.com/FatimaSaadat17/Lettuce-Build-/releases/download/liwa-data-v1/"
ARCHIVE = "sabkhaguard-liwa-data-v1.zip"
CHUNK_SIZE = 1024 * 1024


def verify(path, record):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if path.stat().st_size != record["size"] or digest != record["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch for {path.name}.")


def fetch_part(base_url, part, location):
    path = location / part["name"]
    for attempt in range(3):
        try:
            with urlopen(urljoin(base_url, path.name), timeout=45) as remote, path.open("wb") as local:
                shutil.copyfileobj(remote, local, CHUNK_SIZE)
            verify(path, part)
            return path
        except (OSError, ValueError):
            if attempt == 2:
                raise


def compose_archive(base_url, manifest, location):
    parts = manifest["parts"]
    if (manifest["version"] != 1 or manifest["archive"]["name"] != ARCHIVE or not parts
            or any(part["name"] != f"{ARCHIVE}.part-{index:02}" for index, part in enumerate(parts, start=1))):
        raise ValueError("Unrecognized bundle manifest.")
    print(f"Downloading {len(parts)} release parts…", flush=True)
    archive = location / ARCHIVE
    with ThreadPoolExecutor(max_workers=4) as pool, archive.open("wb") as assembled:
        for index, path in enumerate(pool.map(lambda part: fetch_part(base_url, part, location), parts), start=1):
            with path.open("rb") as handle:
                shutil.copyfileobj(handle, assembled, CHUNK_SIZE)
            path.unlink()
            print(f"Verified {index}/{len(parts)} parts", flush=True)
    verify(archive, manifest["archive"])
    return archive


def file_crc(path):
    checksum = 0
    with path.open("rb") as handle:
        while block := handle.read(CHUNK_SIZE):
            checksum = zlib.crc32(block, checksum)
    return checksum


def install_archive(archive, destination):
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        missing = []
        for member in bundle.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Archive path escapes the project: {member.filename}")
            if target.exists():
                if (not target.is_file() or target.stat().st_size != member.file_size
                        or file_crc(target) != member.CRC):
                    raise ValueError(f"A different file already exists at {target}. Use a clean checkout.")
            else:
                missing.append((member, target))

        for member, target in missing:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = NamedTemporaryFile(dir=target.parent, prefix=".liwa-", delete=False)
            temporary_path = Path(temporary.name)
            try:
                with temporary, bundle.open(member) as handle:
                    shutil.copyfileobj(handle, temporary, CHUNK_SIZE)
                temporary_path.replace(target)
            finally:
                temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path.cwd(), help="Checkout root to install into")
    args = parser.parse_args()
    try:
        with urlopen(urljoin(RELEASE, "bundle-parts.json"), timeout=45) as remote:
            manifest = json.load(remote)
        with TemporaryDirectory(prefix="sabkhaguard-data-") as staging:
            archive = compose_archive(RELEASE, manifest, Path(staging))
            install_archive(archive, args.destination)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        print(f"Could not install the Liwa data: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(f"Liwa data installed in {args.destination.resolve()}")
    print(f"Open {args.destination.resolve() / 'dashboard' / 'index.html'} to view the dashboard.")


if __name__ == "__main__":
    main()
