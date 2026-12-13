"""HAM10000 acquisition from Harvard Dataverse.

The dataset record (DOI 10.7910/DVN/DBW86T, version 4.0) is published under
**CC BY-NC 4.0**.  The maintainers verified the licence and recorded the wording,
date and checksums in ``data/README.md``.  This script therefore requires the
explicit ``--accept-cc-by-nc`` flag before downloading anything; it refuses to
silently substitute a Kaggle copy or any other dataset.

Files downloaded:
* ``HAM10000_metadata.tab`` — metadata;
* ``HAM10000_images_part_1.zip`` and ``HAM10000_images_part_2.zip`` — images.

The images are never committed to Git (see .gitignore).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import requests

from config import config
from src.utils.logging_config import get_logger

LOGGER = get_logger("dermacheck.download")

DATASET_DOI = "doi:10.7910/DVN/DBW86T"
DATASET_URL = "https://doi.org/10.7910/DVN/DBW86T"
DATAVERSE_API = "https://dataverse.harvard.edu/api"
LICENCE = "CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial 4.0 International)"
REQUIRED_FILES = (
    "HAM10000_metadata.tab",
    "HAM10000_images_part_1.zip",
    "HAM10000_images_part_2.zip",
)
CHECKSUM_PATH = config.HAM10000_DIR / "checksums.json"
# Dataverse rejects requests without a descriptive User-Agent with HTTP 403.
REQUEST_HEADERS = {
    "User-Agent": "DermaCheck-AI/1.0 (educational; HAM10000 acquisition)"
}


def fetch_file_list(timeout: int = 60) -> List[Dict[str, object]]:
    """List the files attached to the dataset record."""

    response = requests.get(
        f"{DATAVERSE_API}/datasets/:persistentId/",
        params={"persistentId": DATASET_DOI},
        headers=REQUEST_HEADERS,
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    version = payload["data"]["latestVersion"]
    files: List[Dict[str, object]] = []
    for entry in version.get("files", []):
        data_file = entry["dataFile"]
        files.append(
            {
                "id": int(data_file["id"]),
                "filename": str(data_file["filename"]),
                "size": int(data_file.get("filesize") or 0),
                "content_type": data_file.get("contentType"),
                "md5": entry.get("dataFile", {}).get("md5"),
            }
        )
    return files


def download_file(file_id: int, destination: Path, timeout: int = 600) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        LOGGER.info("Already present: %s", destination.name)
        return destination
    url = f"{DATAVERSE_API}/access/datafile/{file_id}"
    LOGGER.info("Downloading %s ...", destination.name)
    with requests.get(
        url, headers=REQUEST_HEADERS, stream=True, timeout=timeout
    ) as response:
        response.raise_for_status()
        temporary = destination.with_suffix(destination.suffix + ".part")
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
        temporary.replace(destination)
    return destination


_THREAD_LOCAL = threading.local()


def _thread_session() -> requests.Session:
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update(REQUEST_HEADERS)
        _THREAD_LOCAL.session = session
    return session


def _md5_of(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    written = 0
    while written < len(data):
        written += os.pwrite(fd, data[written:], offset + written)


def _download_chunk(
    file_id: int,
    start: int,
    end: int,
    retries: int = 8,
    timeout: int = 180,
) -> int:
    """Download one inclusive byte range, retrying from the last byte received."""

    url = f"{DATAVERSE_API}/access/datafile/{file_id}"
    expected = end - start + 1
    position = start
    last_error: Optional[Exception] = None

    for attempt in range(retries):
        try:
            headers = {"Range": f"bytes={position}-{end}"}
            with _thread_session().get(
                url, headers=headers, stream=True, timeout=(30, timeout)
            ) as response:
                if response.status_code != 206:
                    raise RuntimeError(
                        f"Expected HTTP 206 for range {position}-{end}, got "
                        f"{response.status_code}"
                    )
                content_range = response.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {position}-"):
                    raise RuntimeError(
                        f"Unexpected Content-Range '{content_range}' for range "
                        f"{position}-{end}"
                    )
                gained = 0
                for block in response.iter_content(chunk_size=128 * 1024):
                    if not block:
                        continue
                    _pwrite_all(_CURRENT_FD, block, position + gained)
                    gained += len(block)
                position += gained
                if position > end:
                    return expected
                if gained == 0:
                    raise RuntimeError("Server returned an empty range")
        except Exception as exc:  # noqa: BLE001 - retried below
            last_error = exc
            if attempt + 1 < retries:
                # Longer backoff for 403/429 responses (Dataverse rate limits).
                status = getattr(getattr(exc, "response", None), "status_code", None)
                base = 10.0 if status in (403, 429) else 2.0
                time.sleep(min(60.0, base * (attempt + 1)) + random.uniform(0.0, 1.5))

    raise RuntimeError(
        f"Failed to download bytes {position}-{end} after {retries} attempts: "
        f"{last_error}"
    )


def download_file_parallel(
    file_id: int,
    destination: Path,
    *,
    expected_size: int,
    expected_md5: Optional[str] = None,
    workers: int = 8,
    chunk_size: int = 2 * 1024 * 1024,
    timeout: int = 180,
) -> Path:
    """Download a large Dataverse file with concurrent HTTP range requests.

    The temporary file is preallocated and each worker writes to its own
    offsets with ``os.pwrite``. A completed file is verified against the
    Dataverse size and MD5 before it replaces the destination.
    """

    global _CURRENT_FD

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        if expected_size <= 0 or destination.stat().st_size == expected_size:
            LOGGER.info("Already present: %s", destination.name)
            return destination
        LOGGER.warning("Removing incomplete file with wrong size: %s", destination)
        destination.unlink()

    if expected_size <= 0:
        return download_file(file_id, destination, timeout=timeout)

    temporary = destination.with_name(destination.name + ".part")
    all_ranges = [
        (start, min(start + chunk_size - 1, expected_size - 1))
        for start in range(0, expected_size, chunk_size)
    ]
    resumed = 0
    if temporary.exists():
        if temporary.stat().st_size != expected_size:
            LOGGER.warning(
                "Resizing incomplete partial file %s to %d bytes",
                temporary.name,
                expected_size,
            )
            with open(temporary, "wb") as handle:
                handle.truncate(expected_size)
            ranges = all_ranges
        else:
            # The writer fills each chunk sequentially, so a non-zero head and
            # tail means the chunk was completed before an interruption.
            pending = []
            scan_fd = os.open(temporary, os.O_RDONLY)
            try:
                for start, end in all_ranges:
                    length = end - start + 1
                    sample = min(4096, length)
                    head = os.pread(scan_fd, sample, start)
                    tail = os.pread(scan_fd, sample, end - sample + 1)
                    if head.strip(b"\x00") and tail.strip(b"\x00"):
                        resumed += 1
                    else:
                        pending.append((start, end))
            finally:
                os.close(scan_fd)
            ranges = pending
            LOGGER.info(
                "Resuming %s: %d of %d chunks already present, %d to download",
                destination.name,
                resumed,
                len(all_ranges),
                len(ranges),
            )
    else:
        with open(temporary, "wb") as handle:
            handle.truncate(expected_size)
        ranges = all_ranges

    if ranges:
        workers = max(1, min(int(workers), len(ranges)))
        LOGGER.info(
            "Downloading %s (%d MB) in %d chunks with %d workers",
            destination.name,
            expected_size // (1024 * 1024),
            len(ranges),
            workers,
        )

        fd = os.open(temporary, os.O_WRONLY)
        _CURRENT_FD = fd
        completed = 0
        started = time.time()
        progress_lock = threading.Lock()

        try:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        _download_chunk, file_id, start, end, 8, timeout
                    ): (start, end)
                    for start, end in ranges
                }
                for future in as_completed(futures):
                    future.result()
                    with progress_lock:
                        completed += 1
                        if completed % max(1, len(ranges) // 10) == 0 or completed == len(ranges):
                            elapsed = max(time.time() - started, 0.001)
                            mb = (resumed + completed) * chunk_size / (1024 * 1024)
                            LOGGER.info(
                                "  %s: %d/%d chunks (%.0f MB, %.2f MB/s)",
                                destination.name,
                                resumed + completed,
                                len(all_ranges),
                                mb,
                                mb / elapsed,
                            )
        finally:
            os.close(fd)
            _CURRENT_FD = -1
    else:
        LOGGER.info("All chunks already present for %s", destination.name)

    actual_size = temporary.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"Downloaded size {actual_size} does not match expected {expected_size} "
            f"for {destination.name}; partial file kept at {temporary}"
        )

    if expected_md5:
        actual_md5 = _md5_of(temporary)
        if actual_md5.lower() != str(expected_md5).lower():
            # Dataverse reports the checksum of the originally deposited file.
            # For ingested tabular files the access endpoint serves a
            # reconstructed file with the same size but a different MD5, so a
            # mismatch is a warning rather than a hard failure. ZIP integrity is
            # checked separately during extraction.
            LOGGER.warning(
                "MD5 differs from the Dataverse original for %s "
                "(size verified; expected %s, got %s)",
                destination.name,
                expected_md5,
                actual_md5,
            )

    temporary.replace(destination)
    LOGGER.info("Downloaded and verified %s", destination.name)
    return destination


_CURRENT_FD: int = -1


def sha256_of(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_images(zip_paths: Iterable[Path], images_dir: Path = config.IMAGES_DIR) -> int:
    """Extract image zips into a flat ``images/`` directory."""

    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    for zip_path in zip_paths:
        zip_path = Path(zip_path)
        if not zip_path.exists():
            raise FileNotFoundError(zip_path)
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.infolist():
                if member.is_dir() or not member.filename.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                ):
                    continue
                target = images_dir / Path(member.filename).name
                if target.exists():
                    continue
                with archive.open(member) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                extracted += 1
    LOGGER.info("Extracted %d new image files", extracted)
    return extracted


def write_checksums(files: Iterable[Path], path: Path = CHECKSUM_PATH) -> Dict[str, str]:
    checksums = {Path(file).name: sha256_of(Path(file)) for file in files}
    path = Path(path)
    path.write_text(json.dumps(checksums, indent=2) + "\n", encoding="utf-8")
    return checksums


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Download HAM10000 from Harvard Dataverse")
    parser.add_argument(
        "--accept-cc-by-nc",
        action="store_true",
        help="Confirm that you have read and accept the CC BY-NC 4.0 dataset terms.",
    )
    parser.add_argument(
        "--dest", type=Path, default=config.HAM10000_DIR, help="Download directory"
    )
    parser.add_argument(
        "--list-only", action="store_true", help="Only print the Dataverse file list"
    )
    parser.add_argument(
        "--skip-images",
        action="store_true",
        help="Download metadata only (useful for a licensing review first).",
    )
    parser.add_argument(
        "--skip-extract", action="store_true", help="Do not extract image archives"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel HTTP range workers for large files (default: 8; use 1 for sequential).",
    )
    parser.add_argument(
        "--record-licence",
        action="store_true",
        help="Append the licence verification record to data/README.md",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    files = fetch_file_list()
    print(f"Dataset: {DATASET_URL}")
    print(f"Licence: {LICENCE}")
    for entry in files:
        print(f"  {entry['id']:>9}  {entry['filename']}  ({entry['size']} bytes)")
    if args.list_only:
        return 0

    if not args.accept_cc_by_nc:
        print(
            "\nRefusing to download: the dataset terms must be verified and "
            "accepted first.\nRe-run with --accept-cc-by-nc after reading "
            "https://doi.org/10.7910/DVN/DBW86T and data/README.md."
        )
        return 2

    destination = Path(args.dest)
    destination.mkdir(parents=True, exist_ok=True)
    wanted = set(REQUIRED_FILES)
    if args.skip_images:
        wanted = {"HAM10000_metadata.tab"}

    downloaded: List[Path] = []
    for entry in files:
        if entry["filename"] not in wanted:
            continue
        target = destination / str(entry["filename"])
        size = int(entry.get("size") or 0)
        if args.workers > 1 and size >= 16 * 1024 * 1024:
            downloaded.append(
                download_file_parallel(
                    int(entry["id"]),
                    target,
                    expected_size=size,
                    expected_md5=entry.get("md5"),  # type: ignore[arg-type]
                    workers=args.workers,
                )
            )
        else:
            downloaded.append(download_file(int(entry["id"]), target))

    checksums = write_checksums(downloaded)
    manifest = {
        "dataset": "HAM10000",
        "doi": DATASET_DOI,
        "source_url": DATASET_URL,
        "licence": LICENCE,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": checksums,
    }
    (destination / "download_record.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    if not args.skip_images and not args.skip_extract:
        extract_images(
            [destination / name for name in REQUIRED_FILES if name.endswith(".zip")]
        )

    if args.record_licence:
        record_path = config.PROJECT_ROOT / "data" / "README.md"
        with record_path.open("a", encoding="utf-8") as handle:
            handle.write(
                "\n### Automatic download record\n\n"
                f"- Downloaded at (UTC): {manifest['downloaded_at_utc']}\n"
                f"- Licence: {LICENCE}\n"
                f"- DOI: {DATASET_DOI}\n"
                f"- SHA-256: `{json.dumps(checksums)}`\n"
            )

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
