"""Fetch the pinned IQ3_XXS and Q8_0 PLE. Never touch the active weights."""

import concurrent.futures as futures
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[1]
dest = root / "models/gsq325"
dest.mkdir(parents=True, exist_ok=True)
repo = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/"
urls = [
    "https://www.modelscope.cn/models/" + repo + "c78b263ef2adee37f34631c82c7f52c3ad13e930/",
    "https://hf-mirror.com/" + repo + "5ad37d0645bfce69cab202c1077fad1243e25bed/",
    "https://huggingface.co/" + repo + "5ad37d0645bfce69cab202c1077fad1243e25bed/",
]
files = [
    (int(size), digest, name)
    for size, digest, name in (
        line.split() for line in (root / "tools/gsq.lock").read_text().splitlines()
    )
]
chunk = 64 * 1024**2


def fetch(job):
    name, size, start, end, target = job
    tmp = target.with_suffix(".part")
    if target.exists() and target.stat().st_size == end - start + 1:
        return
    for attempt in range(16):
        if tmp.exists() and tmp.stat().st_size >= end - start + 1:
            tmp.unlink()
        length = tmp.stat().st_size if tmp.exists() else 0
        first = start + length
        # Validate the exact byte range after redirects. The final SHA checks the assembled file.
        url = urls[0 if attempt < 2 else (attempt - 1) % len(urls)] + name
        with tmp.open("ab") as fp:
            proc = subprocess.run(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "-fsSL",
                    "--connect-timeout",
                    "12",
                    "--speed-limit",
                    "24576",
                    "--speed-time",
                    "40",
                    "--max-time",
                    "600",
                    "--max-filesize",
                    str(end - first + 1),
                    "--range",
                    f"{first}-{end}",
                    "--write-out",
                    "%{stderr}%{response_code}:%header{content-range}",
                    url,
                ],
                stdout=fp,
                stderr=subprocess.PIPE,
            )
        if (
            proc.returncode == 0
            and proc.stderr.strip() == f"206:bytes {first}-{end}/{size}".encode()
            and tmp.stat().st_size == end - start + 1
        ):
            tmp.replace(target)
            return
        if proc.returncode == 0 or proc.returncode == 63:
            tmp.unlink(missing_ok=True)
        if attempt in (1, 6, 12):
            print("retry", target.name, proc.returncode, proc.stderr[-100:], flush=True)
        time.sleep(min(12, 1 + attempt))
    raise RuntimeError(f"Download failed for {target}")


def verify(path, size, digest):
    with path.open("rb") as fp:
        # A full pass over 37 GB can displace the still-running NF4 service on a 32 GB host.
        # Tell Linux this is a one-pass read and release verified ranges of inactive files.
        selector = root / ".local/api/backend"
        inactive = not selector.exists() or selector.read_text().strip() not in ("gsq325", "gsq-arc", "gsq-fast")
        if inactive:
            os.posix_fadvise(fp.fileno(), 0, 0, os.POSIX_FADV_NOREUSE)
        sha = hashlib.sha256()
        released = 0
        while block := fp.read(4 * 1024**2):
            sha.update(block)
            if inactive and fp.tell() - released >= chunk:
                os.posix_fadvise(fp.fileno(), released, fp.tell() - released, os.POSIX_FADV_DONTNEED)
                released = fp.tell()
        if path.stat().st_size != size or sha.hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")


def main():
    with (dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return locked_main()


def locked_main():
    jobs = int(os.environ.get("SERINA_DOWNLOAD_JOBS", "10"))
    for size, digest, name in files:
        path = dest / name
        if path.exists() or "--verify" in sys.argv:
            verify(path, size, digest)
            continue
        path.parent.mkdir(exist_ok=True)
        work = dest / ("." + path.name + ".chunks")
        work.mkdir(exist_ok=True)
        pieces = [
            (name, size, i, min(i + chunk, size) - 1, work / f"{i:012d}.data")
            for i in range(0, size, chunk)
        ]
        print(time.strftime("%T"), "fetch", name, flush=True)
        with futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            for i, _ in enumerate(futures.as_completed([pool.submit(fetch, p) for p in pieces]), 1):
                _.result()
                if i % 10 == 0:
                    print(time.strftime("%T"), i, "/", len(pieces), flush=True)
        tmp = path.with_suffix(".joining")
        with tmp.open("wb") as out:
            for *_, part in pieces:
                with part.open("rb") as src:
                    shutil.copyfileobj(src, out, 4 * 1024**2)
        verify(tmp, size, digest)
        tmp.replace(path)
        for *_, part in pieces:
            part.unlink()
        work.rmdir()
        print(time.strftime("%T"), "SHA256 OK", path.name, flush=True)
    link = dest / files[0][2].replace("00001-of", "00002-of")
    if not link.is_symlink() and "--verify" not in sys.argv:
        link.symlink_to(files[1][2])
    if not link.samefile(dest / files[1][2]):
        raise ValueError("Unexpected PLE file")
    print("GSQ ready", flush=True)


if __name__ == "__main__":
    main()
