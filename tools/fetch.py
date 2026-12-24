"""Download a pinned model or toolchain, check SHA256, and resume interrupted files."""
import argparse
import concurrent.futures
import datetime
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL = "https://www.modelscope.cn/models/Blackwood416/Qwen4-35B-A3B-BNB-NF4/resolve/0bec574add582665cf9178a23bf3840136a170ad/"
INTEL = "https://apt.repos.intel.com/oneapi/"
DFLASH = "https://www.modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/a8af1e1f097223bbf02d3153d1921ff43463fc82/"


def matches(path, size, digest):
    if not path.exists() or path.stat().st_size != size:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == digest


def fetch(item):
    url, path, size, digest = item
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not matches(path, size, digest):
            raise ValueError(f"Existing file did not match, kept {path}")
        return
    part = path.with_name(path.name + ".part")
    retries = 0
    while True:
        offset = part.stat().st_size if part.exists() else 0
        if offset >= size:
            if not matches(part, size, digest):
                raise ValueError(f"Checksum mismatch: {part}")
            part.rename(path)
            print(time.strftime("%T"), "OK", path.name, flush=True)
            return
        if retries >= 25:
            raise RuntimeError(f"No download progress for {part}")
        if retries:
            time.sleep(min(60, 2**retries))
        # Restart curl on each retry so the offset reflects all previously received data.
        result = subprocess.run(["curl", "-fsSL", "--proto", "=https", "--connect-timeout", "20",
                                 "--speed-limit", "2048", "--speed-time", "60", "--max-time", "900",
                                 "--continue-at", "-", "--output", str(part), url])
        new_size = part.stat().st_size if part.exists() else 0
        if result.returncode and new_size < size:
            print(time.strftime("%T"), "resume", path.name, new_size, flush=True)
        retries = 0 if new_size > offset else retries + 1


def files(kind, dest):
    if kind == "intel":
        for line in (ROOT / "tools/intel.lock").read_text().splitlines():
            name, digest, size, rel = line.split()
            yield INTEL + rel, dest / (name + ".deb"), int(size), digest
        return
    prefix, url = ("dflash2", DFLASH) if kind == "dflash2" else ("qwen4-nf4", MODEL)
    sizes = {name: int(size) for size, name in
             (line.split() for line in (ROOT / "models" / (prefix + ".sizes")).read_text().splitlines())}
    for line in (ROOT / "models" / (prefix + ".sha256")).read_text().splitlines():
        digest, name = line.split()
        yield url + name, dest / name, sizes[name], digest


def progress(dest):
    complete = written = total = 0
    for _, path, size, _ in files("model", dest):
        total += size
        partial = path.with_name(path.name + ".part")
        for candidate in (partial, path):
            try:
                current = candidate.stat().st_size
            except FileNotFoundError:
                continue
            if current <= size:
                written += current
            complete += int(candidate == path and current == size)
            break
    return complete, written, total


def status(dest):
    count, before, total = progress(dest)
    print(f"Downloaded {before / 1e9:.2f} / {total / 1e9:.2f} GB"
          f" ({before / total:.1%}). {count} files match the expected sizes.", flush=True)
    if before == total or not (dest / ".fetch.lock").exists():
        return
    with (dest / ".fetch.lock").open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            print("No download is running. Resume with bash serina.sh fetch.")
            return
        except BlockingIOError:
            pass
    start = time.monotonic()
    time.sleep(10)
    _, after, _ = progress(dest)
    speed = (after - before) / (time.monotonic() - start)
    if speed > 0:
        finish = datetime.datetime.now() + datetime.timedelta(seconds=(total - after) / speed)
        print(f"Average over 10 s is {speed / 1e6:.2f} MB/s. Estimated completion at {finish:%m-%d %H:%M}.")
    else:
        print("No new bytes in the last 10 s. The downloader may be reconnecting or verifying files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["model", "intel", "status", "dflash2"])
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    dest = ROOT / ".local/debs" if args.kind == "intel" else Path(
        os.environ.get("SERINA_MODEL_DIR", ROOT / "models/weights"))
    if args.kind == "dflash2":
        dest = ROOT / "models/draft"
    if args.kind == "status":
        status(dest)
        raise SystemExit
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".fetch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        todo = list(files(args.kind, dest))
        # Finish small metadata first. Schedule large files early to avoid a long tail.
        todo.sort(key=lambda x: (x[2] > 20_000_000, -x[2]))
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(fetch, todo))
        print("Verified", len(todo), "files,", sum(t[2] for t in todo), "bytes", flush=True)
