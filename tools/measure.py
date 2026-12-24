"""Collect Linux hwmon and per-process DRM measurements for one Serina run."""
import argparse
import csv
import json
import os
import re
import signal
import statistics as stats
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PCI = os.environ.get("SERINA_PCI", "0000:03:00.0")
GPU = Path("/sys/bus/pci/devices") / PCI
HWMON = next((GPU / "hwmon").glob("hwmon*"))
GT = next((GPU / "drm").glob("card*/gt/gt0"))
CPU = next(f.parent for f in Path("/sys/class/hwmon").glob("hwmon*/name")
           if f.read_text().strip() == "k10temp")
TICKS = os.sysconf("SC_CLK_TCK")


def read(path, scale=1):
    try:
        with path.open("rb", buffering=0) as f:
            value = int(f.read(64) or b"")
            return value / scale if scale != 1 else value
    except (OSError, ValueError):
        return None


def machine():
    mem = dict(re.findall(r'^(MemAvailable|SwapFree|SwapTotal):\s+(\d+)', Path('/proc/meminfo').read_text(), re.M))
    vm = dict(re.findall(r'^(pswpin|pswpout) (\d+)', Path('/proc/vmstat').read_text(), re.M))
    return dict(gpu_c=read(HWMON / "temp1_input", 1000), cpu_c=read(CPU / "temp1_input", 1000),
                energy_uj=read(HWMON / "energy1_input"), rpm=read(HWMON / "fan1_input"),
                mhz=read(GT / "rps_act_freq_mhz"), thermal=read(GT / "throttle_reason_thermal"),
                pl1=read(GT / "throttle_reason_pl1"), available_mib=int(mem["MemAvailable"]) / 1024,
                swap_in_pages=int(vm["pswpin"]), swap_out_pages=int(vm["pswpout"]),
                swap_mib=(int(mem["SwapTotal"]) - int(mem["SwapFree"])) / 1024)


def counters(pid):
    # Follow the shell and bubblewrap to the actual engine, without counting other applications.
    queue, seen, clients = [pid], set(), set()
    rss = ticks = local = compute = render = 0
    while queue:
        pid = queue.pop()
        if pid in seen:
            continue
        seen.add(pid)
        p = Path("/proc") / str(pid)
        try:
            queue.extend(map(int, (p / f"task/{pid}/children").read_text().split()))
            # AilaServer starts Workers on a background thread.
            if (p / "comm").read_text().strip() == "AilaServer":
                for child_list in (p / "task").glob("*/children"):
                    try:
                        queue.extend(map(int, child_list.read_text().split()))
                    except OSError:
                        continue
            fields = (p / "stat").read_text().rsplit(")", 1)[1].split()
            ticks += int(fields[11]) + int(fields[12])
            rss += int(fields[21]) * os.sysconf("SC_PAGESIZE")
            for fd in (p / "fd").iterdir():
                try:
                    if not os.readlink(fd).startswith("/dev/dri/"):
                        continue
                    info = dict(re.findall(r"^([\w-]+):\s*([^\s]+)", (p / "fdinfo" / fd.name).read_text(), re.M))
                    if info.get("drm-pdev") != PCI or info.get("drm-client-id") in clients:
                        continue
                    clients.add(info.get("drm-client-id"))
                    local += int(info.get("drm-resident-local0", 0))
                    compute += int(info.get("drm-engine-compute", 0))
                    render += int(info.get("drm-engine-render", 0))
                except OSError:
                    continue
        except (OSError, IndexError):
            continue
    return dict(rss_mib=rss / 2**20, ticks=ticks, vram_mib=local / 1024 if clients else None,
                compute_ns=compute, render_ns=render, drm_clients=len(clients))


def describe(samples):
    report = {}
    for key in ("gpu_c", "cpu_c", "rpm", "mhz", "watts", "rss_mib", "vram_mib", "available_mib",
                "swap_mib", "cpu_cores", "compute_pct", "render_pct", "thermal", "pl1"):
        values = [s[key] for s in samples if s.get(key) is not None]
        if values:
            report[key] = [round(x, 3) for x in (min(values), stats.mean(values), max(values))]
    report["seconds"] = round(samples[-1]["t"] - samples[0]["t"], 3)
    report["gpu_joules"] = round(sum(s.get("joules", 0) for s in samples), 3)
    return report


def generation_stats(folder):
    log = (folder / "stderr").read_text(errors="replace")
    results = []
    for prompt, generated, ms in re.findall(r"\[GenerateMessages\] Prompt=(\d+) Generated=(\d+) in ([0-9.]+) ms", log):
        result = dict(prompt=int(prompt), generated=int(generated), elapsed_ms=float(ms))
        if float(ms):
            result["tokens_per_second_including_prefill"] = round(1000 * int(generated) / float(ms), 2)
        results.append(result)
    for prompt, generated, pp, tg, rate in re.findall(
            r"\[DFlash2\] Prompt=(\d+) Generated=(\d+) prefill=([0-9.]+)ms decode=([0-9.]+)ms \(([0-9.]+) tok/s\)", log):
        results.append(dict(prompt=int(prompt), generated=int(generated), prefill_ms=float(pp), decode_ms=float(tg),
                            elapsed_ms=round(float(pp) + float(tg), 2), decode_tokens_per_second=float(rate)))
    return results


def print_report(name, summary):
    print(f"{name}  exit code {summary['returncode']}  {summary['stop']}")
    for kind in ("pp", "tg"):
        if kind in summary:
            metric = summary[kind]
            print(f"{kind}  {metric['tokens']} tokens  {metric['tokens_per_second']:.2f} tokens/s")
    if "stream" in summary:
        stream = summary["stream"]
        print(f"Long replies {stream['count']}  median time to first content {stream['median_ttft_ms']} ms  "
              f"median decode rate {stream['median_decode_tps']} tokens/s")
    for label in ("all", "chat", "bench"):
        if label not in summary:
            continue
        data = summary[label]
        line = [label]
        for key, title, unit, index in (("watts", "mean GPU power", "W", 1), ("gpu_c", "peak GPU", "°C", 2),
                                        ("cpu_c", "peak CPU", "°C", 2), ("vram_mib", "peak VRAM", "MiB", 2)):
            if key in data:
                line.append(f"{title} {data[key][index]:.1f} {unit}")
        print("  ".join(line))
    print(f"Results saved to .local/results/{name}/")


def run(name, command, interval=0.25, timeout=900):
    folder = ROOT / ".local" / "results" / name
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    reason = ""
    start = time.monotonic()
    phase = "start"
    with (folder / "stdout").open("w") as out, (folder / "stderr").open("w") as err, \
            (folder / "stderr").open("rb") as events, \
            (folder / "samples.csv").open("w", newline="") as f:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=out, stderr=err, start_new_session=True)
        try:
            while proc.poll() is None:
                for line in events:
                    if b"[Bench] Measuring prefill" in line:
                        phase = "bench"
                    if (b"[GenerateMessages] Full prefill:" in line or b"[GenerateMessages] Incremental prefill:" in line
                            or b"[http] admitted id=" in line):
                        phase = "chat"
                    if (b"[GenerateMessages] Prompt=" in line or b"[DFlash2] Prompt=" in line
                            or b"[http] finished id=" in line):
                        phase = "ready"
                row = dict(t=round(time.monotonic() - start, 5), phase=phase, **machine(), **counters(proc.pid))
                if not rows:
                    writer = csv.DictWriter(f, fieldnames=[*row, "joules", "watts", "cpu_cores", "compute_pct", "render_pct"])
                    writer.writeheader()
                else:
                    prev = rows[-1]
                    dt = row["t"] - prev["t"]
                    energy = (row["energy_uj"] - prev["energy_uj"] if row["energy_uj"] is not None and prev["energy_uj"] is not None else -1)
                    if energy >= 0:
                        row["joules"] = energy / 1e6
                        row["watts"] = round(row["joules"] / dt, 2)
                    row["cpu_cores"] = round(max(row["ticks"] - prev["ticks"], 0) / (TICKS * dt), 2)
                    if row["drm_clients"] and prev["drm_clients"]:
                        for key in ("compute", "render"):
                            delta = row[key + "_ns"] - prev[key + "_ns"]
                            if delta >= 0:
                                row[key + "_pct"] = round(delta / (dt * 1e7), 2)
                rows.append(row)
                writer.writerow(row)
                f.flush()
                if (row["gpu_c"] or 0) >= 85 or (row["cpu_c"] or 0) >= 96 or row["thermal"]:
                    reason = "temperature guard"
                elif row["available_mib"] < 1250 or row["swap_mib"] - rows[0]["swap_mib"] > 1024:
                    reason = "memory guard"
                elif row["t"] > timeout:
                    reason = "timeout"
                if reason:
                    break
                time.sleep(interval)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
    summary = {"command": command, "returncode": proc.returncode, "stop": reason,
               "units": "min, mean, max", "all": describe(rows) if rows else {}}
    summary["settings"] = {k: os.environ[k] for k in (
        "SERINA_THREADS", "SERINA_CONTEXT", "SERINA_CHUNK", "SERINA_MTP", "SERINA_ACCEL", "AILA_Q4E_PLE_PREFETCH",
        "AILA_Q4E_SKIP_VISION", "AILA_Q4E_PREFILL_EXPERT_XMX_GATE_ROWS",
        "AILA_Q4E_CPU_HANDOFF_SPIN_US", "AILA_Q4E_VRAM_RESERVE_MB", "SERINA_TPS", "SERINA_RELEASE_CACHE", "SERINA_API_CONTEXT"
    ) if k in os.environ}
    active = [s for s in rows if (s["vram_mib"] or 0) > 1024]
    if active:
        summary["vram_over_1GiB"] = describe(active)
    for label in ("bench", "chat"):
        # Only include energy deltas with both samples in the measured phase.
        pairs = [(prev, row) for prev, row in zip(rows, rows[1:]) if prev["phase"] == row["phase"] == label]
        if pairs:
            summary[label] = describe([row for _, row in pairs])
            summary[label]["seconds"] = round(sum(row["t"] - prev["t"] for prev, row in pairs), 3)
            for key in ("swap_in_pages", "swap_out_pages"):
                summary[label][key] = sum(row[key] - prev[key] for prev, row in pairs)
    summary["generation"] = generation_stats(folder)
    text = (folder / "stdout").read_text(errors="replace")
    long_answers = [(int(ms), float(rate)) for ms, n, rate in
                    re.findall(r"^\[TTFT: (\d+)ms, (\d+) tokens, ([0-9.]+) tok/s\]", text, re.M)
                    if int(n) >= 128]
    if long_answers:
        summary["stream"] = dict(count=len(long_answers),
                                 median_ttft_ms=stats.median(t for t, _ in long_answers),
                                 median_decode_tps=round(stats.median(v for _, v in long_answers), 2))
    for kind, tokens, rate in re.findall(r"^\s*(pp|tg)\s+(\d+)\s+([0-9.]+)\s", text, re.M):
        summary[kind] = {"tokens": int(tokens), "tokens_per_second": float(rate)}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print_report(name, summary)
    return proc.returncode or int(bool(reason))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name) or not args.command:
        parser.error("Pass a run name and a command")
    sys.exit(run(args.name, args.command))
