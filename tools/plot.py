"""Plot two measured runs using seconds from first prefill, omitting model load."""
import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def samples(name):
    path = ROOT / ".local/results" / name
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', name) or not (path / 'summary.json').exists():
        raise SystemExit("Expected a finished measurement in .local/results")
    groups = defaultdict(list)
    with (path / 'samples.csv').open() as f:
        rows = list(csv.DictReader(f))
    start = next(float(s['t']) for s in rows if s['phase'] == 'chat')
    for prev, row in zip(rows, rows[1:]):
        if prev['phase'] == row['phase'] == 'chat' and row['watts'] and row['gpu_c']:
            groups[int(float(row['t']) - start)].append(row)
    return groups


if len(sys.argv) != 3:
    raise SystemExit("Usage: python3 -I tools/plot.py uncapped-run balanced-run > docs/balance.svg")
series = [(samples(sys.argv[1]), "#ba5b26"), (samples(sys.argv[2]), "#04776b")]
end = (max(max(data) for data, _ in series) // 20 + 1) * 20
print('''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 580" width="960" height="580">
<title>Project Serina · A770 · 18 consecutive responses</title>
<rect width="960" height="580" rx="18" fill="#f8faf9"/>
<g font-family="Arial, sans-serif" fill="#153737">
<text x="38" y="49" font-size="25" font-weight="bold">A770 · 18 consecutive responses</text>
<text x="39" y="78" font-size="15" fill="#456161">Same prompts · 384 tokens each · One-second averages from first prefill</text>
<path d="M641 46h28" stroke="#ba5b26" stroke-width="4"/>
<text x="681" y="52" font-size="17">Uncapped</text>
<path d="M778 46h28" stroke="#04776b" stroke-width="4"/>
<text x="818" y="52" font-size="17">60 tokens/s</text>''')
for top, key, title, ticks in ((136, 'gpu_c', 'GPU temperature / °C', (50, 60, 70, 80)),
                                (365, 'watts', 'GPU power / W', (40, 80, 120, 160, 200))):
    def pos_y(v):
        return top + 154 * (ticks[-1] - v) / (ticks[-1] - ticks[0])

    print(f'<text x="38" y="{top - 18}" font-size="16" font-weight="bold">{title}</text>')
    for tick in ticks:
        y = pos_y(tick)
        print(f'<path d="M82 {y}h832" stroke="#d8e1df"/>')
        print(f'<text x="66" y="{y + 5}" text-anchor="end" font-size="14" fill="#547071">{tick}</text>')
    for i in range(0, end + 1, 20):
        print(f'<text x="{82 + 832*i/end}" y="{top+176}" text-anchor="middle" font-size="14" fill="#547071">{i}</text>')
    for data, color in series:
        coords = []
        for t, group in data.items():
            value = statistics.mean(float(s[key]) for s in group)
            x = 82 + 832 * (t + 0.5) / end
            coords.append(f'{x:.1f},{pos_y(value):.1f}')
        print(f'<polyline fill="none" stroke="{color}" stroke-width="2.7" stroke-linejoin="round" points="{" ".join(coords)}"/>')
print('<text x="498" y="566" text-anchor="middle" font-size="15" fill="#456161">Elapsed time (s)</text></g></svg>')
