"""Draw docs/media/hero.png from a dashboard snapshot of one CI run.

python docs/make_hero.py docs/media/hero_snapshot.json docs/media/hero.png

The snapshot holds the last 14 days of realized CAISO demand ("history"), the out-of-sample prediction for the
latest known 24 h ("latest") and the next-24 h forecast ("forecast"), with 80 % / 95 % prediction intervals.
"""
import json
import sys
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


def series(rows, key="y"):
    t = [datetime.fromisoformat(r["t"].replace("Z", "+00:00")) for r in rows]
    return t, [r[key] / 1000 for r in rows]


snap = json.load(open(sys.argv[1]))
out = sys.argv[2]

fig, ax = plt.subplots(figsize=(11, 4.2), dpi=130)
th, yh = series(snap["history"])
ax.plot(th, yh, color="#30343a", lw=1.3, label="Realized demand (EIA)")
for name, color in (("latest", "#2f6f9f"), ("forecast", "#b06f17")):
    rows = snap[name]
    t, y = series(rows)
    _, lo95 = series(rows, "lo95")
    _, hi95 = series(rows, "hi95")
    _, lo80 = series(rows, "lo80")
    _, hi80 = series(rows, "hi80")
    ax.fill_between(t, lo95, hi95, color=color, alpha=0.13, lw=0)
    ax.fill_between(t, lo80, hi80, color=color, alpha=0.25, lw=0)
    label = "Latest 24 h, out-of-sample prediction" if name == "latest" else "Next 24 h forecast"
    ax.plot(t, y, color=color, lw=2.0, label=label + " (80 / 95 % bands)")
ax.set_ylabel("CAISO demand (GW)")
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.grid(alpha=0.25)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=3)
ax.set_title(f"{snap.get('region', 'CAISO')} hourly demand: production LightGBM model, daily CI run", loc="left", fontsize=11)
fig.tight_layout()
fig.savefig(out)
print("wrote", out)
