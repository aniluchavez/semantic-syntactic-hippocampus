import subprocess, wave, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"

import sys
SENT = sys.argv[1] if len(sys.argv) > 1 else "And people were either laughing or crying, mostly laughing."
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
words = SENT.split()
GAP = 0.06  # s between words
segs, bounds, t, sr = [], [], 0.0, None
for i, w in enumerate(words):
    fn = f"w{i}.wav"
    subprocess.run(["espeak-ng", "-v", "en-us", "-s", "160", "-w", fn, w.strip(",.")], check=True)
    with wave.open(fn) as f:
        sr = f.getframerate()
        x = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(float)
    # trim leading/trailing near-silence
    idx = np.where(np.abs(x) > 0.02 * np.abs(x).max())[0]
    x = x[idx[0]:idx[-1] + 1]
    pause = 0.18 if w.endswith(",") else GAP
    segs += [x, np.zeros(int(pause * sr))]
    bounds.append((t, t + len(x) / sr, w.strip(",.")))
    t += len(x) / sr + pause
y = np.concatenate(segs); y /= np.abs(y).max()
with wave.open(f"example_sentence{TAG}.wav", "w") as f:
    f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr)
    f.writeframes((y * 32767 * 0.9).astype(np.int16).tobytes())

tt = np.arange(len(y)) / sr
fig, ax = plt.subplots(figsize=(12, 3))
for k, (a, b, w) in enumerate(bounds):
    if k % 2 == 0:
        ax.axvspan(a, b, color="#F0F0F0", zorder=0, lw=0)
    ax.text((a + b) / 2, 1.08, w, ha="center", va="bottom", fontsize=12)
ax.plot(tt, y, color="#333333", lw=0.5, zorder=2)
ax.set_xlim(0, tt[-1]); ax.set_ylim(-1.05, 1.25)
ax.set_xlabel("time (s)", fontsize=11)
ax.set_yticks([])
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"example_waveform{TAG}.{ext}", dpi=200, bbox_inches="tight")
print("dur", round(tt[-1], 2), "s")
