"""Reference sanity check only. No features or segments leave this process."""

from __future__ import annotations
from itertools import product
import math

import soundfile as sf
import numpy as np
from scipy.signal import resample_poly, correlate

from . import observations as ob, study as st, registry as reg

RATE = 8000


def waveform(r):
    x, sr = sf.read(reg.verify(r), dtype="float64")
    g = math.gcd(RATE, sr)
    y = resample_poly(x, RATE // g, sr // g)
    if y.ndim != 1 or np.std(y) < 1e-6 or not np.isfinite(y).all():
        raise ValueError("Empty reference")
    return y


def maximum(a, b, *, duration=0.75, rate=RATE):
    """Overlap Pearson coefficient over shifts, ignoring nearly silent regions."""
    na, nb = len(a), len(b)
    minimum = int(round(duration * rate))
    if minimum <= 0 or min(na, nb) < minimum:
        raise ValueError("Insufficient duration")
    lag = np.arange(minimum - nb, na - minimum + 1)
    la = np.maximum(0, lag)
    lb = np.maximum(0, -lag)
    n = np.minimum(na - la, nb - lb)
    cross = correlate(a, b, mode="full", method="fft")[lag + nb - 1]

    def moments(x, left):
        def sub(y):
            p = np.r_[0.0, np.cumsum(y, dtype=np.float64)]
            return p[left + n] - p[left]

        s = sub(x)
        return s, sub(x * x) - s * s / n

    m, u = moments(a, la)
    q, v = moments(b, lb)
    ok = (u >= 0.04 * n * np.var(a)) & (v >= 0.04 * n * np.var(b))
    if not ok.any():
        raise ValueError("No active overlap")
    z = np.zeros(len(ok))
    z[ok] = (cross[ok] - m[ok] * q[ok] / n[ok]) / np.sqrt(u[ok] * v[ok])
    i = int(np.argmax(abs(z)))
    if not np.isfinite(z).all() or abs(z[i]) > 1.00001:
        raise ValueError("Invalid overlap")
    return dict(
        absolute=float(abs(z[i])),
        polarity=float(np.sign(z[i])),
        lag_samples=int(lag[i]),
        overlap_samples=int(n[i]),
    )


def main():
    rows = [r for r in st.read(reg.REFS) if r["sp"] == "welt"]
    x = {r["id"]: waveform(r) for r in rows}
    items = []
    for a, b in product(rows, repeat=2):
        if a["arm"] == "ind" and b["arm"] != "ind":
            items.append(
                dict(
                    ind=a["id"],
                    material=b["id"],
                    role=b["arm"],
                    **maximum(x[a["id"]], x[b["id"]]),
                )
            )
    if len(items) != 444:
        raise ValueError("Unexpected count")
    st.save(
        ob.DOC / "independence.json",
        dict(
            pairs=items,
            code=st.sha(st.HERE / "independence.py"),
            source=st.sha(reg.REFS),
            rate=RATE,
            minimum_s=0.75,
            minimum_relative_rms=0.2,
        ),
    )
    for group in ("prompt", "f5ref", "extra"):
        vals = [v["absolute"] for v in items if v["role"] == group]
        print(group, len(vals), max(vals), flush=True)


if __name__ == "__main__":
    main()
