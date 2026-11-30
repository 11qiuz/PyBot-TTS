"""Held-out phase-profile test for a 5 ms synthesis clock in unvoiced audio."""
import json

import numpy as np
from scipy import ndimage, signal

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone.audit_buzz_baseline import OUT, fresh_inputs, heard_inputs, voiced_features


def blocks(y):
    # Keep only complete, nonoverlapping 40 ms blocks that are active and unvoiced
    # throughout. A rolling, origin-independent envelope removes level differences.
    _, voiced = voiced_features(y)
    count = min(len(y) // 960, len(voiced) // 8)
    audio = y[:count * 960].reshape(-1, 960)
    power = (audio ** 2).mean(axis=1)
    high = signal.sosfiltfilt(signal.butter(4, [3500, 7000], btype="bandpass", fs=SR, output="sos"), y) ** 2
    locally = ndimage.gaussian_filter1d(high, sigma=120)
    norm = high / np.maximum(locally, locally.max() * 1e-5)
    valid = ~voiced[:count * 8].reshape(-1, 8).any(axis=1) & (power > power.max() * 1e-3)
    return np.flatnonzero(valid), norm


def phase_metrics(selected, norm, period):
    profiles = []
    for index in selected:
        sample = index * 960 + np.arange(960)
        phase = sample % period
        values = np.bincount(phase, norm[sample]) / np.bincount(phase)
        profiles.append(values / values.mean())
    if len(profiles) < 4:
        return None
    train_test = [np.mean(rows, axis=0) for rows in (profiles[::2], profiles[1::2])]
    observed = []
    for train, test in [train_test, train_test[::-1]]:
        broad = ndimage.gaussian_filter1d(train, 12, mode="wrap")
        broad_test = ndimage.gaussian_filter1d(test, 12, mode="wrap")
        fine_train = ndimage.uniform_filter1d(train, 9, mode="wrap")
        fine_test = ndimage.uniform_filter1d(test, 9, mode="wrap")
        peak = np.argmax(fine_train)
        narrow_peak = np.argmax(fine_train - broad)
        half_width = fine_train[peak] - (fine_train[peak] - 1) / 2
        lifted = np.r_[fine_train > half_width, fine_train > half_width, fine_train > half_width]
        offset = period + peak
        left, right = np.flatnonzero(~lifted[:offset]), np.flatnonzero(~lifted[offset:])
        width = (offset + right[0] - left[-1] - 1) if len(left) and len(right) else period
        observed.append([fine_test[peak] - 1, (fine_test-broad_test)[narrow_peak],
                         broad_test[np.argmax(broad)] - 1, width / SR * 1000])
    return dict(zip(("at_peak", "narrow", "broad", "width_ms"), np.mean(observed, axis=0)))


def summarize_fresh(rows):
    result = {}
    for name in ("at_peak", "narrow", "broad"):
        groups = {}
        for r in rows:
            profiles = [r["wave"][k]["profile"] for k in ("real", "studio", "corrected")]
            if any(p["120"] is None for p in profiles):
                continue
            effect = [p["120"][name] - .5 * (p["115"][name] + p["125"][name]) for p in profiles]
            groups.setdefault(r["sid"], []).append(effect[2] - effect[1])
        values = np.array([np.mean(groups[s]) for s in sorted(groups)])
        rng = np.random.default_rng(20261129)
        sample = rng.integers(len(values), size=(10000, len(values)))
        result[name] = dict(texts=len(groups), clips=sum(map(len, groups.values())),
                            shift=values.mean(), ci=np.quantile(values[sample].mean(axis=1), [.025, .975]).tolist())
    return result


def main():
    output = {}
    for tag, source in (("heard", heard_inputs()), ("fresh", fresh_inputs())):
        rows = []
        for meta, waves in source:
            row = dict(sp=meta["sp"], sid=meta["sid"], wave={})
            for name, y in waves.items():
                idx, norm = blocks(y)
                row["wave"][name] = dict(blocks=len(idx), profile={
                    p: phase_metrics(idx, norm, p) for p in (115, HOP, 125)})
            rows.append(row)
        output[tag] = rows
        (OUT / "hop.json").write_text(json.dumps(output, indent=2, allow_nan=False), "utf8")
    disk = json.loads((OUT / "hop.json").read_text("utf8"))
    (OUT / "hop_summary.json").write_text(json.dumps(summarize_fresh(disk["fresh"]), indent=2), "utf8")
    print("Wrote hop.json", flush=True)


if __name__ == "__main__":
    main()
