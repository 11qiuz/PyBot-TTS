"""Paired evaluation of the unvoiced quantile calibration (UVQ) on held-out text.

Run from the repository root with:
    python -m exp_20_pybot_larynx.clone.probe_uv_quantile <output-directory> [--page PAGE]

Enrolment is the first three recordings of each speaker; every other recording
is synthesised from its own text and scored against its own audio. The
calibration itself only sees enrolment audio, so the held-out rows stay clean.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.build_c0_listening_page import Trial, render_page, trial_markup, wav_uri
from exp_20_pybot_larynx.clone.probe_english_frication import band_power, masks, summarize
from exp_20_pybot_larynx.clone.uv_quantile import UnvoicedQuantiles, calibrate, unvoiced_ratios
from exp_20_pybot_larynx.clone.verify_clone_melcd import REPO_ROOT, _active_slice, _read_wav, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import Recording, evaluation_sets
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine
import zlib

# (label, strength, gate_db). gate_db > 0 keeps only the "clearly too bright" frames.
VARIANTS = (
    ("uvq35", 0.35, 0.0),
    ("uvq60", 0.60, 0.0),
    ("uvq35g4", 0.35, 4.0),
    ("uvq100g4", 1.00, 4.0),
)
MODES = ("v10",) + tuple(name for name, _s, _g in VARIANTS)
LISTEN_IDS = {"bdl_0003", "bdl_0007", "rms_0003", "rms_0007", "clb_0003", "slt_0003"}


def english_groups() -> list[tuple[str, str, list[Recording], list[Recording]]]:
    groups = []
    for lang, speaker, prompts, targets in evaluation_sets(False):
        if lang == "en":
            groups.append(("arctic", speaker, prompts, targets))
    manifest = REPO_ROOT / "exp_20_pybot_larynx/crossling_data/ljspeech_s11/manifest.json"
    rows = json.loads(manifest.read_text(encoding="utf-8"))["utterances"]

    def picks(split: str, count: int) -> list[Recording]:
        chosen = sorted((r for r in rows if r["split"] == split), key=lambda r: r["id"])[:count]
        return [Recording(r["id"], r["text"], REPO_ROOT / r["wav_path"]) for r in chosen]

    groups.append(("ljspeech", "ljspeech", picks("train", 3), picks("heldout", 4)))
    return groups


def capture_render(store: dict, transform=None):
    """Wrap the vocoder so the caller sees the final control before synthesis."""

    def render(ctrl: LarynxControl, **kwargs):
        store["ctrl"] = ctrl.copy()
        store.setdefault("kwargs", dict(kwargs))
        if transform is not None:
            ctrl = transform(ctrl)
        return synthesize_larynx_v2(ctrl, **kwargs)

    return render


def fit_calibration(eng, profile, prompts: list[Recording]) -> UnvoicedQuantiles:
    synth_ratios, real_ratios = [], []
    for prompt in prompts:
        ref = _rms_norm(_active_slice(_read_wav(prompt.path), prompt.start, prompt.stop), target_dbfs=-20)
        env, _f0, voiced, _bap = analyze_true_harmonic_env(ref, bap_scale=1.0)
        # The analysis grid can be coarser than N_FFT; keep Hz aligned with the bin count.
        hz = np.fft.rfftfreq(2 * (env.shape[1] - 1), 1.0 / SR)
        real_ratios.append(unvoiced_ratios(env, voiced, hz))

        seed = zlib.crc32(prompt.text.encode("utf-8")) % 1000000
        params = {"clone_profile_id": profile.profile_id, "seed": seed, "imitation_strength": 0.90}
        store: dict = {}
        with patch.object(engine, "synthesize_larynx_v2", capture_render(store)):
            eng.synthesize_segment(prompt.text, params, clip_id=f"fit_{prompt.uid}", clone_ceiling="release")
        ctrl = store["ctrl"]
        synth_ratios.append(unvoiced_ratios(
            ctrl.log_env, ctrl.voiced, np.fft.rfftfreq(int(ctrl.n_fft), 1.0 / float(ctrl.sr)),
        ))

    return UnvoicedQuantiles.fit(np.concatenate(synth_ratios), np.concatenate(real_ratios))


def score_row(ref: np.ndarray, waves: dict[str, np.ndarray], masks_source: tuple[np.ndarray, np.ndarray]) -> dict:
    powers = {name: band_power(wav) for name, wav in waves.items()}
    ref_powers = band_power(ref)
    ref_masks = masks(ref, ref_powers)
    result = {"reference": summarize(ref_powers, *ref_masks)}
    for name, power in powers.items():
        summary = summarize(power, *masks_source)
        summary["mel_lsd_db"] = round(float(compute_spectral_distances(ref, waves[name], sr=SR)["mel_lsd_db"]), 6)
        sanity = check_wav_sanity(waves[name], SR, expected_sr=SR)
        summary["sanity_ok"] = bool(sanity["ok"])
        if not summary["sanity_ok"]:
            raise ValueError(f"Audio sanity failed: {sanity['issues']}")
        result[name] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in summary.items()}
    for name in powers:
        for key in ("uv_high_over_low_db", "uv_high_vs_voiced_low_db", "uv_high_over_mid_db"):
            ref_value = result["reference"][key]
            value = result[name][key]
            error = abs(value - ref_value) if (value is not None and ref_value is not None) else None
            result[name][f"{key}_err"] = round(float(error), 6) if error is not None else None
    return result


def run(output_dir: Path, *, limit: int | None = None) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    eng = engine.LarynxStudioEngine()
    eng.ensure_ready()
    rows, calibrations, prompts_by_speaker = [], {}, {}
    for corpus, speaker, prompts, targets in english_groups():
        prompts_by_speaker[speaker] = [r.uid for r in prompts]
        if {r.text.strip().casefold() for r in prompts} & {r.text.strip().casefold() for r in targets}:
            raise ValueError(f"Enrolment transcript repeated in targets for {speaker}")
        profile = eng.extract_and_save_clone_profile(
            speaker, [r.path.read_bytes() for r in prompts], profile_id=f"paired_{speaker}", save_to_disk=False,
        )
        cal = fit_calibration(eng, profile, prompts)
        calibrations[speaker] = cal.to_dict()
        chosen = targets if limit is None else targets[:limit]
        for target in chosen:
            seed = zlib.crc32(target.text.encode("utf-8")) % 1000000
            params = {"clone_profile_id": profile.profile_id, "seed": seed, "imitation_strength": 0.90}
            ref = _active_slice(_read_wav(target.path), target.start, target.stop)
            ref = _rms_norm(ref, target_dbfs=-20)

            base_store: dict = {}
            with patch.object(engine, "synthesize_larynx_v2", capture_render(base_store)):
                base = eng.synthesize_segment(target.text, params, clip_id=target.uid, clone_ceiling="release")
            if "ctrl" not in base_store:
                raise ValueError(f"Control was not captured for {target.uid}")
            base_wav = _rms_norm(base.samples, target_dbfs=-20)

            waves = {"v10": base_wav}
            for name, strength, gate in VARIANTS:
                store: dict = {}
                transform = lambda ctrl, s=strength, g=gate: calibrate(ctrl, cal, strength=s, gate_db=g)[0]
                with patch.object(engine, "synthesize_larynx_v2", capture_render(store, transform)):
                    variant = eng.synthesize_segment(target.text, params, clip_id=target.uid, clone_ceiling="release")
                # Only the noise level changes, so the sample axis must stay identical.
                if len(variant.samples) != len(base.samples):
                    raise ValueError(f"Timing changed for {target.uid}")
                waves[name] = _rms_norm(variant.samples, target_dbfs=-20)

            masks_source = masks(base_wav, band_power(base_wav))
            row = {
                "id": target.uid, "corpus": corpus, "speaker": speaker, "text": target.text,
                "scores": score_row(ref, waves, masks_source),
            }
            if target.uid in LISTEN_IDS:
                for name, wav in waves.items():
                    (output_dir / f"{target.uid}_{name}.wav").write_bytes(engine.encode_wav_bytes(wav))
                (output_dir / f"{target.uid}_reference.wav").write_bytes(engine.encode_wav_bytes(ref))
            rows.append(row)
        print(f"{speaker}: {len(chosen)} held-out lines calibrated from {len(prompts)} clips", flush=True)

    report = {
        "sample_rate": SR, "variants": [{"name": n, "strength": s, "gate_db": g} for n, s, g in VARIANTS],
        "prompts": prompts_by_speaker, "calibrations": calibrations, "rows": rows,
        "summary": summarise(rows),
    }
    (output_dir / "scores.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return report


def summarise(rows: list[dict]) -> dict:
    out = {}
    for mode in MODES:
        mel = [r["scores"][mode]["mel_lsd_db"] for r in rows]
        uv = [r["scores"][mode]["uv_high_over_low_db_err"] for r in rows if r["scores"][mode]["uv_high_over_low_db_err"] is not None]
        vs = [r["scores"][mode]["uv_high_vs_voiced_low_db_err"] for r in rows if r["scores"][mode]["uv_high_vs_voiced_low_db_err"] is not None]
        wins = sum(r["scores"][mode]["mel_lsd_db"] < r["scores"]["v10"]["mel_lsd_db"] for r in rows)
        uv_wins = sum(
            r["scores"][mode]["uv_high_over_low_db_err"] < r["scores"]["v10"]["uv_high_over_low_db_err"]
            for r in rows
            if r["scores"][mode]["uv_high_over_low_db_err"] is not None
            and r["scores"]["v10"]["uv_high_over_low_db_err"] is not None
        )
        out[mode] = {
            "n": len(rows),
            "mel_lsd_median": round(float(np.median(mel)), 6),
            "uv_ratio_err_median": round(float(np.median(uv)), 6) if uv else None,
            "uv_vs_voiced_err_median": round(float(np.median(vs)), 6) if vs else None,
            "mel_wins": int(wins),
            "uv_wins": int(uv_wins),
        }
    return out


def by_speaker(rows: list[dict]) -> dict:
    speakers = sorted({r["speaker"] for r in rows})
    out = {}
    for speaker in speakers:
        subset = [r for r in rows if r["speaker"] == speaker]
        out[speaker] = {mode: round(float(np.median([r["scores"][mode]["mel_lsd_db"] for r in subset])), 4) for mode in MODES}
    return out


def listening_page(report: dict, out: Path, dest: Path) -> None:
    rows = {r["id"]: r for r in report["rows"]}
    cases = (
        ("BDL · 只压明显过亮", "bdl_0003", "uvq100g4", "v10"),
        ("BDL · 中等校准", "bdl_0007", "v10", "uvq60"),
        ("RMS · 只压明显过亮", "rms_0003", "uvq100g4", "v10"),
        ("RMS · 轻度校准", "rms_0007", "uvq35", "v10"),
        ("CLB · 只压明显过亮", "clb_0003", "v10", "uvq100g4"),
        ("SLT · 中等校准", "slt_0003", "uvq60", "v10"),
    )
    labels = {"v10": "当前 V10", "uvq35": "轻度校准", "uvq60": "中等校准",
              "uvq35g4": "只压明显过亮（轻）", "uvq100g4": "只压明显过亮（重）"}
    cards = []
    for title, uid, a, b in cases:
        if uid in rows:
            cards.append(trial_markup(
                Trial(title, uid, a, b), rows[uid], out,
                wav_uri(out, uid, "reference"), len(cards) + 1,
                acceptance=True, labels=labels, lang="en",
            ))
    summary = report["summary"]
    table = "".join(
        f"<tr><td>{labels.get(mode, mode)}</td><td>{s['mel_lsd_median']:.3f}</td>"
        f"<td>{'' if s['uv_ratio_err_median'] is None else f'{s['uv_ratio_err_median']:.2f}'}</td>"
        f"<td>{s['mel_wins']}/{s['n']}</td><td>{s['uv_wins']}/{s['n']}</td></tr>"
        for mode, s in summary.items()
    )
    page = render_page(
        cards, [],
        title="PyBotTTS · 清音高频分布校准",
        intro="先听真人原声，再听 A、B 两句合成。两段文字、时长、音高和浊音部分完全相同，只有清音的高频噪声量不同。",
        core_label="清音摩擦对照",
        more_label="展开更多对照",
        acceptance=True,
    )
    note = f"""<details class="more"><summary>查看实验结果</summary>
<p>每个说话人只用建档的三段录音拟合校准，其余录音按自身文本合成并评分。
高频量误差是清音 3.5–7 kHz 对 120–1500 Hz 能量比与该句真人录音之差的绝对值。</p>
<table><thead><tr><th scope="col">版本</th><th scope="col">整句 Mel 误差 / dB</th>
<th scope="col">高频量误差 / dB</th><th scope="col">Mel 更低的句数</th><th scope="col">高频更接近的句数</th></tr></thead>
<tbody>{table}</tbody></table></details>"""
    dest.write_text(
        page.replace("</main>", note + "</main>").replace(
            "</style>",
            "table{border-collapse:collapse;margin:.75rem 0;font-variant-numeric:tabular-nums}"
            "th,td{padding:.3rem .65rem;border-bottom:1px solid var(--line);text-align:right}"
            "th:first-child,td:first-child{text-align:left}</style>",
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--page", type=Path)
    parser.add_argument("--limit", type=int, default=None, help="Only score the first N held-out lines per speaker")
    parser.add_argument("--per-speaker", type=int, default=None,
                        help="Alias for --limit, kept for reproducible subsets")
    args = parser.parse_args()
    limit = args.limit if args.limit is not None else args.per_speaker
    result = run(args.output_dir, limit=limit)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    if args.page:
        listening_page(result, args.output_dir, args.page)
