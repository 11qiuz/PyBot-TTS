#!/usr/bin/env python3
"""Kaggle CPU/RAM Runner for M11 (4-Register ZH+EN Bases) & M12 (Local Expert Field).

Pure NumPy/SciPy DSP (0.0 MB ML weights, allow_pickle=False, strict zero-leakage).
Workflow on Kaggle (30 GB RAM, direct internet):
  1. Locate PyBot-TTS repository root (`/kaggle/input/pybot-tts-repo`, zipped
     dataset layout auto-extracted to `/tmp/pybot_repo_extracted/`, or `--repo-root`).
  2. Insert both `repo_root` and `repo_root / "legacy"` onto `sys.path` and verify/
     install any missing pure-DSP/G2P dependencies (`soundfile`, `pypinyin`, etc.;
     NEVER installs `torch` or any neural/ML package).
  3. Resiliently download & extract Stage-2 ZH+EN corpora (`aishell3`, `vctk`,
     `libritts_r`) into `/tmp/scaling_corpora`, deleting compressed archives right
     after extraction and logging `/tmp` & `/kaggle/working` disk usage. Continues
     as long as >= 1 ZH and >= 1 EN corpus are available.
  4. Build the 4 native ZH+EN register bases (`zhen_male_bass`, `zhen_male_baritone`,
     `zhen_female_alto`, `zhen_female_bright`) + `{zh,en}` profiles/pools into
     `/kaggle/working/hq_packs/`.
  5. Fit M12 `PiecewiseTimbreExperts` (`K=24`) on 200+ non-locked ZH+EN speakers
     with strict zero-leakage assertions -> `/kaggle/working/hq_packs/local_experts_zhen_200spk.npz`.
  6. Verify every generated `.npz` with `allow_pickle=False`, write `build_summary.json`,
     and archive ONLY `/kaggle/working/hq_packs/` -> `/kaggle/working/hq_packs.zip`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import zipfile

import numpy as np

DEFAULT_WORK_ROOT = Path("/kaggle/working")
DEFAULT_CACHE_ROOT = Path("/tmp/scaling_corpora")
DEFAULT_OUT_DIR = DEFAULT_WORK_ROOT / "hq_packs"
DEFAULT_ZIP_PATH = DEFAULT_WORK_ROOT / "hq_packs.zip"
DEFAULT_EXTRACT_ROOT = Path("/tmp/pybot_repo_extracted")
DEFAULT_CORPORA = ("aishell3", "vctk", "libritts_r")

_REQUIRED_PURE_DSP_DEPS: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("soundfile", "soundfile"),
    ("pyarrow", "pyarrow"),
    ("sklearn", "scikit-learn"),
    ("nltk", "nltk"),
)
_OPTIONAL_PURE_G2P_DEPS: tuple[tuple[str, str], ...] = (
    ("pypinyin", "pypinyin"),
)
_FORBIDDEN_ML_PKGS: frozenset[str] = frozenset(
    {
        "torch",
        "torchaudio",
        "torchvision",
        "speechbrain",
        "faster_whisper",
        "faster-whisper",
        "whisper",
        "ctranslate2",
        "transformers",
        "onnxruntime",
        "tensorflow",
    }
)


def _is_repo_root(cand: Path) -> bool:
    return (cand / "exp_20_pybot_larynx" / "__init__.py").is_file()


def _extract_kaggle_repo_zips(input_roots: list[Path], extract_root: Path = DEFAULT_EXTRACT_ROOT) -> Path | None:
    """Handle Kaggle datasets uploaded as zipped sub-archives (`exp_20_pybot_larynx.zip`, `legacy.zip`, etc.)."""
    zip_paths: list[Path] = []
    for root in input_roots:
        if not root.is_dir():
            continue
        for zp in sorted(root.rglob("*.zip")):
            if zp.is_file():
                zip_paths.append(zp)
    if not zip_paths:
        return None

    extract_root.mkdir(parents=True, exist_ok=True)
    for zp in zip_paths:
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                names = zf.namelist()
                if not any("exp_20_pybot_larynx" in n or "legacy" in n or zp.stem in ("exp_20_pybot_larynx", "legacy") for n in names):
                    continue
                if zp.stem in ("exp_20_pybot_larynx", "legacy") and not any(
                    n.startswith(f"{zp.stem}/") for n in names
                ):
                    target = extract_root / zp.stem
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target = extract_root
                print(f"[Kaggle-M11] Extracting repo zip {zp} -> {target}", flush=True)
                zf.extractall(target)
        except zipfile.BadZipFile:
            continue

    if _is_repo_root(extract_root):
        return extract_root.resolve()
    for hit in sorted(extract_root.glob("**/exp_20_pybot_larynx/__init__.py")):
        return hit.parents[1].resolve()
    return None


def _locate_repo_root(explicit: Path | None = None, *, file_override: Path | None = None) -> Path:
    """Resolve PyBot-TTS repository root on Kaggle or local machine without unguarded `parents[3]`."""
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir():
        top_items = sorted(p.name for p in kaggle_in.iterdir())
        print(f"[Kaggle-M11] /kaggle/input contents: {top_items}", flush=True)

    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_root = os.environ.get("PYBOT_REPO_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    candidates.extend(
        [
            Path("/kaggle/input/pybot-tts-repo"),
            Path("/kaggle/input/pybot-tts-repo/PyBot-TTS"),
            Path("/kaggle/working/PyBot-TTS"),
            DEFAULT_EXTRACT_ROOT,
        ]
    )

    me = Path(file_override if file_override is not None else __file__).resolve()
    if len(me.parents) > 3:
        candidates.append(me.parents[3])
    elif len(me.parents) > 2:
        candidates.append(me.parents[2])

    for cand in candidates:
        if _is_repo_root(cand):
            return cand.resolve()

    if kaggle_in.is_dir():
        for hit in sorted(kaggle_in.rglob("exp_20_pybot_larynx/__init__.py")):
            return hit.parents[1].resolve()
        extracted = _extract_kaggle_repo_zips(
            [Path("/kaggle/input/pybot-tts-repo"), kaggle_in],
            extract_root=DEFAULT_EXTRACT_ROOT,
        )
        if extracted is not None:
            return extracted

    for cand in candidates:
        if cand.is_dir():
            for hit in sorted(cand.rglob("exp_20_pybot_larynx/__init__.py")):
                return hit.parents[1].resolve()
        extracted = _extract_kaggle_repo_zips([cand], extract_root=DEFAULT_EXTRACT_ROOT)
        if extracted is not None:
            return extracted

    raise FileNotFoundError(
        "Could not locate PyBot-TTS repo root containing exp_20_pybot_larynx/__init__.py"
    )


def _setup_repo_sys_path(repo_root: Path) -> None:
    """Put both `repo_root` and `repo_root/legacy` on `sys.path` cleanly."""
    for p_add in (Path(repo_root) / "legacy", Path(repo_root)):
        if p_add.is_dir():
            s_add = str(p_add)
            if s_add not in sys.path:
                sys.path.insert(0, s_add)


def _ensure_pure_dsp_deps() -> dict[str, Any]:
    """Install only missing pure-DSP/G2P pip dependencies (never torch/neural packages)."""
    missing_req = [pkg for mod, pkg in _REQUIRED_PURE_DSP_DEPS if importlib.util.find_spec(mod) is None]
    missing_opt = [pkg for mod, pkg in _OPTIONAL_PURE_G2P_DEPS if importlib.util.find_spec(mod) is None]

    for pkg in missing_req + missing_opt:
        norm_pkg = pkg.strip().lower().split("[", 1)[0]
        if norm_pkg in _FORBIDDEN_ML_PKGS:
            raise AssertionError(f"Refusing to install forbidden ML package: {pkg}")

    installed: list[str] = []
    if missing_req:
        print(f"[Kaggle-M11] Installing missing pure-DSP deps: {missing_req}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing_req])
        installed.extend(missing_req)

    if missing_opt:
        try:
            print(f"[Kaggle-M11] Installing optional pure-G2P deps: {missing_opt}", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing_opt])
            installed.extend(missing_opt)
        except Exception as exc:
            print(f"[Kaggle-M11] Optional pure-G2P pip install skipped ({exc})", flush=True)

    return {"installed": installed, "required_missing": missing_req, "optional_missing": missing_opt}


def _log_disk_usage(label: str, cache_root: Path, out_dir: Path) -> None:
    """Log free/used disk space on `/tmp` and `/kaggle/working` (or active fallbacks)."""
    tmp_probe = Path("/tmp") if Path("/tmp").exists() else Path(cache_root)
    work_probe = DEFAULT_WORK_ROOT if DEFAULT_WORK_ROOT.exists() else Path(out_dir)
    stats: list[str] = []
    for tag, p in (("/tmp", tmp_probe), ("/kaggle/working", work_probe)):
        try:
            du = shutil.disk_usage(p)
            stats.append(f"{tag}: free={du.free / (1024**3):.2f}GB / total={du.total / (1024**3):.2f}GB")
        except OSError:
            pass
    print(f"[Kaggle-M11] Disk [{label}] | " + " | ".join(stats), flush=True)


def _is_link_or_junction(path: Path) -> bool:
    """Return True for POSIX/Windows symlinks or Windows directory junctions."""
    if path.is_symlink():
        return True
    isj = getattr(os.path, "isjunction", None)
    if callable(isj) and isj(path):
        return True
    try:
        return path.exists() and path.resolve() != path.absolute()
    except OSError:
        return False


def _link_premounted_kaggle_corpora(
    cache_root: Path,
    *,
    input_root: Path = Path("/kaggle/input"),
) -> dict[str, str]:
    """Symlink pre-mounted Kaggle corpora (`aishell3`, `vctk`, `libritts`/`libritts_r`) into `cache_root`."""
    linked: dict[str, str] = {}
    in_p = Path(input_root)
    if not in_p.is_dir():
        return linked

    cand_dirs: list[Path] = []
    for p in sorted(in_p.iterdir()):
        if p.is_dir():
            cand_dirs.append(p)
    ds_root = in_p / "datasets"
    if ds_root.is_dir():
        for owner_dir in sorted(ds_root.iterdir()):
            if owner_dir.is_dir():
                for slug_dir in sorted(owner_dir.iterdir()):
                    if slug_dir.is_dir():
                        cand_dirs.append(slug_dir)

    corpus_match_rules: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("aishell3", ("aishell3", "aishell-3", "aishell_3")),
        ("vctk", ("vctk",)),
        ("libritts_r", ("libritts_r", "libritts-r", "libritts")),
    )

    Path(cache_root).mkdir(parents=True, exist_ok=True)
    for cid, tokens in corpus_match_rules:
        dst = Path(cache_root) / cid
        if dst.exists() or dst.is_symlink():
            continue
        matched_src: Path | None = None
        for cand in cand_dirs:
            nm = cand.name.lower()
            if any(tok in nm for tok in tokens):
                matched_src = cand
                break
        if matched_src is None:
            continue
        try:
            os.symlink(matched_src, dst, target_is_directory=True)
        except OSError:
            if os.name == "nt":
                subprocess.check_call(
                    ["cmd", "/c", "mklink", "/J", str(dst), str(matched_src)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                raise
        linked[cid] = str(matched_src)
        print(f"[Kaggle-M11] Linked pre-mounted corpus {cid}: {dst} -> {matched_src}", flush=True)
    return linked


def _cleanup_downloaded_archives(corpus_dir: Path, archive_name: str) -> list[str]:
    """Delete raw compressed archives inside `corpus_dir` right after extraction (never mutating symlinks)."""
    c_dir = Path(corpus_dir)
    if _is_link_or_junction(c_dir):
        return []
    try:
        resolved = c_dir.resolve()
        if str(resolved).startswith("/kaggle/input"):
            return []
    except OSError:
        return []
    removed: list[str] = []
    targets = [c_dir / archive_name]
    for pat in ("*.tar.gz", "*.tgz", "*.tar.bz2", "*.zip", "*.part"):
        targets.extend(c_dir.glob(pat))
    seen: set[Path] = set()
    for p in targets:
        if p in seen or not p.is_file() or p.is_symlink():
            continue
        seen.add(p)
        p.unlink(missing_ok=True)
        removed.append(str(p))
    return removed


def _verify_npz_no_pickle(out_dir: Path) -> list[dict[str, Any]]:
    """Verify every `.npz` file in `out_dir` loads with `allow_pickle=False`."""
    verified: list[dict[str, Any]] = []
    for npz_p in sorted(Path(out_dir).rglob("*.npz")):
        with np.load(npz_p, allow_pickle=False) as arc:
            keys = list(arc.files)
        verified.append(
            {
                "path": str(npz_p.relative_to(out_dir)),
                "size_mb": round(npz_p.stat().st_size / (1024.0 * 1024.0), 3),
                "n_arrays": len(keys),
                "allow_pickle": False,
            }
        )
    return verified


def _run_m12_expert_fit(
    *,
    cache_root: Path,
    out_dir: Path,
    n_experts: int = 24,
    max_speakers: int = 280,
    max_utts_per_spk: int = 10,
    workers: int = 4,
) -> dict[str, Any]:
    """Fit M12 `PiecewiseTimbreExperts` (`K=24`) on non-locked ZH+EN speakers (`allow_pickle=False`)."""
    from exp_20_pybot_larynx.clone.local_expert_field import (
        LocalExpertConfig,
        PiecewiseTimbreExperts,
    )
    from exp_20_pybot_larynx.clone.probe_m12_scaling_curve import (
        _decode_events,
        _prepare_m12_donor_cache_job,
        _scan_corpora_dir_donors,
    )
    from exp_20_pybot_larynx.clone.scaled_timbre_field import ScaledTrainingUtterance
    from exp_20_pybot_larynx.multilingual.fetch_multispk_scaling_corpora import (
        is_locked_speaker,
        is_locked_utterance,
        load_locked_exclusions,
    )

    t_m12 = time.perf_counter()
    excl = load_locked_exclusions()
    specs = _scan_corpora_dir_donors(
        Path(cache_root),
        {"locked_speakers": set(excl.speakers)},
        max_per_spk=max_utts_per_spk,
    )
    safe_specs: list[dict[str, Any]] = []
    for sp in specs:
        spk_id = str(sp["speaker"])
        if is_locked_speaker(spk_id, excl):
            raise AssertionError(f"M12 zero-leakage violation: locked speaker {spk_id!r}")
        kept_utts = [
            u
            for u in sp.get("train_utts", [])
            if not is_locked_utterance(
                str(u.get("uid", "")), str(u.get("text", "")), excl, lang=str(sp.get("lang", ""))
            )
        ]
        if len(kept_utts) < 2:
            continue
        safe_specs.append({**sp, "train_utts": kept_utts})
        if len(safe_specs) >= max_speakers:
            break

    if not safe_specs:
        return {"status": "skipped_no_stage2_m12_donors", "n_donors": 0}

    with tempfile.TemporaryDirectory(prefix="m12_cache_") as tmp_cache:
        cache_dir = Path(tmp_cache)
        jobs = [(d, cache_dir) for d in safe_specs]
        n_skipped = 0
        if workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
                futs = {ex.submit(_prepare_m12_donor_cache_job, job): job[0]["speaker"] for job in jobs}
                for fut in as_completed(futs):
                    spk_nm = futs[fut]
                    try:
                        res_s = fut.result()
                        if isinstance(res_s, str) and ":skip" in res_s:
                            n_skipped += 1
                    except Exception as exc:
                        n_skipped += 1
                        print(f"[Kaggle-M12] Skipping donor {spk_nm}: {type(exc).__name__}: {exc}", flush=True)
        else:
            for job in jobs:
                try:
                    res_s = _prepare_m12_donor_cache_job(job)
                    if isinstance(res_s, str) and ":skip" in res_s:
                        n_skipped += 1
                except Exception as exc:
                    n_skipped += 1
                    print(f"[Kaggle-M12] Skipping donor {job[0]['speaker']}: {type(exc).__name__}: {exc}", flush=True)
        if n_skipped:
            print(f"[Kaggle-M12] Donor cache complete (n_skipped={n_skipped}/{len(jobs)})", flush=True)

        donor_enr: dict[str, np.ndarray] = {}
        donor_f0: dict[str, float] = {}
        all_utts: list[ScaledTrainingUtterance] = []
        for sp in safe_specs:
            spk = str(sp["speaker"])
            npz_p = cache_dir / f"{spk}.npz"
            if not npz_p.is_file():
                continue
            with np.load(npz_p, allow_pickle=False) as arc:
                n_u = int(arc["n_utts"][0])
                if n_u < 1:
                    continue
                donor_enr[spk] = arc["enrollment"].astype(np.float64)
                donor_f0[spk] = float(arc["f0_med"][0]) if "f0_med" in arc else 0.0
                for i in range(n_u):
                    all_utts.append(
                        ScaledTrainingUtterance(
                            speaker=spk,
                            baseline=arc[f"x{i}"].astype(np.float64),
                            target=arc[f"y{i}"].astype(np.float64),
                            mask=arc[f"m{i}"].astype(bool),
                            f0_hz=arc[f"f0_{i}"].astype(np.float64),
                            events=_decode_events(arc[f"ev_ipa_{i}"], arc[f"ev_s_{i}"], arc[f"ev_e_{i}"])
                            if f"ev_ipa_{i}" in arc
                            else None,
                        )
                    )

    if len(donor_enr) < 2 or not all_utts:
        return {"status": "skipped_insufficient_m12_utts", "n_donors": len(donor_enr), "n_utts": len(all_utts)}

    cfg = LocalExpertConfig(n_experts=int(n_experts))
    model = PiecewiseTimbreExperts.fit(all_utts, donor_enr, cfg=cfg, donor_f0_meds=donor_f0)
    out_npz = Path(out_dir) / "local_experts_zhen_200spk.npz"
    model.save_npz(out_npz)

    reloaded = PiecewiseTimbreExperts.load_npz(out_npz)
    return {
        "status": "built",
        "path": str(out_npz),
        "n_experts": int(reloaded.cfg.n_experts),
        "n_donors": len(reloaded.donor_ids),
        "n_utts": len(all_utts),
        "size_mb": round(out_npz.stat().st_size / (1024.0 * 1024.0), 3),
        "allow_pickle": False,
        "elapsed_s": round(time.perf_counter() - t_m12, 2),
    }


def _zip_directory(src_dir: Path, zip_path: Path) -> dict[str, Any]:
    """Archive all files inside `src_dir` cleanly into `zip_path`."""
    zp = Path(zip_path)
    zp.parent.mkdir(parents=True, exist_ok=True)
    tmp_zp = zp.with_suffix(".zip.tmp")
    n_files = 0
    with zipfile.ZipFile(tmp_zp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
        for p in sorted(Path(src_dir).rglob("*")):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(src_dir)))
                n_files += 1
    os.replace(tmp_zp, zp)
    return {
        "zip_path": str(zp),
        "n_files": n_files,
        "size_mb": round(zp.stat().st_size / (1024.0 * 1024.0), 3),
    }


def run_pipeline(
    *,
    repo_root: Path | None = None,
    cache_root: Path = DEFAULT_CACHE_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    zip_path: Path = DEFAULT_ZIP_PATH,
    corpora: tuple[str, ...] = DEFAULT_CORPORA,
    proxy_url: str | None = None,
    skip_download: bool = False,
    clean_archives: bool = True,
    clean_corpora_after: bool = False,
    include_local: bool = False,
    local_smoke: bool = False,
    dry_run: bool = False,
    run_m12: bool = False,
    k_max: int = 6,
    max_zh_tokens: int = 48000,
    max_en_tokens: int = 48000,
    max_donors_per_lang: int = 40,
    target_utts_per_lang: int = 960,
    profile_n_utts: int = 24,
    m12_n_experts: int = 24,
    max_m12_speakers: int = 280,
    workers: int = 4,
) -> dict[str, Any]:
    """Execute full M11 + M12 scaling pipeline (or `--dry-run` check) and package `hq_packs.zip`."""
    t0 = time.perf_counter()
    resolved_repo = _locate_repo_root(repo_root)
    _setup_repo_sys_path(resolved_repo)

    deps_info: dict[str, Any] = {"skipped_dry_run": bool(dry_run)}
    if not dry_run:
        deps_info = _ensure_pure_dsp_deps()

    from exp_20_pybot_larynx.clone.local_expert_field import (
        LocalExpertConfig,
        PiecewiseTimbreExperts,
    )
    from exp_20_pybot_larynx.multilingual.build_zhen_multiregister_bases import (
        ZHEN_REGISTER_IDS,
        build_zhen_multiregister_bases,
    )
    from exp_20_pybot_larynx.multilingual.fetch_multispk_scaling_corpora import (
        ALL_SCALING_CORPUS_SPECS,
        discover_corpus_dir_speakers,
        download_and_extract_corpus,
        load_locked_exclusions,
    )

    if dry_run:
        excl = load_locked_exclusions()
        _ = LocalExpertConfig(n_experts=int(m12_n_experts))
        _ = PiecewiseTimbreExperts
        return {
            "schema": "kaggle_m11_m12_zhen_scaling_v3",
            "dry_run": True,
            "ml_weights_mb": 0.0,
            "allow_pickle": False,
            "repo_root": str(resolved_repo),
            "legacy_on_sys_path": str(resolved_repo / "legacy") in sys.path,
            "cache_root": str(cache_root),
            "out_dir": str(out_dir),
            "zip_path": str(zip_path),
            "corpora": {
                cid: ALL_SCALING_CORPUS_SPECS[cid].archive_name
                for cid in corpora
                if cid in ALL_SCALING_CORPUS_SPECS
            },
            "m11_registers": list(ZHEN_REGISTER_IDS),
            "m12_expert_config": {"n_experts": int(m12_n_experts), "max_speakers": int(max_m12_speakers)},
            "locked_exclusions": {
                "n_speakers": len(excl.speakers),
                "n_ja_ids": len(excl.ja_ids),
                "n_ko_ids": len(excl.ko_ids),
            },
            "clean_archives": bool(clean_archives),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    cache_p = Path(cache_root)
    cache_p.mkdir(parents=True, exist_ok=True)
    _log_disk_usage("startup", cache_p, out_p)

    excl = load_locked_exclusions()
    linked_corpora: dict[str, str] = {}
    fetch_results: list[dict[str, Any]] = []
    removed_archives: list[str] = []
    avail_by_lang: dict[str, list[str]] = {"zh": [], "en": []}

    if not skip_download and not local_smoke:
        linked_corpora = _link_premounted_kaggle_corpora(cache_p)
        for cid in corpora:
            spec = ALL_SCALING_CORPUS_SPECS.get(cid)
            if spec is None:
                fetch_results.append({"corpus_id": cid, "status": "unknown_corpus"})
                continue
            try:
                pre_spks = discover_corpus_dir_speakers(cid, cache_p / cid, excl)
            except Exception:
                pre_spks = []
            if pre_spks:
                res = {
                    "corpus_id": cid,
                    "status": "premounted_ready",
                    "dir": str(cache_p / cid),
                    "speakers": len(pre_spks),
                }
                fetch_results.append(res)
                print(f"[Kaggle-M11] Corpus {cid}: {res}", flush=True)
                if spec.lang in avail_by_lang:
                    avail_by_lang[spec.lang].append(cid)
                _log_disk_usage(f"after_{cid}", cache_p, out_p)
                continue

            try:
                res = download_and_extract_corpus(cid, cache_root=cache_p, proxy_url=proxy_url, timeout_s=30.0)
            except Exception as exc:
                res = {"corpus_id": cid, "status": "exception", "error": f"{type(exc).__name__}: {exc}"}
            fetch_results.append(res)
            print(f"[Kaggle-M11] Corpus {cid}: {res}", flush=True)

            if clean_archives:
                removed_archives.extend(_cleanup_downloaded_archives(cache_p / cid, spec.archive_name))

            try:
                spks = discover_corpus_dir_speakers(cid, cache_p / cid, excl)
            except Exception:
                spks = []
            if spks and spec.lang in avail_by_lang:
                avail_by_lang[spec.lang].append(cid)

            _log_disk_usage(f"after_{cid}", cache_p, out_p)

        if not (avail_by_lang["zh"] and avail_by_lang["en"]):
            raise RuntimeError(
                f"Insufficient ZH/EN corpora downloaded (zh={avail_by_lang['zh']}, en={avail_by_lang['en']}); "
                f"details={fetch_results}"
            )

    m11_summary = build_zhen_multiregister_bases(
        cache_root=cache_p,
        out_dir=out_p,
        include_local=include_local or local_smoke,
        local_smoke=local_smoke,
        k_max=k_max,
        max_zh_tokens=max_zh_tokens,
        max_en_tokens=max_en_tokens,
        max_donors_per_lang=max_donors_per_lang,
        target_utts_per_lang=target_utts_per_lang,
        profile_n_utts=profile_n_utts,
        workers=workers,
    )
    _log_disk_usage("after_m11", cache_p, out_p)

    m12_report: dict[str, Any] = {"status": "skipped"}
    if run_m12:
        try:
            m12_report = _run_m12_expert_fit(
                cache_root=cache_p,
                out_dir=out_p,
                n_experts=m12_n_experts,
                max_speakers=max_m12_speakers,
                workers=workers,
            )
        except Exception as exc:
            m12_report = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        _log_disk_usage("after_m12", cache_p, out_p)

    if clean_corpora_after and cache_p.is_dir():
        for entry in cache_p.iterdir():
            if _is_link_or_junction(entry) or entry.is_file():
                entry.unlink(missing_ok=True)
            elif entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)

    npz_checks = _verify_npz_no_pickle(out_p)
    build_summary: dict[str, Any] = {
        "schema": "kaggle_m11_m12_zhen_scaling_v3",
        "ml_weights_mb": 0.0,
        "allow_pickle": False,
        "repo_root": str(resolved_repo),
        "deps_info": deps_info,
        "linked_corpora": linked_corpora,
        "fetch_results": fetch_results,
        "avail_corpora_by_lang": avail_by_lang,
        "removed_archives_count": len(removed_archives),
        "m11_summary": m11_summary,
        "m12_report": m12_report,
        "npz_artifacts": npz_checks,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    sum_out = out_p / "build_summary.json"
    tmp_s = sum_out.with_suffix(".json.tmp")
    tmp_s.write_text(json.dumps(build_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_s, sum_out)

    zip_info = _zip_directory(out_p, zip_path)
    build_summary["zip"] = zip_info

    top_sum = Path(zip_path).parent / "build_summary.json"
    if top_sum.resolve() != sum_out.resolve():
        tmp_t = top_sum.with_suffix(".json.tmp")
        tmp_t.write_text(json.dumps(build_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_t, top_sum)

    return build_summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=None)
    ap.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP_PATH)
    ap.add_argument("--corpora", nargs="+", default=list(DEFAULT_CORPORA))
    ap.add_argument("--proxy", type=str, default=None)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--keep-archives", action="store_true")
    ap.add_argument("--clean-corpora-after", action="store_true")
    ap.add_argument("--include-local", action="store_true")
    ap.add_argument("--local-smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run-m12", action="store_true", help="Also run M12 PiecewiseTimbreExperts fit after M11")
    ap.add_argument("--skip-m12", action="store_true", help="Backwards-compatible flag (M12 is skipped by default)")
    ap.add_argument("--k-max", type=int, default=6)
    ap.add_argument("--max-zh-tokens", type=int, default=48000)
    ap.add_argument("--max-en-tokens", type=int, default=48000)
    ap.add_argument("--max-donors-per-lang", type=int, default=40)
    ap.add_argument("--target-utts-per-lang", type=int, default=960)
    ap.add_argument("--profile-n-utts", type=int, default=24)
    ap.add_argument("--m12-n-experts", type=int, default=24)
    ap.add_argument("--max-m12-speakers", type=int, default=280)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    res = run_pipeline(
        repo_root=args.repo_root,
        cache_root=args.cache_root,
        out_dir=args.out_dir,
        zip_path=args.zip_path,
        corpora=tuple(args.corpora),
        proxy_url=args.proxy,
        skip_download=args.skip_download,
        clean_archives=not args.keep_archives,
        clean_corpora_after=args.clean_corpora_after,
        include_local=args.include_local,
        local_smoke=args.local_smoke,
        dry_run=args.dry_run,
        run_m12=bool(args.run_m12 and not args.skip_m12),
        k_max=args.k_max,
        max_zh_tokens=args.max_zh_tokens,
        max_en_tokens=args.max_en_tokens,
        max_donors_per_lang=args.max_donors_per_lang,
        target_utts_per_lang=args.target_utts_per_lang,
        profile_n_utts=args.profile_n_utts,
        m12_n_experts=args.m12_n_experts,
        max_m12_speakers=args.max_m12_speakers,
        workers=args.workers,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
