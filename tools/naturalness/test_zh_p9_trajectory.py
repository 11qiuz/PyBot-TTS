"""Self-contained numerical and phonetic checks for the experimental Mandarin route."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.io import wavfile

from tools.naturalness import zh_p9_trajectory as speech
from tools.naturalness.zh_p9_trajectory_cadence import Cadence, phonation, close_voicing, pitch_factor
from tools.naturalness.zh_p9_trajectory_quality import bridge_vowels, release_penalty
from tools.naturalness.zh_p9_trajectory_index import (
    DIM, FRAME, SCHEMA, TOKEN, VOICE, Voice, pack, unpack,
)
from tools.naturalness.zh_p9_trajectory_match import (
    _Motion, _advance, _covariance_map, Unvoiced,
)
from tools.naturalness.zh_p9_trajectory_phase import average
from tools.naturalness.zh_p9_trajectory_rhythm import Rhythm
from tools.naturalness.zh_p9_trajectory_voice import Enrollment, MandarinVoice
from exp_20_pybot_larynx import HOP, SR


def _frames(n=200):
    """A synthetic pulse train with short closures, no corpus audio."""
    idx = np.arange(n)
    x = np.zeros((n, 8+DIM), np.float32)
    v = (idx % 40) >= 7
    x[:, 0] = np.where(v, 195. + 27.*np.sin(idx * .14), 0.)
    x[:, 1] = np.where(v, -19. + 3.*np.cos(idx * .1), -32.)
    x[:, 2:8] = np.where(v[:, None], [.1, .18, .26, .44, .55, .76], 1.)
    x[:, 8] = -75.
    x[:, 9] = 17. + np.cos(idx * .11)
    x[:, 10] = 3. * np.sin(idx * .05)
    x[:, 11:16] = np.random.default_rng(32).normal(size=(n, 5))
    return x


def test_local_coverage_distinguishes_available_and_used_edges():
    from tools.naturalness.zh_p9_trajectory_audit import inventory, evidence

    t = np.zeros(6, dtype=TOKEN)
    t["uid"] = [1,1,1,1,2,2]
    t["syllable"] = [0,1,2,3,0,1]
    t["start"] = np.arange(6) * 30
    t["end"] = t["start"] + 30
    t["onset"] = ["b","m","q","x","g","n"]
    t["final"] = ["a","a","i","i","an","i"]
    t["tone"] = [1,2,3,4,1,3]
    t["pause"][1] = 35
    index = inventory(t)
    assert index[0].total() == 3
    units = [dict(onset=o,final="a",tone=tone,pause_after_ms=0) for o,tone in [("p",3),("m",2)]]
    x = speech.Utterance(units, np.array([2,4]), [], None)
    result = evidence(t,index,[x])
    assert result["actually_contiguous"] == 0
    assert result["both_without_tones"] == 0
    assert result["rime_onset_rime"] == 1
    units[0].update(onset="b",tone=1)
    x.path = np.array([0,1])
    result = evidence(t,index,[x])
    assert result["actually_contiguous"] == result["both_with_tones"] == 1
    units[0]["pause_after_ms"] = 35
    assert evidence(t,index,[x]) == {"texts":1}


def _bank(root, *, bad=None):
    units = speech.plan("你好，妈妈吗？")
    rows = np.zeros(len(units), dtype=TOKEN)
    frames = pack(_frames(len(units)*40))
    for i, (row, u) in enumerate(zip(rows, units)):
        row["uid"], row["syllable"] = 23, i
        for f in ("hanzi", "onset", "final", "tone"):
            row[f] = u[f]
        row["initial"], row["last"] = i == 0, i == len(units)-1
        row["start"], row["end"], row["split"] = i*40, i*40+40, 7
        row["register"] = 195.
        row["db"], row["voiced"] = -21., .82
        row["pause"] = u["pause_after_ms"]
        row["break"] = u["prosodic_break"]
        if i:
            row["prev_final"], row["prev_tone"] = rows[i-1]["final"], rows[i-1]["tone"]
            row["prev_pause"] = rows[i-1]["pause"]
            rows[i-1]["next_onset"], rows[i-1]["next_tone"] = row["onset"], row["tone"]
    meta = dict(schema=SCHEMA, frames=len(frames), tokens=len(rows), train=1,
                split_sha256=hashlib.sha256(b"000023").hexdigest(), phase_ids=["000023"], cepstra=DIM)
    if bad == "phase":
        meta["phase_ids"] = ["000044"]
    if bad == "split":
        rows[0]["split"] = 40
    if bad == "nonfinite":
        rows[0]["pitch"][2] = np.nan
    if bad == "digest":
        meta["split_sha256"] = "0"*64
    np.savez(root/"units.npz", manifest=json.dumps(meta), train_ids=["000023"],
             tokens=rows, phasor=np.ones(513, complex))
    np.save(root/"frames.npy", frames)
    return Voice(root)


@pytest.fixture
def bank(tmp_path):
    return _bank(tmp_path)


def test_packed_control_precision_and_types():
    x = _frames()
    a = pack(x)
    assert a.dtype == FRAME and not a.dtype.hasobject and a.dtype.itemsize == 75
    y = unpack(a)
    np.testing.assert_allclose(y[:, 0], x[:, 0], atol=.063)
    np.testing.assert_allclose(y[:, 2:8], x[:, 2:8], atol=.002)
    np.testing.assert_allclose(y[:, 9:], x[:, 9:], atol=.221)
    assert np.array_equal(y[:, 0] > 0, x[:, 0] > 0)
    for bad in [x[:, :6], np.array([x]), x + np.nan]:
        with pytest.raises(ValueError):
            pack(bad)


@pytest.mark.parametrize("bad", ["phase", "nonfinite", "split", "digest"])
def test_reject_inconsistent_bank(tmp_path, bad):
    with pytest.raises(ValueError, match="Inconsistent"):
        _bank(tmp_path, bad=bad)


@pytest.mark.parametrize(("text", "word", "expected"), [
    ("他把钱包落下了。", "落", "la4"),
    ("我的手机好像落在车上了。", "落", "la4"),
    ("她把钥匙落在办公室了。", "落", "la4"),
    ("手机从口袋滑落在地上。", "落", "luo4"),
    ("雨滴落在车上。", "落", "luo4"),
    ("从树上落下来的叶子。", "落", "luo4"),
    ("他把水咽下去。", "咽", "yan4"),
    ("我曾在这儿工作。", "曾", "ceng2"),
    ("明天我们得去上班。", "得", "dei3"),
    ("我得走了。", "得", "dei2"),
    ("你记得带衣服。", "得", "de5"),
    ("他看得见。", "得", "de5"),
    ("你说什么呀？", "什", "shen2"),
    ("你说什么呀？", "么", "me5"),
    ("银行行长。", "长", "zhang3"),
    ("这笔债没有还。", "还", "huan2"),
    ("我还在家。", "还", "hai2"),
])
def test_pronunciation(text, word, expected):
    u = next(x for x in speech.plan(text) if x["hanzi"] == word)
    assert u["pinyin"] == expected and u["tone"] == int(expected[-1])
    assert len(u["f0_3pt_st"]) == 3
    if expected.startswith("dei"):
        assert u["final"] == "ei" and u["lexical_tone"] == 3


def test_numbers_and_no_silent_omission():
    assert speech.normalize("2026-12-12气温20°C") == "二零二六年十二月十二日气温二十摄氏度"
    assert [w["pinyin"] for w in speech.plan("我得去")] == ["wo2", "dei3", "qu4"]
    assert speech.normalize("明天10点给我打电话。") == "明天十点给我打电话。"
    assert speech.normalize("2026年12月，08:05出发。") == "二零二六年十二月，八点零五分出发。"
    assert speech.normalize("气温20℃，湿度30%。") == "气温二十摄氏度，湿度百分之三十。"
    assert speech.normalize("电话号码是12345。") == "电话号码是一二三四五。"
    for text in ("", "  ", "你好ABC", "[开心]你好", "朝に", "……"):
        with pytest.raises(ValueError):
            speech.plan(text)


def test_path_boundaries_and_detached_frames(bank):
    assert not bank.frames.flags.writeable
    a = speech.controls(bank, "你好，妈妈吗？")
    np.testing.assert_array_equal(a.path[:2], [0, 1])
    assert speech._neighbors(bank.tokens[0], bank.tokens[1])
    assert not speech._neighbors(bank.tokens[0], bank.tokens[3])
    assert a.spans[1][0] == a.spans[0][2]
    gap = slice(a.spans[1][2], a.spans[2][0])
    assert gap.stop > gap.start
    assert not a.control.voiced[gap].any()
    assert np.max(a.control.log_env[gap]) < -8.
    a.control.log_env[:] = np.nan
    assert np.isfinite(speech.controls(bank, "你好").control.log_env).all()


def test_rare_onset_rime_composition_and_missing_rime(bank):
    assert ("n", "a") not in bank.lookup
    a = speech.controls(bank, "那")
    assert a.units[0]["onset_from"] == 0
    assert a.spans[0][1] > 0 and bank.tokens[a.path[0]]["final"] == "a"
    b = speech.controls(bank, "啊")
    assert b.units[0]["onset_from"] == -1 and b.spans[0][1] == 0
    with pytest.raises(ValueError, match="rime"):
        speech.controls(bank, "天")
    with pytest.raises(ValueError, match="onset"):
        speech.controls(bank, "大")


def test_timing_and_rhythm(bank):
    rhythm = Rhythm(bank)
    u = speech.plan("你好，妈妈吗？")
    original = [w["duration_ms"] for w in u]
    rhythm.apply(u, .4)
    for w, n in zip(u, original):
        assert 0 <= w["rhythm_idx"] < len(bank.tokens)
        assert .75*n <= w["duration_ms"] <= 1.30*n
    s = speech.Settings(rhythm=.46)
    slow = speech.controls(bank, "你好", replace(s, rate=.8))
    fast = speech.controls(bank, "你好", replace(s, rate=1.2))
    assert len(slow.control.voiced) > len(fast.control.voiced)
    for rate in (.01, np.nan, 2.1):
        with pytest.raises(ValueError):
            speech.controls(bank, "你好", replace(s, rate=rate))


def test_cadence_and_phonation(bank):
    def pace(n):
        x = _frames(620)
        x[:, 1] = np.cos(np.arange(len(x))*2.*np.pi/n)*10. - 31.
        return Cadence.measure(x)

    assert pace(32).rate(1.) > 1. > pace(51).rate(1.)
    a = speech.controls(bank, "你好，妈妈吗？", cadence=pace(51))
    assert a.spans[0][0] == 8
    before = a.control.copy()
    c = a.control
    phonation(a, c, 215.)
    assert not np.array_equal(c.jitter_frac, before.jitter_frac)
    assert np.all(c.f0_hz[~c.voiced] == 0)
    assert np.all((c.bap >= 0) & (c.bap <= 1))
    assert np.isfinite(c.log_env).all()


def test_pitch_calibration_and_release_protect_the_onset(bank):
    x = _frames()
    quiet = x.copy()
    quiet[:, 0] = np.where(x[:, 0] > 0, 200., 0.)
    assert .4 < pitch_factor(quiet, 1.) < pitch_factor(x, .6) <= 1.08
    c = speech.controls(bank, "你好").control
    before = c.copy()
    from tools.naturalness.zh_p9_trajectory_match import rms_db

    db = rms_db(c.log_env)
    close_voicing(c, db)
    np.testing.assert_array_equal(before.log_env[~c.voiced], c.log_env[~c.voiced])
    np.testing.assert_array_equal(before.bap[~c.voiced], c.bap[~c.voiced])
    change = db - rms_db(c.log_env)
    assert 1. < np.max(change) <= 10.+1e-6
    assert np.min(change) > -1e-6
    assert np.all((c.bap >= 0.) & (c.bap <= 1.))


def test_release_and_nucleus_cost(bank):
    x = bank.frames.copy()
    before = release_penalty(bank.tokens, x)
    x["pitch"][7:32] = 0.
    defect = release_penalty(bank.tokens, x)
    assert defect[0] > before[0] and (defect[1:] == before[1:]).all()
    assert (before >= 0).all()
    np.testing.assert_array_equal(bank.penalties, before)


def test_bridge_never_spans_onsets_or_tail_silence():
    c = speech.decode(_frames(40))
    c.voiced[7:14] = c.voiced[-7:] = False
    c.f0_hz[~c.voiced] = 0.
    c.log_env[:,:] = -9.
    c.log_env[:, :90] = -1.
    c.log_env[9, :] = -12.
    original = c.copy()
    bridge_vowels(c, [(0, 7, 40)])
    assert c.voiced[7] and c.voiced[13]
    assert not c.voiced[:7].any() and not c.voiced[9] and not c.voiced[-7:].any()
    assert np.all(c.f0_hz[~c.voiced] == 0.)
    np.testing.assert_array_equal(c.log_env[:7], original.log_env[:7])
    np.testing.assert_array_equal(c.log_env[-7:], original.log_env[-7:])


def test_scoring_uses_separate_recordings():
    from tools.naturalness.zh_p9_trajectory_eval import _independent, _aggregate

    ref = {"sha256": "1", "wav": "a.wav"}
    target = {"split": "dev", "ref_tiers": {"30s": {"clips": [ref]}}, "eval_real": [ref]}
    assert _independent({"a": target})["a"] == []
    target["split"] = "heldout"
    with pytest.raises(ValueError):
        _independent({"a": target})
    target["eval_real"] = [dict(ref, sha256="2", wav="b.wav")]
    assert _independent({"a": target})["a"][0].name == "b.wav"
    row = dict(ecapa=.5, campp=.3, cer=.1, seconds=2., independent_ecapa=None, independent_campp=None)
    scores = {"one": {"x": row}, "two": {"x": dict(row, independent_ecapa=.4)}}
    means = _aggregate(scores, list(scores), ["x"])["x"]
    assert means["independent_ecapa"] == .4 and means["independent_campp"] is None


def test_covariance_map_and_degenerate_variance():
    rng = np.random.default_rng(331)
    x = rng.normal(size=(120, 12))
    y = rng.normal(size=(80, 12)) * np.linspace(.2, 2., 12)
    mat = _covariance_map(x, y, .05)
    np.testing.assert_allclose(mat, mat.T, atol=1e-5)
    np.testing.assert_allclose(mat @ (np.cov(x.T) + np.eye(12)*.05) @ mat,
                               np.cov(y.T) + np.eye(12)*.05, atol=1e-5)
    assert np.isfinite(_covariance_map(x, np.ones_like(x), .1)).all()


def test_motion_continuity_and_long_blocks():
    rng = np.random.default_rng(42)
    src = rng.normal(size=(31, 4)).astype("f")*.1
    tgt = src[:11].copy()
    vals = rng.normal(size=(11, 6)).astype("f")
    ids = np.r_[0:5, 8:14]
    m = _Motion(src, tgt, vals, ids, .1, .66, .8, 4, ridge=.1)
    assert not m.adjacent[4] and not m.advance_two[3]
    assert m.adjacent[3] and m.advance_two[2]
    w = _advance(np.ones((30, 11), "f"), m.adjacent, m.advance_two, .8)
    np.testing.assert_allclose(w.sum(1), 1., atol=1e-6)
    long = np.tile(src, (54, 1))
    result, nearest = m.match(long)
    assert result.shape == (len(long), 6)
    assert nearest.shape == (len(long),)
    np.testing.assert_allclose(result, m._match(long)[0], atol=.0002)
    only_vowels = _frames()
    only_vowels[:, 0] = 180.
    assert Unvoiced(_frames(), only_vowels).motion is None


def test_average_phase_magnitude():
    a = average([np.zeros(32, complex)])
    np.testing.assert_array_equal(a, 1.)
    ph = average([np.exp(1j*np.arange(32)*.04), 1j*np.ones(32)])
    np.testing.assert_allclose(np.abs(ph), 1.)
    np.testing.assert_allclose(ph[128:], 1.)
    assert np.any(abs(ph[:80] - 1.) > .1)


def test_reference_serialization_and_wav_io(tmp_path):
    path = tmp_path/"ref.wav"
    rate = 16000
    t = np.arange(rate)/rate
    y = .21*np.sin(2*np.pi*156*t)+.1*np.cos(2*np.pi*312*t)
    pcm = (32767*y).astype(np.int16)
    wavfile.write(path, rate, np.column_stack([pcm, pcm]))
    e = Enrollment.from_files([path, path])
    assert e.frames[len(e.frames)//2, 0] == 0.
    profile = tmp_path/"profile.npz"
    e.write(profile)
    f = Enrollment.read(profile)
    np.testing.assert_array_equal(e.frames, f.frames)
    np.testing.assert_array_equal(e.phasor, f.phasor)
    with pytest.raises(FileExistsError):
        f.write(profile)
    with pytest.raises(ValueError):
        Enrollment.from_files([])
    wavfile.write(path, rate, pcm*0)
    with pytest.raises(ValueError):
        Enrollment.from_files([path])
    with pytest.raises(ValueError):
        replace(e, frames=np.zeros_like(e.frames))
    with pytest.raises(ValueError):
        replace(e, phasor=np.ones(513)*np.nan)
    with pytest.raises(ValueError):
        replace(e, digest="bad")
    with pytest.raises(ValueError):
        speech.save(path, [np.nan, 0])
    with pytest.raises(FileExistsError):
        speech.save(path, y)
    dest = tmp_path/"demo"/"speech.wav"
    speech.save(dest, y)
    sr, wav = wavfile.read(dest)
    assert sr == SR and wav.dtype == np.int16 and len(wav) == len(y)
    assert np.max(np.abs(wav)) <= .971*32767


def test_end_to_end_cpu_controls_are_reusable(bank):
    frames = _frames().astype(float)
    e = Enrollment(frames, np.ones(513, complex), "0"*64)
    model = MandarinVoice(bank, e)
    utt = speech.controls(bank, "你好", model.settings, cadence=model.cadence)
    src = utt.control.copy()
    out = model.convert(utt)
    np.testing.assert_array_equal(src.log_env, utt.control.log_env)
    np.testing.assert_array_equal(src.voiced, utt.control.voiced)
    np.testing.assert_array_equal(src.bap, utt.control.bap)
    assert not np.shares_memory(src.log_env, out.log_env)
    assert not np.shares_memory(utt.control.f0_hz, out.f0_hz)
    assert np.isfinite(out.log_env).all()
    assert not np.any(out.f0_hz[~out.voiced])
    assert np.all((out.bap >= 0) & (out.bap <= 1))
    a = model.synthesize("你好", seed=172)
    assert len(a) == len(out.voiced)*HOP
    assert np.isfinite(a).all() and np.std(a) > 1e-6
    np.testing.assert_allclose(a, model.synthesize("你好", seed=172), atol=1e-10)
    assert not np.array_equal(a, model.synthesize("你好", seed=101))
    assert len(model.synthesize("你好", rate=1.15)) < len(a)
    np.testing.assert_array_equal(e.frames, _frames())


@pytest.mark.skipif(not (VOICE/"units.npz").is_file(), reason="Local TRAIN bank is optional")
def test_real_train_manifest_and_reference_partition():
    from exp_20_pybot_larynx.acoustics.knowledge import get_splits

    v = Voice()
    train, dev, held = map(set, get_splits())
    assert set(v.train_ids) <= train
    assert not set(v.train_ids) & (dev | held)
    assert set(v.meta["phase_ids"]) <= set(v.train_ids)
    assert set(v.tokens["uid"]) == {int(x) for x in v.train_ids}
