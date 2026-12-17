"""Mandarin Clone numerical, isolation and optional full-bank regressions."""

from __future__ import annotations
from types import SimpleNamespace
import numpy as np
import pytest
from tools.naturalness.zh_p9_trajectory import decode, plan
from tools.naturalness.zh_p9_trajectory_index import TOKEN, VOICE, pack, unpack
from tools.naturalness.zh_p9_trajectory_voice import Enrollment
from tools.naturalness.zh_p9_clone import (
    accents,
    arcs,
    articulation,
    features,
    motion,
    phrasing,
    predictors,
    tables,
    train,
)
from tools.naturalness.zh_p9_clone.voice import Planner, Clone


def inventory():
    t = np.zeros(6, TOKEN)
    t["uid"] = [1, 1, 1, 2, 2, 2]
    t["syllable"] = [0, 1, 2, 0, 1, 2]
    t["hanzi"] = list("我爱你我爱你")
    t["onset"] = ["", "", "n"] * 2
    t["final"] = ["uo", "ai", "i"] * 2
    t["tone"] = [3, 4, 3, 3, 4, 3]
    t["register"] = 240.0
    t["break"] = [0, 2, 4, 1, 0, 4]
    t["initial"][::3] = True
    t["last"][2::3] = True
    t["punct"][2::3] = "。"
    t["start"] = np.arange(len(t)) * 40
    t["end"] = t["start"] + 40
    t["split"][2::3] = 10
    t["db"] = -19.0
    t["voiced"] = 0.91
    t["pause"][1] = 40.0
    return t


def artificial(n=240):
    i = np.arange(n)
    z = np.zeros((n, 72))
    z[:, 0] = np.where(i % 40 > 6, 228 + 24.0 * np.sin(0.032 * i), 0.0)
    z[:, 1] = -21.0 + 3.0 * np.cos(0.32 * i)
    z[:, 2:8] = 0.16
    z[:, 8] = -65.0
    z[:, 9] = 15.0 + np.sin(i * 0.21)
    z[:, 10] = 4.0 * np.cos(i * 0.12)
    return z


def test_annotations_do_not_cross_corpus_gaps():
    t = inventory()
    assert [len(q) for q in train.train_groups(t)] == [3, 3]
    assert train.labels(t) == [0, 3, 4, 1, 0, 4]
    c = predictors.Predictors.learned(t).expand()
    np.testing.assert_array_equal(c.next, [4, 0, 0, 4, 3, 0])
    np.testing.assert_array_equal(c.prev, [0, 3, 0, 0, 3, 4])
    np.testing.assert_array_equal(c.nxt, [7, 0, 0, 7, 6, 0])
    assert c.fl[2] == 0 and c.wr[2] == 0
    t["syllable"][1] = 9
    assert [q["uid"][0] for q in train.train_groups(t)] == [2]


def test_finite_training_targets_with_zero_onset_or_no_pitch():
    t = inventory()
    f = pack(artificial())
    f["pitch"][:40] = 0
    values, energy, penalty = train.acoustic_targets(f, t)
    assert values.shape == (6, predictors.WIDTH)
    assert np.isfinite(values).all()
    assert np.isfinite(energy).all()
    assert penalty[0] > penalty[1]
    assert np.all(values[0, predictors.VOICING] == 0)
    assert np.all(values[t["split"] == 0, predictors.ONSET] == 0)


def test_categories_backoff_and_context_isolation():
    x = predictors.Predictors.learned(inventory())
    lookup = [{} for _ in x.terms()]
    lookup[0][3] = 0
    m = predictors.Regression(np.ones((1, predictors.WIDTH)), lookup)
    y = m.apply(x)
    assert np.all(y[x.tone == 3] == 5.0)
    assert np.all(y[x.tone == 4] == 0.0)


def test_dictionary_uses_spans_without_creating_cross_punctuation_words(monkeypatch):
    monkeypatch.setattr(features, "dictionary", lambda: {"里面", "发现", "来得及"})
    ft = list(features.lexical_cues("发现里面"))
    assert [row[0][1] for row in ft] == [2, 0, 2]
    assert [row[0][1] for row in features.lexical_cues("来得及")] == [3, 3]
    assert list(features.dictionary_observations("啊", [""], [5])) == []
    assert features.next_state(features.START, 0) == (2, 2, 2, 0)
    assert features.next_state((4, 7, 8, 1), 3) == (1, 1, 1, 3)


@pytest.mark.parametrize(
    "text,word,expected",
    [
        ("早上醒得特别早。", "得", "de5"),
        ("我得去买菜。", "得", "dei3"),
        ("获得了奖牌。", "得", "de2"),
        ("中午去看朋友。", "中", "zhong1"),
        ("买彩票没中过。", "中", "zhong4"),
        ("闺女在外面等你。", "女", "nv5"),
        ("悄悄地说。", "地", "de5"),
        ("地上有水。", "地", "di4"),
        ("树是谁种的？", "种", "zhong4"),
        ("这种花真好看。", "种", "zhong3"),
        ("你能不能先看一看？", "不", "bu5"),
        ("我打算看一看。", "一", "yi5"),
        ("这件事要告诉她。", "诉", "su5"),
        ("这件事的诉讼费。", "诉", "su4"),
    ],
)
def test_complements_and_lexical_readings(text, word, expected):
    words = phrasing.readings(plan(text))
    out = next(u for u in words if u["hanzi"] == word)
    assert out["pinyin"] == expected
    assert out["tone"] == int(expected[-1])


def test_sandhi_respects_the_new_break():
    g = plan("你好。")
    g[0]["pause_after_ms"] = 0.0
    phrasing.repair_sandhi(g)
    assert [w["tone"] for w in g] == [2, 3]
    g[0]["pause_after_ms"] = 55.0
    phrasing.repair_sandhi(g)
    assert [w["tone"] for w in g] == [3, 3]
    assert g[0]["pinyin"] == "ni3" and g[0]["stress_or_tone"] == "T3"


def test_punctuation_only_does_not_disable_explicit_pauses(monkeypatch):
    p = phrasing.Phrasing(SimpleNamespace(tokens=inventory()), SimpleNamespace(grammar={}))
    monkeypatch.setattr(p, "apply_words", lambda w: [3] * (len(w) - 1))
    g = p.plan("慢一点，别急。", allow_pauses=False)
    assert [len(a) for a in features.groups(g)] == [3, 2]
    assert g[2]["pause_after_ms"] >= 35
    for words in features.groups(g):
        z = accents.focus_vector(words)
        assert z.shape == (len(words), 5) and np.isfinite(z).all()


def test_sinc_control_interpolation_does_not_smear_voices_or_overshoot_bap():
    x = artificial(52)
    x[:, 2:8] = np.where(x[:, :1] > 60, 0.01, 1.0)
    np.testing.assert_array_equal(articulation.point(x, np.arange(len(x))), x)
    k = np.linspace(0, 51, 83)
    y = articulation.point(x, k)
    assert np.array_equal(y[:, 0], x[k.round().astype(int), 0])
    assert np.all((y[:, 2:8] >= 0.004) & (y[:, 2:8] <= 1.0))
    assert articulation.point(x, k[:0]).shape == (0, 72)
    with pytest.raises(ValueError):
        articulation.point(x[:0], k)


def test_path_always_stays_on_the_requested_rime_and_permits_intact_tokens():
    t = inventory()
    bank = SimpleNamespace(
        tokens=t,
        penalties=np.zeros(len(t)),
        frames=pack(artificial()),
        lookup={
            (o, f): np.flatnonzero((t["onset"] == o) & (t["final"] == f))
            for o, f in zip(t["onset"], t["final"])
        },
    )
    bank.read = lambda k: unpack(bank.frames[t["start"][k] : t["end"][k]])
    g = articulation.RimePath(bank)
    group = plan("我爱你。")
    assert [w["final"] for w in group] == ["uo", "ai", "i"]
    for w in group:
        w["pause_after_ms"] = 0.0
    u = articulation.articulate(g, group)
    assert len(u.spans) == 3
    for i, w in enumerate(group):
        j = w["join"]
        assert w["final"] == t["final"][j.head] == t["final"][j.tail]
        assert (w["cut_frame"] is None) == (j.head == j.tail)
        if j.kind == "cont":
            assert j.tail + 1 == group[i + 1]["join"].head and t["pause"][j.tail] < 35


def test_pair_offsets_have_one_value_per_shared_transition():
    model = arcs.Arcs.__new__(arcs.Arcs)
    model.C = np.zeros((9, 3))
    model.F = np.zeros((9, 16))
    model.relative = np.arange(9) * 0.2
    model.r = np.zeros((9, predictors.WIDTH))
    model.ratio = np.arange(9) * 0.11
    for n in [1, 2, 3, 5]:
        A = np.arange(n)
        B = np.minimum(A * 2, 8)
        want = SimpleNamespace(reg=np.zeros(n), prom=np.ones(n))
        L, R = model.offsets(A, B, np.zeros((n, predictors.WIDTH)), want, arcs.Contour())
        assert L.shape == R.shape == (n, 2) and np.isfinite(L).all()
        np.testing.assert_allclose(L[1:], R[:-1])
        assert np.max(np.abs(L[:, 0])) <= 3.2


def test_weak_voicing_cannot_erase_a_whole_vowel_or_create_an_onset():
    c = decode(artificial(40))
    old = c.voiced.copy()
    unit = dict(
        tone=3, expect=np.zeros(predictors.WIDTH), pair=(0, 0, None, None), onset="x", pause_after_ms=0.0
    )
    u = SimpleNamespace(spans=[(0, 7, 40)], units=[unit])
    model = SimpleNamespace(r=np.zeros((1, predictors.WIDTH)))
    motion.relieve(c, u, model)
    assert np.array_equal(c.voiced[:7], old[:7])
    assert c.voiced[7:].sum() >= 5 and not (c.voiced & ~old).any()
    assert np.all(c.f0_hz[~c.voiced] == 0) and np.isfinite(c.log_env).all()


def test_foreign_bank_rejected_before_reading_model():
    fake = SimpleNamespace(tokens=inventory(), train_ids=np.array(["001"]), meta={})
    with pytest.raises(ValueError, match="TRAIN"):
        tables.Tables.read(fake, "missing.npz")


@pytest.fixture(scope="module")
def built():
    if not tables.MODEL.is_file() or not (VOICE / "units.npz").is_file():
        pytest.skip("no local TRAIN bank")
    return Planner.load()


def test_real_bank_planning_is_repeatable_and_pure(built):
    start = tables.fingerprint(built.voice)
    t = "我在楼下等你，穿蓝色外套的那个就是我。"
    a = built.prepare(t)
    b = built.prepare(t)
    np.testing.assert_array_equal(a.control.log_env, b.control.log_env)
    assert tables.fingerprint(built.voice) == start
    assert phrasing.characters(a.units) == "我在楼下等你穿蓝色外套的那个就是我"
    for u in features.groups(a.units):
        for left, right in zip(u, u[1:]):
            j = left["pair"][1]
            assert right["pair"][0] == j + 1
            assert built.arcs.t["uid"][j] == built.arcs.t["uid"][j + 1]
            assert built.arcs.t["tone"][j] == left["tone"] and built.arcs.t["tone"][j + 1] == right["tone"]


def test_rate_and_short_utterances(built):
    for txt in ("嗯。", "好！", "晚安。"):
        s = built.prepare(txt, rate=0.87)
        f = built.prepare(txt, rate=1.18)
        assert len(f.control.voiced) < len(s.control.voiced)
        assert f.control.voiced.any()
    with pytest.raises(ValueError):
        built.prepare("A")
    with pytest.raises(ValueError):
        built.prepare("行。", rate=float("nan"))
    with pytest.raises(ValueError):
        built.prepare("行。", emphasis=-0.5)


def test_synthetic_profile_repeatability(built):
    e = Enrollment(artificial(580), np.ones(513), "0" * 64)
    voice = Clone(built, e)
    y = voice.synthesize("晚安。", seed=39)
    assert y.ndim == 1 and np.isfinite(y).all() and np.max(abs(y)) > 1.0e-5
    np.testing.assert_array_equal(y, voice.synthesize("晚安。", seed=39))
    with pytest.raises(ValueError):
        voice.synthesize("好。", rate=0.0)


def test_transition_observer_ignores_unvoiced_gaps_and_both_edges():
    from collections import defaultdict
    from tools.naturalness.zh_p9_clone.transitions import observe

    c = SimpleNamespace(voiced=np.ones(20, bool), log_env=np.ones((20, 513)), f0_hz=np.full(20, 100.0))
    c.voiced[9] = False
    c.log_env[9] += np.linspace(0, 4, 513)
    u = SimpleNamespace(control=c, spans=[(0, 0, 10), (10, 10, 20)], units=[{"cut_frame": 10}, {}])
    fields = defaultdict(list)
    observe(u, fields)
    assert len(fields["edge_spectrum_db"]) == 4
    assert len(fields["cut_spectrum_db"]) == 1
    assert max(fields["middle_spectrum_db"]) == 0.0


def test_transition_policies_do_not_change_the_default_or_mutate_the_plan(built):
    from tools.naturalness.zh_p9_clone.transitions import Comparison, compare, alternatives

    sentence = "我在楼下等你。"
    words = built.phrasing.plan(sentence)
    built.arcs.plan(words, built.contour)
    g = Comparison(built.voice)
    opts = alternatives()
    plain = built.prepare(sentence)
    motion.relieve(plain.control, plain, built.arcs)
    a = compare(built, g, words, opts["free"])
    np.testing.assert_array_equal(plain.control.log_env, a.control.log_env)
    assert a.spans == plain.spans
    b = compare(built, g, words, opts["locked"])
    assert all(x["join"].head == x["join"].tail and x["cut_frame"] is None for x in b.units)
    assert not any("join" in x or "cut_frame" in x for x in words)


def test_dev_transition_reference_is_guarded():
    from tools.naturalness.zh_p9_clone.transitions import reference

    with pytest.raises(ValueError, match="DEV"):
        reference("unknown", None, set())
