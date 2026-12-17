"""Text-only Mandarin control selection, timing and electronic voice synthesis.

Experimental route, outside the WebUI. The Viterbi path selects *controls*
(pitch, aperiodicity, log envelope), never samples or excitation fragments.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import datetime
from pathlib import Path
import re

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.acoustics.knowledge import normalize_of
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from exp_20_pybot_larynx.frontend.prosody_stage7 import predict_prosody_stage7
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v5_arch.crossling_frontend import pinyin_to_ipa
from pybot_webui.splitter import normalize_text_for_larynx, number_str_to_zh
from .zh_p9_trajectory_index import VOICE, Voice
from .zh_p9_trajectory_rhythm import Rhythm
from .zh_p9_trajectory_cadence import Cadence
from .zh_p9_trajectory_quality import bridge_vowels

# Broad phone classes reflect the cost of mismatched coarticulation.
_ONSETS = (("b","p","d","t","g","k"), ("ch","zh","j","q","z","c"),
           ("f","s","sh","x","h"), ("n","m"), ("l","r"), ("",))
_ON_GROUP = {o: g for g, row in enumerate(_ONSETS) for o in row}
_F_END = {
    "an": "n", "ian": "n", "uan": "n", "van": "n", "in": "n", "en": "n", "uen": "n", "vn": "n",
    "ang": "ng", "eng": "ng", "ing": "ng", "ong": "ng", "iong": "ng", "iang": "ng",
    "uang": "ng", "ueng": "ng", "a": "a", "ia": "a", "ua": "a", "o": "o", "uo": "o",
    "i": "i", "u": "u", "v": "v", "ai": "i", "ei": "i", "uai": "i", "uei": "i",
    "ao": "u", "iao": "u", "ou": "u", "iou": "u", "ie": "e", "ve": "e", "e": "e",
    "ir": "ap", "iz": "ap", "er": "er",
}
_MATES = {f: tuple(s for s in _F_END if _F_END[s] == v) for f,v in _F_END.items()}
_BASE_HZ = 238.
_DB = np.log(10) / 20


@dataclass(frozen=True)
class Settings:
    beam: int = 44
    duration_mix: float = .35
    pitch_mix: float = .32
    gain_mix: float = .50
    pair_bonus: float = 2.4
    join_weight: float = 1.
    rate: float = 1.
    rhythm: float = 0.
    pitch_range: float = 1.
    emphasis: float = 1.
    pronunciation_weight: float = 0.
    bridge: bool = False


@dataclass
class Utterance:
    units: list[dict]
    path: np.ndarray
    spans: list[tuple[int, int, int]]  # start, nucleus, end (absolute frame positions)
    control: LarynxControl


def _clock_time(match):
    hour, minute = match.groups()
    start = number_str_to_zh(str(int(hour))) + "点"
    if minute == "00":
        return start + "整"
    return start + number_str_to_zh(minute) + "分"


def _calendar_date(match):
    year, month, day = match.groups()
    dt = datetime.date(int(year), int(month), int(day))
    return year + "年" + str(dt.month) + "月" + str(dt.day) + "日"


def normalize(text):
    """Mandarin only. Never discard English words or silently voice tag names."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected Mandarin text")
    text = re.sub(r"(?<!\d)((?:19|20)\d\d)[-/](\d{1,2})[-/](\d{1,2})(?!\d)", _calendar_date,
                  text.strip().replace("°C","℃"))
    text = re.sub(r"(?<!\d)([01]?\d|2[0-3])[:：]([0-5]\d)(?![:：\d])", _clock_time, text)
    text = re.sub(r"(?<=电话|号码)(?:是|为)?\d{3,12}(?!\d)",
                  lambda m: m[0].translate(str.maketrans("0123456789", "零一二三四五六七八九")), text)
    text = normalize_text_for_larynx(text, allow_english=False)
    for ch in text:
        if ch in "[]*" or (ch.isalnum() and not "\u3400" <= ch <= "\u9fff"):
            raise ValueError(f"Mandarin text only, spell out {ch!r} in Chinese")
    return text


def _reading(ch, left, right):
    """Conservative repairs in the experimental route. Never span punctuation."""
    if ch == "什" and right.startswith("么"):
        return "shen2"
    if ch == "么" and left.endswith(("什", "怎", "这", "那", "多", "要")):
        return "me5"
    if ch == "得":
        # Modal obligation after a subject or a modal adverb. Leave complements
        # and lexical verbs (看得见, 记得, 获得, 得到) to the base pronunciation.
        if (left.endswith(("我","你","他","她","您","们","大家","必须","只好","还","都","总","可","非","也","就"))
                and right.startswith(("去","来","先","早","晚","再","想","等","抓紧","赶","快","慢","看",
                                      "听","吃","喝","坐","站","走","跑","做","说","写","找","买","把","回",
                                      "带","留","问","换","给","试","小心","注意","跟","上班","学习","准备"))):
            return "dei3"
    if ch == "落":
        # Leaving an item behind (là) differs from falling or landing (luò).
        # Require an object AND a plausible place, not just the word 在.
        if (re.search(r"(?:手机|钱包|钥匙|证件|身份证|背包|书包|行李|雨伞|充电器|耳机|眼镜|护照)"
                      r"(?:好像|可能|又|给|不小心|好像又|是不是|大概)?$",left)
                and right.startswith(("在家","在学校","在办公室","在公司","在教室","在宿舍",
                                      "在车上","在车里","在出租车","在公交车","在地铁","在火车",
                                      "在酒店","在房间","在店里","在饭店","在机场","在飞机"))):
            return "la4"
        if right.startswith(("下来", "下去", "下帷幕", "下泪", "下雨点", "向", "入")):
            return "luo4"
        if right.startswith("下") and left.endswith((
                "飘", "掉", "坠", "滑", "洒", "散", "降", "吹", "纷纷", "缓缓",
                "太阳", "夕阳", "雪花", "眼泪", "雨滴", "树叶", "叶子", "花瓣")):
            return "luo4"
    if ch == "还" and re.search(r"(?:钱|款|债|贷款|借的书|借来的书)(?:尚未|不|未|没|没有|一直不|迟迟不)$",left):
        if not right or right.startswith(("给", "清", "完", "上", "了", "的", "就", "会", "怎", "后")):
            return "huan2"
    if ch == "曾" and (left.endswith(("也","未","何","几","不","都","谁","我","她","他","又","以前"))
                     and right.startswith(("在","有","说","经","被","是","去","想","遇","问","见","到","为","做","听","看","赞","写"))):
        return "ceng2"
    if ch == "咽" and right.startswith(("下","进","回","到","在","了口","了一口","口水")):
        return "yan4"
    return None


def plan(text):
    text = normalize(text)
    units = predict_prosody_stage7(text)["units"]
    if not units:
        raise ValueError("No Mandarin syllables")
    if "".join(u["hanzi"] for u in units) != "".join(re.findall(r"[\u3400-\u9fff]", text)):
        raise ValueError("The Mandarin frontend omitted or changed text")
    for i,u in enumerate(units):
        if u["hanzi"] in ("落","还","曾","咽","得","什","么"):
            a,b = u["text_span"]
            alt = _reading(u["hanzi"],text[max(a-10,0):a],re.split(r"[^\u3400-\u9fff]",text[b:b+6],maxsplit=1)[0])
            if alt and u["pinyin"] != alt:
                o, f, lexical, ipa = pinyin_to_ipa(alt)
                tone = lexical
                if (tone == 3 and i+1 < len(units) and u["pause_after_ms"] < 35
                        and units[i+1]["tone"] == 3):
                    tone = 2
                if tone != u["tone"]:
                    # Only these three pitch targets are consumed by this route.
                    curves = {2: (-1.,-1.5,2.), 3: (-1.8,-4.,-3.4), 4: (3.,.5,-4.),
                              5: (-.3,-.8,-1.5)}
                    base = np.clip(np.mean(u["f0_3pt_st"])*.4,-1.5,1.)
                    u["f0_3pt_st"] = (base + np.array(curves[tone])).tolist()
                if alt == "dei3":
                    u["is_func_word"] = False
                    if tone == 3 and i:
                        prev = units[i-1]
                        if prev["tone"] == 3 and prev["pause_after_ms"] < 35:
                            prev.update(tone=2, pinyin=prev["pinyin"][:-1]+"2", stress_or_tone="T2",
                                        ipa=" ".join(prev["ipa_phones"])+" T2", f0_3pt_st=[-1.,-1.5,2.])
                if tone == 5:
                    u["is_func_word"] = True
                    u["duration_ms"] = min(u["duration_ms"], 145.)
                    u["gain_db"] -= 1.5
                u.update(prior_pinyin=u["pinyin"],pinyin=alt[:-1]+str(tone),lexical_tone=lexical,tone=tone,
                         onset=o,final=f,ipa_phones=ipa,ipa=" ".join(ipa)+f" T{tone}",stress_or_tone=f"T{tone}")
        u["onset"],u["final"] = normalize_of(u["onset"],u["final"])
    return units


def _distance_cost(t, units, i):
    u = units[i]
    left = units[i-1] if i > 0 and units[i-1]["pause_after_ms"] < 35 else None
    right = units[i+1] if i+1 < len(units) and u["pause_after_ms"] < 35 else None
    start = t["initial"] | (t["prev_pause"] > 35)
    end = t["last"] | (t["pause"] > 35)
    tone = u["tone"]
    dt = t["tone"] != tone
    # Tone and boundaries matter more than the written character.
    cost = 3.7*dt + 1.7*t["penalty"] + .35*(t["hanzi"] != u["hanzi"])
    cost += (1.6 if left is not None else 1.4) * (start != (left is None))
    cost += (2.2 if right is not None else 2.0) * (end != (right is None))
    cost += .23*np.abs(np.minimum(3, t["break"].astype(float)) - min(3, u["prosodic_break"]))
    if left:
        f = left["final"]
        cost += .28*(t["prev_final"] != f) + .41*~np.isin(t["prev_final"], _MATES.get(f, (f,)))
        cost += .32*(t["prev_tone"] != left["tone"])
    if right:
        o = right["onset"]
        cost += .38*(t["next_onset"] != o) + .86*~np.isin(t["next_onset"], _ONSETS[_ON_GROUP[o]])
        cost += .26*(t["next_tone"] != right["tone"])
    elif u["punct_after"]:
        cost += .36*(t["punct"] != u["punct_after"])
    dur = (t["end"]-t["start"]) * 5
    cost += 2.5*np.abs(np.log(dur / u["duration_ms"]))
    cost += .008*np.abs(t["split"]*5.0-u["onset_ms"])
    cost += .20*np.abs(t["pitch"]-u["f0_3pt_st"]).mean(1)
    cost += .10*np.abs(t["gain"]-u["gain_db"])
    cost += .07*np.abs(t["db"]+21.5-u["gain_db"])
    cost += .9*np.maximum(.55 - t["voiced"], 0)
    return cost


def _neighbors(a, b):
    return (a["uid"] == b["uid"]) & (a["syllable"] + 1 == b["syllable"]) & (a["end"] == b["start"])


def _join(a, b, unit, cfg):
    x, y = a["right"], b["left"]
    continuous = _neighbors(a[:, None], b[None, :])
    # Compare the spectra across the *same* phone phase on both sides.
    shape = cdist(x[:, 3:], y[:, 3:]) / 15
    level = np.abs(x[:, 2:3] - y[None, :, 2])
    vuv = np.abs(x[:, 1:2] - y[None, :, 1])
    fx = x[:, 0]/a["register"]
    fy = y[:, 0]/b["register"]
    pitch = np.abs(12*np.log2(np.maximum(.25, fx[:, None])/np.maximum(.25, fy[None, :])))
    sonority = np.minimum(x[:, 1:2], y[None, :, 1])
    cost = .90*shape + .05*np.minimum(level,25) + .85*vuv + .17*sonority*np.minimum(pitch,12)
    return np.where(continuous, -cfg.pair_bonus*(1. if not unit["is_word_final"] else .65),
                    cfg.join_weight * cost)


def _split_phone(voice, unit):
    """Back off to separate onset and rime paths for a rare combination."""
    o, f = unit["onset"], unit["final"]
    rimes = [ids for (_,r),ids in voice.lookup.items() if r == f]
    if not rimes:
        raise ValueError(f"No Mandarin rime {f!r} for {unit['hanzi']}")
    unit["onset_from"] = -1
    if o:
        choices = [ids for (k,r),ids in voice.lookup.items() if k==o and r[:1]==f[:1]]
        if not choices:
            choices = [ids for (k,_),ids in voice.lookup.items() if k==o]
        if not choices:
            raise ValueError(f"No Mandarin onset {o!r} for {unit['hanzi']}")
        ids = np.concatenate(choices)
        ids = ids[voice.tokens["split"][ids]>0]
        if not len(ids):
            raise ValueError(f"No usable onset trajectory for {o!r}")
        t = voice.tokens[ids]
        cost = np.abs(5.*t["split"]-unit["onset_ms"])*.03+.3*(t["tone"]!=unit["tone"])
        cost += t["penalty"]+.15*np.abs(t["db"]+21.)
        unit["onset_from"] = int(ids[cost.argmin()])
    return np.concatenate(rimes)


def select(voice, units, cfg):
    """Choose a single consistent utterance path with a sparse pairwise search."""
    candidates, costs = [], []
    for i, u in enumerate(units):
        key = u["onset"], u["final"]
        ids = voice.lookup.get(key)
        u.pop("onset_from", None)
        if ids is None:
            ids = _split_phone(voice,u)
        cost = _distance_cost(voice.tokens[ids], units, i)
        if cfg.pronunciation_weight:
            cost += cfg.pronunciation_weight*voice.penalties[ids]
        candidates.append(ids)
        costs.append(cost)

    # A common syllable can have thousands of examples. Retain contiguous
    # sequences even if one of their syllables is outside the local beam.
    backs, kept = [], []
    for i, (ids, cost) in enumerate(zip(candidates, costs)):
        priority = cost.copy()
        if i and units[i-1]["pause_after_ms"] < 35:
            priority -= cfg.pair_bonus*np.isin(ids-1, candidates[i-1])
        if i+1 < len(units) and units[i]["pause_after_ms"] < 35:
            priority -= cfg.pair_bonus*np.isin(ids+1, candidates[i+1])
        order = np.argsort(priority, kind="stable")[:cfg.beam]
        cur = ids[order]
        kept.append(cur)
        if not i:
            best = cost[order]
            continue
        prev = kept[i-1]
        if units[i-1]["pause_after_ms"] < 35:
            jump = _join(voice.tokens[prev], voice.tokens[cur], units[i-1], cfg)
            joint = best[:, None] + jump
            link = joint.argmin(0)
            best = cost[order] + joint[link, np.arange(len(cur))]
        else:
            link = np.full(len(cur), best.argmin())
            best = cost[order] + best.min()
        backs.append(link)
    j = best.argmin()
    path = [kept[-1][j]]
    for i in range(len(backs)-1, -1, -1):
        j = backs[i][j]
        path.append(kept[i][j])
    return np.array(path[::-1], dtype=np.int32)


def _stretch(x, n):
    if n < 0 or (n and not len(x)):
        raise ValueError("Cannot stretch an empty segment or use negative lengths")
    if n == len(x):
        return x
    at = np.linspace(0, len(x)-1, n)
    k = at.astype(int)
    w = (at - k)[:, None]
    y = x[k] + (x[np.minimum(k+1, len(x)-1)] - x[k])*w
    y[:, 0] = x[at.round().astype(int), 0]
    return y


def _syllable(voice, ix, u, cfg):
    t = voice.tokens[ix]
    x = voice.read(ix).astype(np.float64)
    n, s = len(x), int(t["split"])
    if "onset_from" in u:
        tail = x[s:]
        oi = u["onset_from"]
        if oi >= 0:
            other = voice.tokens[oi]
            prefix = voice.read(oi)[:int(other["split"])].astype(float)
            prefix[:,0] *= t["register"]/other["register"]
            _blend(prefix,tail)
            x,s = np.concatenate((prefix,tail)),len(prefix)
        else:
            x,s = tail,0
        n = len(x)
    n_out = round((n + cfg.duration_mix*(u["duration_ms"]/5 - n))/cfg.rate)
    s_out = round((s + .5*cfg.duration_mix*(u["onset_ms"]/5-s))/cfg.rate) if s else 0
    s_out = max(1, s_out) if s else 0
    r_out = max(5, n_out - s_out)
    x = np.concatenate((_stretch(x[:s], s_out), _stretch(x[s:], r_out)))
    shift = cfg.gain_mix * np.clip(cfg.emphasis*u["gain_db"] - t["db"] - 21.5, -7, 7)
    x[:, 1] += shift
    x[:, 8] += shift*_DB*16.
    v = x[:, 0] > 60
    if np.any(v):
        pitch = np.where(v, x[:, 0], t["register"])
        st = 12*np.log2(pitch / t["register"])
        progress = (np.arange(len(x))-s_out+.5)/r_out
        target = np.interp(progress, [.2,.5,.8], u["f0_3pt_st"])
        mix = cfg.pitch_mix if int(t["tone"]) == int(u["tone"]) else .87
        st = (1-mix)*np.clip(st,-11,11) + mix*target
        x[:, 0] = np.where(v, _BASE_HZ * 2.**(np.clip(st*cfg.pitch_range,-13.,11.)/12.), 0.)
    return x, s_out


def _blend(a, b):
    # Work on controls only. Retain bursts and short closures. Longer transitions
    # inside a voiced run carry pitch and vocal tract changes across the join.
    voiced = a[-1,0] > 60 and b[0,0] > 60
    n = min(len(a)//2, len(b)//2, 5 if voiced else 2)
    if not n:
        return
    w = .5*(1 - np.sin(.5*np.pi*(np.arange(n)+.5)/n))[:, None]
    left, right = a[-n:][::-1], b[:n]
    delta = right[0,1:] - left[0,1:]
    left[:, 1:] += w*delta
    right[:, 1:] -= w*delta
    if voiced:
        n = min(len(a)//2, len(b)//2, 9)
        diff = np.log(b[0,0]/a[-1,0])
        mult = np.exp(.5*diff*(1 - (np.arange(n)+.5)/n)**2)
        a[-n:,0] *= mult[::-1]
        b[:n,0] /= mult


def _fade(x, begin):
    n = min(6, len(x)//2)
    edge = x[:n] if begin else x[-n:][::-1]
    change = np.minimum(0., -55. - edge[0, 1]) * (1. - np.arange(n)/n)**2
    edge[:, 1] += change
    edge[:, 8] += change*_DB*16.


def decode(frames):
    f0 = frames[:, 0].copy()
    voiced = f0 > 60
    if voiced.any():
        j = np.flatnonzero(voiced)
        st = np.interp(np.arange(len(f0)), j, np.log(f0[j]))
        f0[voiced] = np.exp(gaussian_filter1d(st, 1.05)[voiced])
    env = mel_dct_to_log_env(frames[:, 8:])
    energy = 10*np.log10(1e-15 + np.exp(2*env).mean(1))
    env += _DB*(frames[:, 1] - energy)[:, None]
    return LarynxControl(f0_hz=f0, voiced=voiced, log_env=env, bap=frames[:, 2:8].clip(.004,1.))


def _silence(n):
    from .zh_p9_trajectory_index import DIM
    x = np.zeros((n, DIM+8))
    x[:, 1] = -102.
    x[:, 2:8] = 1.
    x[:, 8] = -102.*_DB*16.
    return x


def controls(voice, text, cfg=Settings(), *, cadence: Cadence | None = None):
    if not .5 <= cfg.rate <= 2. or not 1 <= cfg.beam <= 256:
        raise ValueError("Choose a rate in [0.5, 2] and a beam size in [1, 256]")
    units = plan(text)
    if cfg.rhythm:
        if not hasattr(voice, "rhythm"):
            voice.rhythm = Rhythm(voice)
        voice.rhythm.apply(units,cfg.rhythm)
    requested = cfg.rate
    if cadence:
        cfg = replace(cfg,rate=cadence.rate(requested))
        cadence.plan(units)
    path = select(voice, units, cfg)
    parts, spans = [], []
    start = 0
    if cadence:
        parts.append(_silence(8))
        start = 8
    for i, (ix, u) in enumerate(zip(path, units)):
        x, s = _syllable(voice, ix, u, cfg)
        final = i == len(path)-1
        tail = final or u["pause_after_ms"] >= 35
        if cadence:
            n = cadence.nucleus_length(len(x)-s,u,tail)
            x = np.concatenate((x[:s],_stretch(x[s:],n)))
            cadence.contour(x,s,u,tail)
        if not i or units[i-1]["pause_after_ms"] >= 35:
            _fade(x, True)
        elif ("onset_from" in u or not _neighbors(voice.tokens[path[i-1]], voice.tokens[ix])):
            _blend(parts[-1], x)
        spans.append((start, start+s, start+len(x)))
        start += len(x)
        parts.append(x)
        if tail:
            _fade(x, False)
            k = 8 if final else round(u["pause_after_ms"] / (5*requested))
            if cadence:
                k = cadence.pause_length(u, final, requested)
            parts.append(_silence(k))
            start += k
    control = decode(np.concatenate(parts))
    if cfg.bridge:
        bridge_vowels(control, spans)
    return Utterance(units, path, spans, control)


def render(voice, utterance, seed=2026):
    return synthesize_larynx_v2(utterance.control, seed=seed, glottal_mode="dynamic_coherent",
                                coherent_phasor=voice.phasor, uv_level_boost_db=.35)


def save(path, x):
    x = np.asarray(x)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or np.max(np.abs(x)) < 1e-9:
        raise ValueError("Empty or non-finite synthesis")
    gain = min(.97/np.max(np.abs(x)), .1/np.sqrt(np.mean(x*x)))
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as stream:
        wavfile.write(stream, SR, np.round(x*(gain*32767.)).astype("<i2"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", type=Path, default=VOICE)
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output exists: {args.out}")
    voice = Voice(args.voice)
    utterance = controls(voice, args.text)
    save(args.out, render(voice, utterance))
