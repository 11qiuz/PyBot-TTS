"""SV6. Local, independently sourced CN evaluation anchors. Never used in synthesis."""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import io
from itertools import combinations
import re
import numpy as np
import soundfile as sf
from . import study as st, registry as reg, independence

NAME = "holdout"
FILE = st.DOCS / "holdout.json"
T = st.CACHE / "wiki"
PAGES = {
    "huo.html": "https://wiki.biligame.com/sr/%E8%97%BF%E8%97%BF/%E8%AF%AD%E9%9F%B3",
    "zhuang.html": "https://wiki.biligame.com/zmd/%E5%BA%84%E6%96%B9%E5%AE%9C",
    "zhuang-audio.html": "https://endfield.wiki.gg/wiki/Zhuang_Fangyi/Dialogue",
}
HLIST = (3, 5, 7, 9, 10, 11, 13, 14, 16, 17, 18, 19)
ZLIST = tuple(range(21, 33))


def words(s):
    return "".join(re.findall("[一-鿿0-9]", s))


def english(s):
    return "".join(re.findall("[a-z]", s.lower()))


def raw(sp, i):
    if sp not in st.SP[1:] or i not in (HLIST if sp == "huo" else ZLIST):
        raise ValueError("Unexpected dialogue id")
    return T / (sp + "-" + str(i) + (".mp3" if sp == "huo" else ".ogg"))


def tag(record=False):
    files = [st.HERE / (k + ".py") for k in ("holdout", "independence", "registry")]
    files += [T / k for k in PAGES]
    files += [raw("huo", i) for i in HLIST] + [raw("zhuang", i) for i in ZLIST]
    files += [st.LOCAL, reg.REFS, reg.path("main"), st.DOCS / "judge-lock.json"]
    return st.lock(NAME, files, record)


def choices():
    from bs4 import BeautifulSoup

    h, z, j = [BeautifulSoup((T / f).read_text(encoding="utf8"), "lxml") for f in PAGES]
    prompts = st.read(st.LOCAL)
    tab = z.find(string=re.compile("第一次来帝江号")).find_parent("table")
    zrows = tab.select("tr")
    hrows = h.select(".voice_text_chs")
    erows = j.select("tr")
    if words(hrows[2].get_text()) != words(prompts["huo"]["transcript"]):
        raise ValueError("Wrong Huo prompt")
    if words(str(zrows[20].select("td")[1].contents[0])) != words(
        prompts["zhuang"]["transcript"]
    ):
        raise ValueError("Wrong Fangyi prompt")
    for i, c in enumerate(hrows[:20]):
        row = c.parent.parent
        key = row.find("div").get_text(strip=True)
        a = c.get_text(strip=True)
        if "尾巴：" in a or "藿藿：" in a or key == "道别":
            continue
        if i not in HLIST:
            raise ValueError("Unlabelled Huo clip")
        url = row.select(".bikit-audio")[0]["data-src"]
        if not re.fullmatch(
            r"https://patchwiki\.biligame\.com/images/sr/[0-9a-f]/[0-9a-f]{2}/[0-9a-z]+\.mp3", url
        ):
            raise ValueError(url)
        yield "huo", i, key, a, url
    for i in ZLIST:
        row = zrows[i]
        eng = erows[i]
        key, zh = row.select("td")
        ta = zh.find("small").get_text(strip=True)
        t = zh.get_text(strip=True).split(ta)[0].strip()
        tb = eng.select_one("td").select("div")[1].get_text(strip=True)
        ur = eng.select('source[src*="-CN.ogg"]')
        if len(ur) != 1 or not english(ta) or english(ta) != english(tb):
            raise ValueError("Check translation alignment")
        url = ur[0]["src"]
        if not re.fullmatch(
            r"https://endfield\.wiki\.gg/images/Zhuang_Fangyi-0[23][0-9]-CN\.ogg\?[a-f0-9]+", url
        ):
            raise ValueError(url)
        yield "zhuang", i, key.get_text(strip=True), t, url


def item(sp, i, key, text, url, verify):
    path = raw(sp, i)
    name = path.stem
    dest = T / "mono" / (name + ".wav")
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    y = x.mean(axis=1)
    if (
        not np.isfinite(y).all()
        or sr != 48000
        or x.shape[1] != (2 if sp == "huo" else 1)
        or max(abs(y.min()), abs(y.max())) >= 1
        or len(y) < sr
    ):
        raise ValueError("Unsupported file")
    tmp = io.BytesIO()
    sf.write(tmp, y, sr, format="WAV", subtype="PCM_24")
    if verify and not dest.is_file():
        raise FileNotFoundError(dest)
    st.store(dest, tmp.getvalue())
    out = reg.take(
        "real",
        sp,
        "wiki",
        "clip" + str(i),
        "ind",
        "",
        dest,
        st.sha(dest),
        title=key,
        url=url,
        source=st.sha(path),
        canonical=st.token(words(text)),
        length=len(words(text)),
        channels=x.shape[1],
    )
    return out


def check(verify):
    rows = list(choices())
    if [i for _, i, *rest in rows] != [*HLIST, *ZLIST]:
        raise ValueError("Manifest incomplete")
    stimuli = {words(r["text"]) for r in st.read(reg.path("main"))["rows"]}
    prior = st.read(reg.REFS)
    local = {r["sp"]: r for r in prior if r["sp"] in st.SP[1:]}
    normalized = {s: words(v["transcript"]) for s, v in st.read(st.LOCAL).items()}
    report = []
    transcripts = {}
    for s, i, key, line, url in rows:
        x = words(line)
        if (
            not x
            or x in stimuli
            or any(
                a in x or x in a or SequenceMatcher(None, a, x).ratio() > 0.9
                for a in normalized.values()
            )
        ):
            raise ValueError("Overlapping script")
        r = item(s, i, key, line, url, verify)
        transcripts[r["sha256"]] = line
        report.append(r)
    if len({r["canonical"] for r in report}) != len(report) or len(transcripts) != len(report):
        raise ValueError("Repeated source")
    if set(transcripts) & {r["sha256"] for r in prior}:
        raise ValueError("Repeated reference")
    matches = []
    for s in st.SP[1:]:
        subset = [local[s], *(q for q in report if q["sp"] == s)]
        if len(subset) != 13:
            raise ValueError("Missing prompt or holdout")
        wave = {r["id"]: independence.waveform(r) for r in subset}
        for a, b in combinations(subset, 2):
            k = independence.maximum(wave[a["id"]], wave[b["id"]])
            matches.append(dict(left=a["id"], right=b["id"], prompt=a["arm"] == "prompt", **k))
            if k["absolute"] >= 0.90:
                raise ValueError("Potential overlap " + a["id"] + " " + b["id"])
    if verify and not FILE.exists():
        raise FileNotFoundError(FILE)
    st.save(T / "texts-private.json", transcripts)
    return dict(
        rows=report,
        pages=PAGES,
        overlap=matches,
        transcript_sha256=st.sha(T / "texts-private.json"),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "verify"))
    a = p.parse_args()
    h = tag(a.task == "record")
    if a.task == "record":
        print(h)
    else:
        result = check(a.task == "verify")
        st.save(FILE, dict(version=h, **result))
        print("Anchors", len(result["rows"]), "comparisons", len(result["overlap"]), flush=True)
        for status in (True, False):
            print(
                "prompt",
                status,
                "max absolute correlation",
                max(m["absolute"] for m in result["overlap"] if m["prompt"] == status),
            )


if __name__ == "__main__":
    main()
