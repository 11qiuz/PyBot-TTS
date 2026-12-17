"""Offline non-commercial research comparison. Never import from synthesis.

M. Li et al., Scientific Data 13, 602 (2026). doi:10.1038/s41597-026-06976-z.
Data doi:10.17605/OSF.IO/9JYZC, CC BY-NC 4.0 per OSF node license.
Use the official, public OSF table viewer representation of Corpus information.xlsx.
No evaluator identifiers, text, ratings per recording or audio leave this process.
Do not export parameter tables or distribute these diagnostics as MIT assets.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import numpy as np

from . import OUT
from .measure import write_report


VIEWER = "https://mfr.osf.io/render?url=https%3A%2F%2Fosf.io%2Fdownload%2Fxbnwu%2F%3Fdirect%26mode%3Drender"
SHA = "491711e4cc99a3c60c1c5ecfad9c97311c888eed454ec0e94a0897b7e3f707f6"
FIELDS = ("register_st","min_st","max_st","ln_cv","duration_ratio","hnr_db",
          "jitter_pp","shimmer_pp","intensity_db","centroid_hz","spread_hz")
EXPECTED = {"neutral":1196,"anger":1129,"sadness":1187,"happiness":785,
            "surprise":969,"disgust":738,"fear":671}


def identity(r):
    return r["Actress"],r["sentencecode"]


def load():
    raw = (OUT/"mcae_spps_mfr.txt").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError("Expected the audited OSF MFR representation. Recheck any updated release.")
    # Do not execute scripts. Read only JSON data embedded in the first table.
    fragment = raw.decode("utf-8").split("var sheets = ",1)[1]
    sheet,_ = json.JSONDecoder().raw_decode(fragment)
    cols,rows = sheet["Sheet1"]
    if len(cols)!=29 or Counter(r["emotion"].lower() for r in rows)!=EXPECTED:
        raise ValueError("Schema or source counts changed")
    pairs = {(identity(r),r["emotion"].lower()) for r in rows}
    texts = {(r["sentencecode"],r["sentence content"]) for r in rows}
    if (len(pairs)!=len(rows) or len(texts)!=200 or len({k for k,s in texts})!=200
        or len({s for k,s in texts})!=200 or {r["Actress"] for r in rows}!=set(range(1,7))):
        raise ValueError("Unexpected pairing")
    for r in rows:
        k = r["emotion"].capitalize()
        if k=="Surprise":
            k += " "
        if abs(r["Recognition rate"]-r[k]/40.)>1.e-5:
            raise ValueError("Rating mismatch")
    return rows


def contrast(r,b):
    def pitch(k):
        return 12*np.log2(r[k]/b[k])
    def delta(k):
        return r[k]-b[k]
    cv = np.log((r["stdevF0"]/r["meanF0"])/(b["stdevF0"]/b["meanF0"]))
    return np.array([pitch("meanF0"),pitch("min_f0"),pitch("max_f0"),cv,
                     r["duration"]/b["duration"],delta("hnr"),100*delta("localJitter"),
                     100*delta("localShimmer"),delta("meanIntensity"),delta("spectralCOG"),
                     delta("spectralSpread")])


def summarize(rows):
    ref = {identity(r):r for r in rows if r["emotion"].lower()=="neutral"}
    result = {}
    for mood in sorted(EXPECTED.keys()-{"neutral"}):
        group = [r for r in rows if r["emotion"].lower()==mood and identity(r) in ref]
        x = np.array([contrast(r,ref[identity(r)]) for r in group])
        by_voice = []
        rating_split = []
        for j in range(1,7):
            keep = np.array([r["Actress"]==j for r in group])
            ratings = np.array([r["Recognition rate"] for r in group])[keep]
            a = x[keep]
            by_voice.append(np.median(a,axis=0))
            lo,hi = np.percentile(ratings,[25,75])
            if hi>lo:
                rating_split.append(np.median(a[ratings>=hi],axis=0)-np.median(a[ratings<=lo],axis=0))
        by_voice = np.asarray(by_voice)
        result[mood] = {"pairs":len(x),"pooled_p25_50_75":np.percentile(x,[25,50,75],axis=0).round(4),
                        "six_voice_min_med_max":np.percentile(by_voice,[0,50,100],axis=0).round(4),
                        "upper_minus_lower_recognition_quartile":np.median(rating_split,axis=0).round(4)}
    return result


def main():
    rows = load()
    results = summarize(rows)
    for name,r in results.items():
        print(name,r["pairs"],"paired medians",r["pooled_p25_50_75"][1])
    report = {"authors":"Mengyuan Li, Anqi Zhou, Huiru Yan, Qiuhong Li, Chifen Ma and Chao Wu",
              "dataset":"MCAE-SPPS v2025.11.30, https://doi.org/10.17605/OSF.IO/9JYZC",
              "paper":"https://doi.org/10.1038/s41597-026-06976-z",
              "license":"https://creativecommons.org/licenses/by-nc/4.0/",
              "access":VIEWER,"sha256_of_preview":SHA,
              "transform":"Same actor and sentence relative to neutral. Medians only. Non-commercial diagnostics.",
              "rows_by_label":EXPECTED,"fields":FIELDS,"measurements":results}
    write_report("mcae_spps_noncommercial.json",report)


if __name__=="__main__":
    main()
