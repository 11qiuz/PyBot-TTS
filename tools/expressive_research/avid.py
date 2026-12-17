"""Local reader for a bounded subset of Kodali, Alku & Kadiri, AVID v4.

https://doi.org/10.5281/zenodo.10524873 (CC BY 4.0)
P. Alku et al. (2024), https://doi.org/10.1016/j.specom.2024.103039
No file extraction or internet requests. Read verified ZIP members in memory.
Do not import from synthesis.
"""
from __future__ import annotations

from collections import Counter,defaultdict
import csv
import hashlib
import io
import re
import struct
import zlib
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np
from scipy.io import wavfile

from . import OUT

CREDIT = dict(source="M. Kodali, P. Alku, S. R. Kadiri, AVID v4 (2024)",
              url="https://doi.org/10.5281/zenodo.10524873",
              license="https://creativecommons.org/licenses/by/4.0/",
              article="https://doi.org/10.1016/j.specom.2024.103039")
SIZE = 9947986886
CAT = ("soft","normal","loud","veryloud")
PREFIX = "AVID/Repository 2/SENT/"
STARTS = {"speech":7712794931,"raw24":4028001459,"raw41":1322871563}


def directory():
    data = (OUT/"avid_directory_tail.bin").read_bytes()
    if hashlib.sha256(data).hexdigest()!="629866f0863c98f1a4600698c96ba00124d0222517736824a8b1777bedd73b8f":
        raise ValueError("Unknown central directory")
    with ZipFile(io.BytesIO(data)) as z:
        entries = z.infolist()
    for e in entries:
        e.header_offset += SIZE-len(data)
    if len(entries)!=21832 or entries[0].header_offset!=0:
        raise ValueError("Expected AVID v4 ZIP64 records")
    return entries


def chunks(name):
    data = bytearray()
    base = STARTS[name]
    pieces = sorted(OUT.glob("avid_"+name+"_*.bin"),key=lambda f:int(f.stem.split("_")[-1]))
    for p in pieces:
        if int(p.stem.split("_")[-1])!=base+len(data):
            raise ValueError("Gap in "+name)
        data.extend(p.read_bytes())
    if name=="speech" and len(data)!=80*1048576:
        raise ValueError("Expected the fixed 80 MiB excerpt")
    return memoryview(data)


def member(e,buf,offset):
    # No extraction to disk. Bound every inflate by the checked directory size.
    p = e.header_offset-offset
    if p<0 or buf[p:p+4]!=b"PK\x03\x04" or e.file_size>300_000_000 or e.compress_type!=ZIP_DEFLATED:
        raise ValueError("Unexpected local header")
    name_len,extra = struct.unpack_from("<HH",buf,p+26)
    if bytes(buf[p+30:p+30+name_len]).decode("utf8")!=e.filename:
        raise ValueError("Header disagreement")
    p += 30+name_len+extra
    z = zlib.decompressobj(-15)
    raw = z.decompress(buf[p:p+e.compress_size],e.file_size+1)
    if not z.eof or len(raw)!=e.file_size or zlib.crc32(raw)!=e.CRC:
        raise ValueError("Invalid or partial archive member")
    return raw


def labels(entries):
    name = "AVID/Repository 2/Metadata_with_labels_SENT.csv"
    item, = [e for e in entries if e.filename==name]
    raw = member(item,(OUT/"avid_meta_sent.bin").read_bytes(),7711260227)
    text = raw.decode("utf-8-sig")
    if hashlib.sha256(text.encode()).hexdigest()!="52e46314fcc05bd2e1c809550987ba5687d0c5eb20c4d251044c89be4930f277":
        raise ValueError("Unexpected label release")
    rows = list(csv.DictReader(io.StringIO(text)))
    counts = Counter(r["Intensity_category_label"] for r in rows)
    if counts!={k:2500 for k in CAT}:
        raise ValueError("Unexpected label counts")
    result = {}
    skipped = []
    for r in rows:
        f = r["Filename"]
        # One non-canonical 'loud 2' item has a duplicate group. Never guess
        # the identity of a missing different-session sentence.
        m = re.fullmatch(r"sp(\d+)_s([12])_sen(\d+)_(soft|normal|loud|veryloud)\.wav",f)
        if not m:
            skipped.append(f)
            continue
        if not (m[1]==r["Speaker_ID"] and m[4]==r["Intensity_category_label"] and f not in result):
            raise ValueError("Inconsistent sentence metadata")
        result[f] = dict(voice=int(m[1]),session=int(m[2]),sentence=int(m[3]),mode=m[4],
                         sex=r["Gender"],db=float(r["L_eqZF"]))
    if skipped!=["sp35_s2_sen4_loud 2.wav"]:
        raise ValueError("Unexpected filename")
    return result


def groups(rows):
    result = defaultdict(dict)
    for r in rows:
        key = (r["voice"],r["session"],r["sentence"])
        if r["mode"] in result[key]:
            raise ValueError("Duplicate utterance")
        result[key][r["mode"]] = r
    return result


def representatives(rows):
    """Nearest speaker to each group's median 4-level calibrated profile."""
    d = groups(rows)
    by_sex = defaultdict(lambda:defaultdict(list))
    for (v,_,_),q in d.items():
        if len(q)==4:
            by_sex[q["normal"]["sex"]][v].append([q[k]["db"] for k in CAT])
    answer = {}
    for sex,select in by_sex.items():
        med = np.stack([np.median(vals,axis=0) for vals in select.values()])
        center = np.median(med,axis=0)
        j = int(np.argmin(np.linalg.norm(med-center,axis=1)))
        answer[sex] = dict(n=len(select),group_db=center,voice=list(select)[j],selected_db=med[j])
    return answer


def index(*,who=None):
    entries = directory()
    meta = labels(entries)
    keys = groups(meta.values())
    if len(keys)!=2500:
        raise ValueError("Unexpected number of groups")
    stop = STARTS["speech"]+80*1048576
    result = []
    for e in entries:
        if (not e.filename.startswith(PREFIX) or
                e.header_offset+e.compress_size+256>stop):
            continue
        name = e.filename[len(PREFIX):]
        if name in meta and (who is None or who==meta[name]["voice"]):
            result.append((e,meta[name]))
    return result


def segmented(*,who=None,paired=True):
    buf = chunks("speech")
    items = index(who=who)
    partners = groups(r for _,r in items)
    for e,r in items:
        matched = partners[r["voice"],r["session"],r["sentence"]]
        if paired and ("normal" not in matched or len(matched)<2):
            continue
        audio = member(e,buf,STARTS["speech"])
        sr,y = wavfile.read(io.BytesIO(audio))
        if sr!=16000 or y.ndim!=1 or y.dtype!=np.int16:
            raise ValueError("Expected 16 kHz speech")
        yield r,y/32768.


def continuous(who):
    records = directory()
    key = "raw"+str(who)
    item, = [e for e in records if e.filename.startswith("AVID/Repository 1/Spk"+str(who)+"_")
             and e.filename.lower().endswith(".wav")]
    buf = chunks(key)
    audio = member(item,buf,STARTS[key])
    del buf
    sr,y = wavfile.read(io.BytesIO(audio))
    if sr!=44100 or y.ndim!=2 or y.shape[1]!=2 or y.dtype!=np.int16:
        raise ValueError("Expected dual-channel recording")
    return y
