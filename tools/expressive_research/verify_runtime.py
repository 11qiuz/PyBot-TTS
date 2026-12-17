"""Standalone fail-closed smoke test for the synthesis path, in a fresh process."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
from unittest.mock import patch

from . import ROOT

FORBID = {
    "torch","tensorflow","keras","jax","jaxlib","transformers","torchaudio","whisper",
    "onnxruntime","onnx","speechbrain","cupy","paddle","mxnet","tensorrt","ctranslate2",
    "pybot_singer","exp_20_pybot_larynx.clone","tools.naturalness","sklearn.neural_network",
}
ASSETS = {
    "bznsyp_speaker_assets.npz","knowledge_stage7.npz","prosody_s7_tables.npz",
    "obstruent_hi_res.npz","prosodic_energy_tables.npz",
    "bz_contours.json","bz_joint.json","bz_inflection.json","bz_release.json",
}
BAD_SUFFIX = {
    ".wav",".ogg",".mp3",".flac",".opus",".aiff",".safetensors",".pt",".pth",".ckpt",".mdl",
    ".onnx",".pb",".h5",".pkl",".pickle",".joblib",".rtf",".zip",".tflite",".gguf",
}


def forbidden(name):
    return any(name==x or name.startswith(x+".") for x in FORBID)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runtime_E16c.json")
    args = ap.parse_args()
    live = True
    archive = Path(sys.base_prefix)/f"python{sys.version_info.major}{sys.version_info.minor}.zip"
    assets = {}
    phase_keys = set()
    denied = []
    def audit(name,args_):
        if not live:
            return
        problem = ""
        if name=="open" and isinstance(args_[0],(str,bytes)):
            path = Path(os.fsdecode(args_[0]))
            if path.name.lower() in ("nul","/dev/null") or os.fspath(path)==os.devnull:
                return
            suffix = path.suffix.lower()
            if args_[2] & (os.O_CREAT | os.O_APPEND | os.O_TRUNC | os.O_WRONLY | os.O_RDWR):
                problem = "unexpected runtime write "+path.name
            if suffix in BAD_SUFFIX and path!=archive:
                problem = "unexpected data file "+path.name
            if path.name in ASSETS:
                assets[path.name] = str(path.resolve())
            elif suffix in (".npz",".npy") or (suffix in (".bin",".json")
                    and path.resolve().is_relative_to(ROOT)):
                problem = "unrecognized acoustic asset "+path.name
        elif name=="import" and forbidden(args_[0]):
            problem = "blocked module "+args_[0]
        elif name in ("socket.connect","socket.sendto","socket.getaddrinfo","pickle.find_class",
                      "os.system","os.remove","os.mkdir","os.rename"):
            problem = name
        elif name=="subprocess.Popen":
            # platform.win32_ver can call the system version command on Windows.
            if not (os.name=="nt" and str(args_[0]).lower().endswith("cmd.exe")
                    and str(args_[1]).lower().endswith('/c "ver"')):
                problem = "unexpected process "+str(args_[0])
        if problem:
            denied.append(problem)
            raise RuntimeError(problem)
    sys.addaudithook(audit)
    import numpy as np
    from threadpoolctl import threadpool_info
    from exp_20_pybot_larynx.expressive.acting import Actor, Conversation, Options, Turn
    from .measure import write_report
    original = np.lib.npyio.NpzFile.__getitem__
    def observe(self,key):
        if self.allow_pickle:
            raise RuntimeError("Unsafe object deserialization in synthesis")
        if Path(self.zip.filename).name=="bznsyp_speaker_assets.npz":
            phase_keys.add(key)
            if key!="gb_coherent_phasor":
                raise RuntimeError("Unsupported speaker asset")
        return original(self,key)
    hashes = {}
    with patch.object(np.lib.npyio.NpzFile,"__getitem__",observe):
        actor = Actor()
        for method in ("v2","pulse","flow"):
            opt = Options(renderer=method,inflection="context",articulation="full",
                          projection=True,actions=True,headroom_db=7.,seed=109)
            y,p = actor.render(
                "[紧张]什么声音？[松口气]啊，原来是只猫。[轻笑]吓死我了！[提醒]你在那边等我。[耳语]嘘。",
                options=opt,
            )
            if not np.isfinite(y).all() or abs(y).max()>.971 or not p.ctrl.voiced.any():
                raise RuntimeError("Invalid render")
            hashes[method] = hashlib.sha256(y.astype("<f4").tobytes()).hexdigest()
        scene = Conversation({"甲":actor,"乙":actor},
                             options=Options(renderer="flow",inflection="context",articulation="full",
                                             auto_breath=False,headroom_db=7.,seed=109))
        t0 = scene.plan_turn(Turn("甲","我在哪儿等你？"))
        y_qa,t1 = scene.render_turn(Turn("乙","[提醒]你在那边等我。"),t0.state)
        if not np.isfinite(y_qa).all() or abs(y_qa).max()>.971 or not t1.performance.ctrl.voiced.any():
            raise RuntimeError("Invalid dialogue render")
        hashes["flow_qa_action"] = hashlib.sha256(y_qa.astype("<f4").tobytes()).hexdigest()
    pools = [(v["prefix"],v["num_threads"]) for v in threadpool_info()]
    imports = [name for name in sys.modules if forbidden(name)]
    if denied or imports or phase_keys!={"gb_coherent_phasor"} or ASSETS!=set(assets):
        raise RuntimeError((denied,imports,phase_keys,ASSETS-set(assets)))
    if any(n!=1 for _,n in pools):
        raise RuntimeError(pools)
    live = False
    asset_hashes = {name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                    for name, path in sorted(assets.items())}
    result = {"rendered":hashes,"files":sorted(assets),"asset_sha256":asset_hashes,
              "speaker_array":sorted(phase_keys),
              "blocked_imports":imports,"denied":denied,"thread_limits":pools,
              "options":{"inflection":"context","articulation":"full","projection":True,"actions":True,"headroom_db":7.0},
              "scope":"Fresh-process fail-closed audit of v2/pulse/flow + full articulation + actions + QA dialogue"}
    write_report(args.out,result)
    print(result)


if __name__=="__main__":
    main()
