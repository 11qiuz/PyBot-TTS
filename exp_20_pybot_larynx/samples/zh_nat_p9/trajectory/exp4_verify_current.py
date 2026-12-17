from exp4 import *
from tools.naturalness.zh_p9_trajectory_eval import _speakers,BASELINES,render,_verify,_file
from tools.naturalness.zh_p9_phase2c_eval import _digest
import hashlib
def run():
    speakers=_speakers("dev")
    for name in ("dev10","conversation"):
        texts=_verify(speakers,name)
        render(speakers,name,dict(p4_verified={}),workers=3,baselines=())
        changed=[];checks={}
        for sp in speakers:
            for i,t in texts:
                a=_file(name,sp,"p4_verified",i).read_bytes()
                b=_file(name,sp,"flow_a",i).read_bytes()
                if a!=b:changed.append((sp,i,t))
        print("changed",name,changed,flush=True)
        for arm in BASELINES+("flow_a",):
            waves=[_file(name,sp,arm,i) for sp in speakers for i,t in texts]
            if all(p.is_file() for p in waves):checks[arm]=_digest(waves)
        print('digests',name,checks,flush=True)
        (ROOT/(name+'_p4_check.json')).write_text(json.dumps(dict(changed=changed,sha256=checks),indent=2,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':run()
