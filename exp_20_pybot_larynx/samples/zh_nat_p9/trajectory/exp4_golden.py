import json,os,sys,subprocess,tarfile,tempfile,pathlib
from pathlib import Path
root=Path.cwd()
check=r"""
from pathlib import Path
import runpy, tempfile, json, numpy as np, scipy, sys
test=runpy.run_path('tests/test_golden_set.py')
d=json.loads(Path('tests/golden.json').read_text(encoding='utf8'))
out={}
with tempfile.TemporaryDirectory() as folder:
 eng,ref_pid=test['_build_engine_with_ref'](Path(folder))
 for case in d['cases']:
  cid=case['id'];kw=dict(case['kwargs'])
  if case['clone_ref']:kw['clone_profile_id']=ref_pid
  rec=eng.synthesize_segment(str(case["text"]),kw)
  sha,n=test['_pcm_sha256_and_frames'](rec.wav_bytes)
  met=test['_compute_metrics'](rec.samples)
  out[cid]=dict(sha256=sha,match=sha==case['wav_sha256'],n_delta=int(n-case['n_samples']),
                 rms=round(float(met['rms_db']-case['rms_db']),6),f0=round(float(met['f0_median_hz']-case['f0_median_hz']),6),
                 band=round(float(max(abs(np.array(met['band_energy_db'])-np.array(case['band_energy_db'])))),6))
print('RESULT',json.dumps(dict(numpy=np.__version__,scipy=scipy.__version__,p9=[k for k in sys.modules if 'zh_p9' in k],items=out)))
"""
def run(folder):
 env=os.environ.copy()
 env.pop('PYTHONPATH',None)
 env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONHASHSEED='0')
 res=subprocess.run([sys.executable,'-B','-u','-c',check],cwd=folder,env=env,text=True,encoding='utf8',capture_output=True)
 if res.returncode:raise RuntimeError(res.stderr[-1000:])
 doc=json.loads(res.stdout.split('RESULT ')[-1])
 rows=doc['items']
 print('tested',doc['numpy'],doc['scipy'],'P9 imports:',doc['p9'],'failed hash',[(k,v['sha256'][:9]) for k,v in rows.items() if not v['match']])
 print('max differences', {k:max(abs(v[k]) for v in rows.values()) for k in ('n_delta','rms','f0','band')},flush=True)
 return doc
with tempfile.TemporaryDirectory(prefix='p9_golden_') as dst:
 rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
 with subprocess.Popen(['git','archive','--format=tar',rev],stdout=subprocess.PIPE) as p:
  with tarfile.open(fileobj=p.stdout,mode='r|') as tar:
   tar.extractall(dst,filter='data')
  if p.wait():raise RuntimeError('git archive failed')
 print('Test clean archive',rev,flush=True)
 clean=run(dst)
 print('Test current tree',flush=True)
 work=run(root)
 same=clean['items']==work['items']
 print('Same full output as HEAD',same)
 (root/'exp_20_pybot_larynx/samples/zh_nat_p9/trajectory'/'golden_comparison.json').write_text(json.dumps(dict(head=rev,clean=clean,work=work,same=same),indent=2),encoding='utf8')
