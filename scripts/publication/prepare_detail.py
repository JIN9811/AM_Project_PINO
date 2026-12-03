"""Expose omitted experiment records without changing or rerunning experiments."""
from pathlib import Path
import csv,json,hashlib,statistics as st
ROOT=Path(__file__).resolve().parents[2]
KEYS=['global_T','global_q','global_u','global_s','near_q','near_s']
def read(p):return list(csv.DictReader((ROOT/p).open(encoding='utf-8-sig',newline='')))
def main():
 paths=['results/baseline_cpu/summary.csv','results/gpu_10x/summary.csv','results/baseline_cpu/per_case.csv','results/gpu_10x/per_case.csv','results/variational_ritz/per_case.csv','results/variational_ritz/sensitivity/sensitivity.csv','results/global_interface/invariance_probe/thermal_invariance.csv','configs/extension_cases.json']
 old,new=read(paths[2]),read(paths[3]);lookup={(v['case'],v['model']):v for v in old}
 for v in new:
  prev=lookup[(v['case'],v['model'])]
  assert all(abs(float(v[k])-float(prev[k]))<1e-6 for k in ['cx','cy','radius','k_ratio','E_ratio'])
 d={'baseline':{},'final_base':[],'paired':[],'case_summary':[],'sensitivity':read(paths[5]),'invariance':[], 'validation':[], 'source_sha256':{},'source_text_lf':['configs/extension_cases.json']}
 for phase,f in [('before',paths[0]),('extended',paths[1])]:
  d['baseline'][phase]={v['group']:{k:100*float(v[k+'_mean']) for k in KEYS} for v in read(f) if v['model']=='proposed'}
 for v in read(paths[1]):d['final_base'].append({'group':v['group'],'model':v['model'],**{k:100*float(v[k+'_mean']) for k in KEYS}})
 raw=read(paths[4])
 for case,model in sorted({(r['case'],r['model']) for r in raw}):
  ss=[v for v in raw if v['case']==case and v['model']==model]
  row={'case':case,'model':model,'group':ss[0]['group'],'seeds':len(ss),**{k:float(ss[0][k]) for k in ['cx','cy','radius','k_ratio','E_ratio']},**{k:100*st.mean(float(v[k]) for v in ss) for k in KEYS}}
  d['case_summary'].append(row)
 cases=sorted({v['case'] for v in raw if v['group'].startswith('fresh')})
 for c in cases:
  b=next(v for v in d['case_summary'] if v['case']==c and v['model']=='global_local');a=next(v for v in d['case_summary'] if v['case']==c and v['model']=='ritz')
  d['paired'].append({'case':c,'group':b['group'],'B':{k:b[k] for k in KEYS},'D':{k:a[k] for k in KEYS}})
 d['paired_stats']={}
 for k in KEYS:
  values=[v['D'][k] for v in d['paired']];worst=max(d['paired'],key=lambda v:v['D'][k])
  d['paired_stats'][k]={'wins':sum(v['D'][k]<v['B'][k] for v in d['paired']),'min':min(values),'median':st.median(values),'max':max(values),'worst_case':worst['case']}
 d['extensions']=[]
 for i,c in enumerate(json.loads((ROOT/paths[7]).read_text(encoding='utf-8'))):
  mm={m:next(v for v in d['case_summary'] if v['case']==c['id'] and v['model']==m) for m in ['global_local','ritz']}
  d['extensions'].append({'code':f'E{i+1:02d}',**c,'B':{k:mm['global_local'][k] for k in KEYS},'D':{k:mm['ritz'][k] for k in KEYS}})
 for v in d['sensitivity']:
  for k in KEYS:v[k]=100*float(v[k])
 for m in ['high_local','global_local','conditioned']:
  ss=[v for v in read(paths[6]) if v['model']==m]
  d['invariance'].append({'model':m,'T':max(float(v['T_change_percent']) for v in ss),'q':max(float(v['q_change_percent']) for v in ss)})
  for phys in ['thermal','mech']:
   files=[f'results/global_interface/{m}_seed{seed}/{phys}_history.json' for seed in [7,17,27]];paths+=files
   histories=[json.loads((ROOT/f).read_text())['validation'] for f in files]
   for step in [500,1000,1500,2000,2500,3000]:
    values=[next(x['physics_loss'] for x in hist if x['step']==step) for hist in histories]
    d['validation'].append({'model':m,'physics':phys,'step':step,'mean':st.mean(values),'sd':st.stdev(values)})
 d['amplitudes']=[]
 for group in ['fresh_ID','fresh_OOD15']:
  ss=[v for v in raw if v['group']==group and v['model']=='ritz']
  for key in ['alpha_T','alpha_u']:
   vals=[float(v[key]) for v in ss];d['amplitudes'].append({'group':group,'field':key,'mean':st.mean(vals),'min':min(vals),'max':max(vals)})
 for f in paths:
  b=(ROOT/f).read_bytes()
  if f in d['source_text_lf']:b=b.replace(b'\r\n',b'\n')
  d['source_sha256'][f]=hashlib.sha256(b).hexdigest()
 out=ROOT/'deliverables/data';(out/'detail_evidence.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
 for name,rows in [('all_case_summary',d['case_summary']),('correction_validation',d['validation'])]:
  with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 print('Matched baseline inputs:',len(new),'; case/model summaries:',len(d['case_summary']),'; fresh paired cases:',len(cases))
if __name__=='__main__':main()
