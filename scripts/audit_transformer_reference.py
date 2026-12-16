"""Teacher-forced held-writer perturbation audit. Hinge-trained gap is diagnostic only."""
import argparse,hashlib,json,os,sys
from pathlib import Path
os.environ['WANDB_MODE']='offline'

import numpy as np
import torch
import wandb
from iamhw.data import TensorBatches
from iamhw.transformer import HandwritingTransformer,transformer_loss
from train_transformer_gpu import attention_stats,shuffled_text

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--transformer-checkpoint',type=Path,required=True)
 p.add_argument('--cache',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--num-lines',type=int,default=80)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 torch.set_num_threads(1);torch.manual_seed(17)
 c=torch.load(a.cache,map_location='cpu',weights_only=False)
 st=torch.load(a.transformer_checkpoint,map_location='cpu',weights_only=False)
 m=HandwritingTransformer(**st['model_config']);m.load_state_dict(st['model']);m.eval()
 assert st['charset']==c['charset']
 assert {c['records'][i]['writer'] for i in c['train']}.isdisjoint(c['records'][i]['writer'] for i in c['validation'])
 # Fixed 80 real lines, separate from free-running prompt selection.
 ids=sorted(c['validation'])[:a.num_lines];assert len(ids)==a.num_lines
 loader=TensorBatches(c,torch.device('cpu'))
 sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
 conf=dict(command=sys.argv,checkpoint_sha256=sha(a.transformer_checkpoint),cache_sha256=sha(a.cache),num_lines=len(ids),gap_is_evidence=False)
 run=wandb.init(project='iam-transformer',name=a.output.name,group='reference-audit',job_type='eval',dir=str(a.output),config=conf)
 rows=[]
 try:
  with torch.no_grad():
   for i in ids:
    x,text,y,mask=loader.prepare([i]);comp=mask.sum(1)<c['max_points']
    o=transformer_loss(m,x,text,y,mask,comp,ga_weight=0)
    s=transformer_loss(m,x,shuffled_text(text),y,mask,comp,ga_weight=0)
    cov,end,back=attention_stats(o['align'],mask,m.tokens_from_onehot(text),comp)
    raw,_,_=m(x,text);pl=raw[-1].sigmoid().squeeze(-1);lift=(y[:,:,2]>.5)&mask.bool();non=(y[:,:,2]<=.5)&mask.bool()
    rows.append(dict(line_id=c['records'][i]['line_id'],writer=c['records'][i]['writer'],complete=bool(comp[0]),matched_nll=float(o['nll']),shuffled_nll=float(s['nll']),text_gap=float(s['nll']-o['nll']),p_lift=float(pl[lift].mean()) if lift.any() else None,p_nonlift=float(pl[non].mean()) if non.any() else None,coverage=cov[0] if cov else None,end_within2=bool(end[0]) if end else None))
  summary={k:float(np.mean([r[k] for r in rows if r[k] is not None])) for k in ['matched_nll','shuffled_nll','text_gap','p_lift','p_nonlift','coverage','end_within2']}
  assert all(np.isfinite(list(summary.values())))
  (a.output/'rows.json').write_text(json.dumps(rows,indent=2)+'\n')
  (a.output/'summary.json').write_text(json.dumps(dict(config=conf,summary=summary,warning='Text gap is hinge-trained and is NOT evidence for model ranking'),indent=2)+'\n')
  run.log(summary);run.log({'lines':wandb.Table(columns=list(rows[0]),data=[[r[k] for k in rows[0]] for r in rows])});run.summary.update(dict(summary,run_status='completed'))
 finally:wandb.finish()
 print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
