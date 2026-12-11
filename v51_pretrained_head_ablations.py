#!/usr/bin/env python3
"""Three matched head ablations plus paired exploratory validation analysis."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__import__("os").environ.get("SENTIMENT_PROJECT_ROOT", Path(__file__).resolve().parent))
SOURCE=ROOT/'v50_pretrained_hybrid_validation.py'
OUT=ROOT/'pretrained_head_ablations_v51'
VARIANTS=('no_gate','no_cnn','no_recurrent_attention')
MODELS=('roberta','roberta_bilstm','roberta_residual_hybrid')+VARIANTS
SEEDS=(42,13,2024)

def need(value,message):
    if not value:raise RuntimeError(message)

def load_source():
    need(SOURCE.is_file(),f'Missing V50 script: {SOURCE}')
    spec=importlib.util.spec_from_file_location('v50_source',SOURCE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def architecture(kind,torch,nn,encoder):
    class AblationHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=encoder
            self.lstm=nn.LSTM(768,128,batch_first=True,bidirectional=True)
            if kind!='no_recurrent_attention':self.attn=nn.Linear(256,1)
            self.global_project=nn.Sequential(nn.Linear(1024,256),nn.GELU())
            if kind!='no_cnn':
                self.convs=nn.ModuleList([nn.Conv1d(768,64,k,padding=0) for k in (2,3,5)])
                self.local_project=nn.Sequential(nn.Linear(192,256),nn.GELU())
            if kind=='no_cnn':pass
            elif kind=='no_gate':pass
            else:self.gate=nn.Linear(512,256)
            self.classifier=nn.Sequential(nn.LayerNorm(256),nn.Dropout(.1),
                nn.Linear(256,192),nn.GELU(),nn.Dropout(.1),nn.Linear(192,3))
        def forward(self,input_ids,attention_mask):
            h=self.encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
            lengths=attention_mask.sum(1).clamp(min=1)
            packed=nn.utils.rnn.pack_padded_sequence(h,lengths.cpu(),batch_first=True,enforce_sorted=False)
            packed_seq,_=self.lstm(packed)
            seq,_=nn.utils.rnn.pad_packed_sequence(packed_seq,batch_first=True,total_length=h.size(1))
            if kind=='no_recurrent_attention':
                recurrent=(seq*attention_mask.unsqueeze(-1)).sum(1)/lengths.unsqueeze(-1)
            else:
                scores=self.attn(seq).squeeze(-1).masked_fill(~attention_mask.bool(),-1e4)
                recurrent=(torch.softmax(scores,dim=1).unsqueeze(-1)*seq).sum(1)
            mean=(h*attention_mask.unsqueeze(-1)).sum(1)/lengths.unsqueeze(-1)
            global_feature=self.global_project(torch.cat([recurrent,mean],dim=1))
            if kind=='no_cnn':return self.classifier(global_feature)
            x=(h*attention_mask.unsqueeze(-1)).transpose(1,2)
            pooled=[]
            for k,conv in zip((2,3,5),self.convs):
                features=torch.nn.functional.gelu(conv(x))
                valid=(torch.arange(features.size(-1),device=h.device)[None,:]+k<=lengths[:,None])
                valid[:,0]=True
                pooled.append(features.masked_fill(~valid[:,None,:],-1e4).max(dim=-1).values)
            local=self.local_project(torch.cat(pooled,dim=1))
            if kind=='no_gate':fused=global_feature+local
            else:
                gate=torch.sigmoid(self.gate(torch.cat([global_feature,local],dim=1)))
                fused=global_feature+gate*local
            return self.classifier(fused)
    return AblationHead()

def predictions(folder,model,seed,expected_ids,expected_y,v50):
    path=folder/f'{model}_seed{seed}'/'validation_predictions.npz'
    with np.load(path,allow_pickle=False) as z:
        ids=z['annotation_id'].astype(str);y=z['y_true'].astype(int)
        p=z['probabilities'].astype(float)
    need(np.array_equal(ids,expected_ids) and np.array_equal(y,expected_y),
         f'Prediction alignment failed: {model}/{seed}')
    need(p.shape==(len(y),3) and np.isfinite(p).all(),f'Invalid probabilities: {model}/{seed}')
    saved=json.loads((folder/f'{model}_seed{seed}'/'result.json').read_text())
    need(abs(v50.metrics(y,p)['macro_f1']-saved['validation']['macro_f1'])<1e-7,
         f'Saved metric mismatch: {model}/{seed}')
    return p,saved

def mean_metric(y,probs,name,v50):
    return float(np.mean([v50.metrics(y,p)[name] for p in probs]))

def main():
    v50=load_source()
    train,val,manifest=v50.records()
    need(len(train)==1200 and len(val)==300,'V48 row count changed')
    need(v50.sha(v50.PRETRAINED/'model.safetensors')==
         json.loads((v50.OUT/'LOCKED_CONFIG.json').read_text())['pretrained_hash'],
         'Pretrained checkpoint changed')
    need((v50.OUT/'SUMMARY.json').is_file(), 'V50 incomplete')
    OUT.mkdir(parents=True,exist_ok=True)
    lock=dict(v48_hashes=manifest['output_hashes'],v50_source_sha256=v50.sha(SOURCE),
              pretrained_sha256=v50.sha(v50.PRETRAINED/'model.safetensors'),
              variants=VARIANTS,seeds=SEEDS,configuration=v50.CFG,
              selection='human validation macro-F1',gold_read=False)
    lockpath=OUT/'LOCKED_CONFIG.json'
    if lockpath.exists():need(json.loads(lockpath.read_text())==json.loads(json.dumps(lock)),'V51 lock changed')
    else:lockpath.write_text(json.dumps(lock,indent=2))
    v50.OUT=OUT
    v50.architecture=architecture
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(v50.PRETRAINED),local_files_only=True,use_fast=True)
    for kind in VARIANTS:
        for seed in SEEDS:
            run=OUT/f'{kind}_seed{seed}';result=run/'result.json'
            if result.exists():
                saved=json.loads(result.read_text())
                need(v50.sha(run/'best.pt')==saved['checkpoint_sha256'] and
                     (run/'validation_predictions.npz').is_file(),'Incomplete resume artifact')
                print('RESUME PASS',kind,seed,flush=True)
            else:
                print('RUN START',kind,seed,flush=True)
                v50.train_one(kind,seed,train,val,tokenizer)
    print('ANALYSIS: verifying six models x three seeds',flush=True)
    ids=np.array([r['annotation_id'] for r in val])
    y=np.array([v50.LABELS.index(r['human_label']) for r in val])
    all_p={};results={}
    for model in MODELS:
        folder=v50.BASELINE if model=='roberta' else (OUT if model in VARIANTS else v50.ROOT/'pretrained_hybrid_validation_v50')
        checked=[predictions(folder,model,seed,ids,y,v50) for seed in SEEDS]
        all_p[model]=[p for p,_ in checked]
        results[model]=dict(parameters=checked[0][1]['parameters'],
            per_seed=[dict(seed=seed,accuracy=r['validation']['accuracy'],
                     macro_f1=r['validation']['macro_f1'],macro_recall=r['validation']['macro_recall'])
                      for seed,(_,r) in zip(SEEDS,checked)],
            mean={name:mean_metric(y,all_p[model],name,v50)
                  for name in ('accuracy','macro_f1','macro_recall')})
    print('ANALYSIS: paired row bootstrap (3000 replicates)',flush=True)
    rng=np.random.default_rng(51042);replicates=3000
    comparison={}
    target=all_p['roberta_residual_hybrid']
    for control in ('roberta','roberta_bilstm')+VARIANTS:
        control_p=all_p[control];entry={}
        for metric in ('accuracy','macro_f1','macro_recall'):
            observed=100*(mean_metric(y,target,metric,v50)-mean_metric(y,control_p,metric,v50))
            samples=np.empty(replicates)
            for j in range(replicates):
                ix=rng.integers(0,len(y),len(y));yy=y[ix]
                samples[j]=100*(mean_metric(yy,[p[ix] for p in target],metric,v50)-
                                mean_metric(yy,[p[ix] for p in control_p],metric,v50))
            entry[metric]=dict(difference_pp=float(observed),
                percentile_95_interval_pp=np.quantile(samples,[.025,.975]).tolist(),
                seeds_with_positive_difference=int(sum(v50.metrics(y,a)[metric]>v50.metrics(y,b)[metric]
                    for a,b in zip(target,control_p))))
        comparison[f'hybrid_minus_{control}']=entry
    summary=dict(status='completed_validation_ablations_and_paired_analysis',
        train_rows=1200,validation_rows=300,gold_evaluated=False,models=results,
        paired_comparisons=comparison,method='Paired 300-row percentile bootstrap, fixed three trained seeds',
        limitations=['Exploratory validation; intervals do not account for model selection, repeated experiments, or unseen seeds.',
                     'No new independent human test or publication superiority established.'])
    (OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2))
    print('========== COPY SUMMARY START ==========',flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    print('========== COPY SUMMARY END ==========',flush=True)

if __name__=='__main__':main()
