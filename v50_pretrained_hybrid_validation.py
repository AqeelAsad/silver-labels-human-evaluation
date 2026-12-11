#!/usr/bin/env python3
"""V50: human-validation-only RoBERTa head comparison. No gold set access."""
import csv, hashlib, json, os, random, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__import__("os").environ.get("SENTIMENT_PROJECT_ROOT", Path(__file__).resolve().parent))
DATA = ROOT/'human_training_package_v46/final_human_labels_v48'
PRETRAINED = ROOT/'pretrained_roberta_base_v20'
BASELINE = ROOT/'human_validation_v49'
OUT = ROOT/'pretrained_hybrid_validation_v50'
LABELS = ('negative','neutral','positive')
SEEDS = (42,13,2024)
VARIANTS = ('roberta_bilstm','roberta_residual_hybrid')
CFG = dict(max_length=128,batch=16,gradient_accumulation=2,predict_batch=32,
           epochs=5,patience=2,lr=2e-5,weight_decay=.01,warmup_fraction=.1,
           max_grad_norm=1.,precision='float32',selection='human_validation_macro_f1')

def need(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def records():
    manifest=json.loads((DATA/'FROZEN_HUMAN_TRAIN_VAL_MANIFEST.json').read_text())
    result=[]
    for part,n in (('train',1200),('validation',300)):
        path=DATA/f'human_{part}.csv'
        need(sha(path)==manifest['output_hashes'][path.name],f'Changed data: {path}')
        with path.open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
        need(len(rows)==n and all(r['human_label'] in LABELS for r in rows),f'Invalid {part} rows')
        result.append(rows)
    train,val=result
    need(not {r['cache_row'] for r in train}&{r['cache_row'] for r in val},'Row overlap')
    need(not {r['text_group'] for r in train}&{r['text_group'] for r in val},'Group overlap')
    return train,val,manifest

def metrics(y,p):
    q=p.argmax(1); cm=np.zeros((3,3),dtype=np.int64)
    np.add.at(cm,(y,q),1)
    recall=np.diag(cm)/np.maximum(cm.sum(1),1)
    precision=np.diag(cm)/np.maximum(cm.sum(0),1)
    f1=2*precision*recall/np.maximum(precision+recall,1e-12)
    return dict(accuracy=float(np.mean(y==q)),macro_f1=float(f1.mean()),
                macro_recall=float(recall.mean()),confusion_matrix=cm.tolist(),
                per_class_recall={LABELS[i]:float(recall[i]) for i in range(3)})

def architecture(kind, torch, nn, encoder):
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=encoder
            self.lstm=nn.LSTM(768,128,batch_first=True,bidirectional=True)
            if kind=='roberta_bilstm':
                self.classifier=nn.Sequential(nn.Dropout(.1),nn.Linear(256,3))
            else:
                self.attn=nn.Linear(256,1)
                self.global_project=nn.Sequential(nn.Linear(1024,256),nn.GELU())
                self.convs=nn.ModuleList([nn.Conv1d(768,64,k,padding=0) for k in (2,3,5)])
                self.local_project=nn.Sequential(nn.Linear(192,256),nn.GELU())
                self.gate=nn.Linear(512,256)
                self.classifier=nn.Sequential(nn.LayerNorm(256),nn.Dropout(.1),
                    nn.Linear(256,192),nn.GELU(),nn.Dropout(.1),nn.Linear(192,3))
        def forward(self,input_ids,attention_mask):
            h=self.encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
            lengths=attention_mask.sum(1).clamp(min=1)
            packed=nn.utils.rnn.pack_padded_sequence(h,lengths.cpu(),batch_first=True,enforce_sorted=False)
            seq_packed,(states,_)=self.lstm(packed)
            if kind=='roberta_bilstm':
                return self.classifier(torch.cat([states[-2],states[-1]],dim=1))
            seq,_=nn.utils.rnn.pad_packed_sequence(seq_packed,batch_first=True,total_length=h.size(1))
            scores=self.attn(seq).squeeze(-1).masked_fill(~attention_mask.bool(),-1e4)
            attention=(torch.softmax(scores,dim=1).unsqueeze(-1)*seq).sum(1)
            mean=(h*attention_mask.unsqueeze(-1)).sum(1)/lengths.unsqueeze(-1)
            global_feature=self.global_project(torch.cat([attention,mean],dim=1))
            x=(h*attention_mask.unsqueeze(-1)).transpose(1,2)
            # Zero invalid convolution windows before temporal maximum.
            pooled=[]
            for k,conv in zip((2,3,5),self.convs):
                features=torch.nn.functional.gelu(conv(x))
                valid=(torch.arange(features.size(-1),device=h.device)[None,:]+k<=lengths[:,None])
                valid[:,0]=True  # short tweets still have one valid pooled window
                features=features.masked_fill(~valid[:,None,:],-1e4)
                pooled.append(features.max(dim=-1).values)
            local=self.local_project(torch.cat(pooled,dim=1))
            gate=torch.sigmoid(self.gate(torch.cat([global_feature,local],dim=1)))
            fused=global_feature+gate*local
            return self.classifier(fused)
    return Head()

def train_one(kind,seed,train,val,tokenizer):
    import torch
    from torch import nn
    from transformers import AutoModel, get_linear_schedule_with_warmup
    need(torch.cuda.is_available() and torch.cuda.device_count()==1,'One GPU required')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    device=torch.device('cuda:0')
    def tensors(rows):
        e=tokenizer([r['raw_tweet'] for r in rows],max_length=128,truncation=True,
                    padding='max_length',return_tensors='pt')
        y=torch.tensor([LABELS.index(r['human_label']) for r in rows],dtype=torch.long)
        return e,y
    te,ty=tensors(train);ve,vy=tensors(val)
    encoder=AutoModel.from_pretrained(str(PRETRAINED),local_files_only=True)
    model=architecture(kind,torch,nn,encoder).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'])
    updates_per_epoch=(len(train)+CFG['batch']*CFG['gradient_accumulation']-1)//(CFG['batch']*CFG['gradient_accumulation'])
    total=updates_per_epoch*CFG['epochs'];warmup=max(1,int(total*CFG['warmup_fraction']))
    scheduler=get_linear_schedule_with_warmup(opt,warmup,total)
    run=OUT/f'{kind}_seed{seed}';run.mkdir(parents=True,exist_ok=True)
    y=vy.numpy()
    def predict():
        model.eval();ps=[]
        with torch.no_grad():
            for j in range(0,len(val),CFG['predict_batch']):
                inp={k:v[j:j+CFG['predict_batch']].to(device) for k,v in ve.items()
                     if k in ('input_ids','attention_mask')}
                ps.append(torch.softmax(model(**inp),dim=1).cpu().numpy())
        return np.concatenate(ps)
    start=time.time();best=-1;best_epoch=0;stale=0;epochs_ran=0
    for epoch in range(1,CFG['epochs']+1):
        model.train();opt.zero_grad(set_to_none=True)
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+epoch))
        for batch_no,j in enumerate(range(0,len(train),CFG['batch']),start=1):
            ix=order[j:j+CFG['batch']]
            inp={k:v[ix].to(device) for k,v in te.items() if k in ('input_ids','attention_mask')}
            logits=model(**inp)
            loss=nn.functional.cross_entropy(logits,ty[ix].to(device))/CFG['gradient_accumulation']
            loss.backward()
            if batch_no%CFG['gradient_accumulation']==0 or j+CFG['batch']>=len(train):
                nn.utils.clip_grad_norm_(model.parameters(),CFG['max_grad_norm'])
                opt.step();scheduler.step();opt.zero_grad(set_to_none=True)
        p=predict();v=metrics(y,p)['macro_f1'];epochs_ran=epoch
        print(f'{kind} seed{seed} epoch{epoch} human_val_macro_f1={v:.6f}',flush=True)
        if v>best+1e-12:
            best=v;best_epoch=epoch;stale=0
            torch.save(model.state_dict(),run/'best.pt')
        else: stale+=1
        if stale>=CFG['patience']:break
    model.load_state_dict(torch.load(run/'best.pt',map_location=device,weights_only=True))
    p=predict()
    np.savez_compressed(run/'validation_predictions.npz',
                        annotation_id=np.array([r['annotation_id'] for r in val],dtype='U32'),
                        y_true=y,probabilities=p.astype('float32'))
    result=dict(model=kind,seed=seed,parameters=sum(t.numel() for t in model.parameters()),
                epochs_ran=epochs_ran,best_epoch=best_epoch,seconds=round(time.time()-start,2),
                validation=metrics(y,p),checkpoint_sha256=sha(run/'best.pt'))
    (run/'result.json').write_text(json.dumps(result,indent=2))
    print('RUN COMPLETE',kind,seed,'macro-F1',result['validation']['macro_f1'],flush=True)

def main():
    from transformers import AutoTokenizer
    train,val,manifest=records()
    need(BASELINE.joinpath('SUMMARY.json').is_file(),'V49 baseline summary missing')
    baseline=json.loads((BASELINE/'SUMMARY.json').read_text())
    need(baseline['status']=='completed_human_validation_only' and not baseline['gold_evaluated'],
         'V49 baseline status mismatch')
    need(PRETRAINED.joinpath('model.safetensors').is_file(),'Offline pretrained checkpoint missing')
    OUT.mkdir(parents=True,exist_ok=True)
    lock=dict(config=CFG,data_hashes=manifest['output_hashes'],
              pretrained_hash=sha(PRETRAINED/'model.safetensors'),
              tokenizer_hash=sha(PRETRAINED/'tokenizer.json'),
              variants=VARIANTS,seeds=SEEDS,validation_only=True)
    lock_path=OUT/'LOCKED_CONFIG.json'
    if lock_path.exists():need(json.loads(lock_path.read_text())==json.loads(json.dumps(lock)),'Configuration changed')
    else:lock_path.write_text(json.dumps(lock,indent=2))
    tokenizer=AutoTokenizer.from_pretrained(str(PRETRAINED),local_files_only=True,use_fast=True)
    for kind in VARIANTS:
        for seed in SEEDS:
            run=OUT/f'{kind}_seed{seed}';result=run/'result.json'
            if result.exists():
                saved=json.loads(result.read_text())
                need(sha(run/'best.pt')==saved['checkpoint_sha256'] and
                     (run/'validation_predictions.npz').is_file(),'Incomplete resume artifact')
                print('RESUME PASS',kind,seed,flush=True);continue
            print('RUN START',kind,seed,flush=True)
            train_one(kind,seed,train,val,tokenizer)
    all_results={}
    for kind in ('roberta',)+VARIANTS:
        folder=BASELINE if kind=='roberta' else OUT
        runs=[]
        for seed in SEEDS:
            r=json.loads((folder/f'{kind}_seed{seed}'/'result.json').read_text())
            with np.load(folder/f'{kind}_seed{seed}'/'validation_predictions.npz',allow_pickle=False) as z:
                y=z['y_true'];ids=z['annotation_id'].astype(str);p=z['probabilities']
            need(np.array_equal(y,np.array([LABELS.index(v['human_label']) for v in val])) and
                 np.array_equal(ids,np.array([v['annotation_id'] for v in val])),f'Baseline alignment failed: {kind}/{seed}')
            need(abs(metrics(y,p)['macro_f1']-r['validation']['macro_f1'])<1e-7,'Saved score mismatch')
            runs.append(r)
        all_results[kind]=dict(runs=runs,mean_accuracy=float(np.mean([r['validation']['accuracy'] for r in runs])),
            mean_macro_f1=float(np.mean([r['validation']['macro_f1'] for r in runs])),
            mean_macro_recall=float(np.mean([r['validation']['macro_recall'] for r in runs])))
    summary=dict(status='completed_pretrained_head_validation',train_rows=len(train),
        validation_rows=len(val),gold_evaluated=False,results=all_results,
        limitations=['Exploratory human validation after previous experiments; not independent test.',
                     'Heads differ in parameters and computational cost; architecture benefit is empirical.'])
    (OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2))
    print('========== COPY SUMMARY START ==========',flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    print('========== COPY SUMMARY END ==========',flush=True)

if __name__=='__main__':main()
