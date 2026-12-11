#!/usr/bin/env python3
"""Exploratory human-guided pseudo-label study. Never opens human-gold labels."""
import csv, hashlib, importlib.util, json, random, time
from pathlib import Path

import numpy as np

ROOT = Path(__import__("os").environ.get("SENTIMENT_PROJECT_ROOT", Path(__file__).resolve().parent))
OUT = ROOT/'filtered_pseudo_human_v52'
SEEDS = (42,13,2024)
KINDS = ('no_cnn','roberta_residual_hybrid')
LABELS = ('negative','neutral','positive')
POOL_CAP = 60000
PER_CLASS = 1000
MIN_TEACHER_PROB = .80
MIN_MEAN_PROB = .90
PSEUDO_EPOCHS = 1
HUMAN_EPOCHS = 5

def need(value, message):
    if not value: raise RuntimeError(message)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def module(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def save(path, value):
    path.write_text(json.dumps(value,indent=2),encoding='utf-8')

def pool_rows(train,val):
    import pandas as pd
    freeze=ROOT/'gold_excluded_cycle_v41'
    manifest=json.loads((freeze/'FROZEN_HUMAN_GOLD_PROTOCOL.json').read_text())
    cache_path=Path(manifest['source_cache'])
    eligible_path=freeze/manifest['eligible_silver_rows_file']
    need(sha(cache_path)==manifest['source_cache_sha256'],'Source cache hash changed')
    need(sha(eligible_path)==manifest['eligible_silver_rows_sha256'],'Eligible rows hash changed')
    cache=pd.read_parquet(cache_path,columns=['text','label']).reset_index(drop=True)
    eligible=pd.read_csv(eligible_path,usecols=['cache_row']).cache_row.to_numpy(np.int64)
    split=pd.read_csv(ROOT/'sentiment_revision_v3_20261103_001917_948423'/'text_group_disjoint.csv.gz',
                      usecols=['cache_row','split','text_group'])
    need(split.cache_row.is_unique,'Duplicate split IDs')
    # The V41 eligible manifest omits human-gold rows. Exclude their whole text
    # groups as well, without opening gold annotations or their labels.
    gold_related_groups=set(split.loc[~split.cache_row.isin(eligible),'text_group'].astype(str))
    excluded_rows={int(r['cache_row']) for r in train+val}
    excluded_groups={str(r['text_group']) for r in train+val}|gold_related_groups
    split=split.loc[split.split.eq('train') & split.cache_row.isin(eligible) &
                    ~split.cache_row.isin(excluded_rows) &
                    ~split.text_group.astype(str).isin(excluded_groups)]
    blocked={' '.join(r['raw_tweet'].lower().split()) for r in train+val}
    texts=cache.text.iloc[split.cache_row.to_numpy(np.int64)].fillna('').astype(str)
    split=split.loc[~texts.str.lower().str.split().str.join(' ').isin(blocked).to_numpy()].copy()
    need(len(split)>POOL_CAP,'Insufficient disjoint training pool')
    # Sampling uses original silver class solely to ensure coverage, never as target.
    labels=cache.label.iloc[split.cache_row.to_numpy(np.int64)].to_numpy()
    split['silver_stratum']=labels
    sampled=[]
    for _,part in split.groupby('silver_stratum'):
        sampled.append(part.sample(n=min(len(part),POOL_CAP//3),random_state=52042))
    selected=pd.concat(sampled).sort_values('cache_row')
    ids=selected.cache_row.to_numpy(np.int64)
    raw=cache.text.iloc[ids].fillna('').astype(str).tolist()
    need(len(set(ids))==len(ids) and not set(ids)&excluded_rows,'Selection integrity failure')
    return ids,raw,dict(eligible_pool=int(len(split)),teacher_inference_rows=len(ids))

def teacher_pseudo(ids,texts,tokenizer):
    import torch
    from transformers import AutoModelForSequenceClassification
    v49=ROOT/'human_validation_v49'
    model_path=ROOT/'pretrained_roberta_base_v20'
    all_predictions=[]
    for seed in SEEDS:
        folder=v49/f'roberta_seed{seed}'
        saved=json.loads((folder/'result.json').read_text())
        need(sha(folder/'checkpoint.pt')==saved['checkpoint_sha256'],f'Teacher changed: {seed}')
        torch.manual_seed(seed)
        model=AutoModelForSequenceClassification.from_pretrained(str(model_path),num_labels=3,
                    local_files_only=True,ignore_mismatched_sizes=True)
        model.load_state_dict(torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True))
        model.to('cuda').eval()
        probabilities=[]
        with torch.inference_mode():
            for start in range(0,len(texts),64):
                enc=tokenizer(texts[start:start+64],max_length=128,truncation=True,
                              padding=True,return_tensors='pt').to('cuda')
                probabilities.append(torch.softmax(model(**enc).logits,dim=1).cpu().numpy())
                if (start//64+1)%100==0:
                    print(f'TEACHER seed={seed}: {min(start+64,len(texts))}/{len(texts)}',flush=True)
        all_predictions.append(np.concatenate(probabilities))
        del model
        torch.cuda.empty_cache()
    ps=np.stack(all_predictions)
    labels=ps.argmax(2)
    same=np.all(labels==labels[0:1],axis=0)
    confidence=np.take_along_axis(ps,labels[:,:,None],axis=2).squeeze(-1)
    good=(same & np.all(confidence>=MIN_TEACHER_PROB,axis=0) &
          (np.mean(confidence,axis=0)>=MIN_MEAN_PROB))
    rng=np.random.default_rng(52042)
    selected=[];counts={}
    for cls,name in enumerate(LABELS):
        candidates=np.flatnonzero(good & (labels[0]==cls))
        counts[name]=int(len(candidates))
        chosen=rng.choice(candidates,size=min(PER_CLASS,len(candidates)),replace=False)
        selected.extend(chosen.tolist())
    selected=np.array(sorted(selected),dtype=np.int64)
    print('CONSENSUS CANDIDATES:',counts,'SELECTED:',len(selected),flush=True)
    need(all(counts[k]>=100 for k in LABELS),
         'Too few high-confidence examples in a class. Thresholds are locked; stop without retuning.')
    return ids[selected], [texts[i] for i in selected],labels[0,selected].astype(np.int64),counts

def train(kind,seed,human,val,pseudo_text,pseudo_y,tokenizer,v50,v51):
    import torch
    from torch import nn
    from transformers import AutoModel,get_linear_schedule_with_warmup
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    def encode(texts):
        return tokenizer(texts,max_length=128,truncation=True,padding='max_length',return_tensors='pt')
    ht=encode([r['raw_tweet'] for r in human]);hy=torch.tensor([LABELS.index(r['human_label']) for r in human])
    vt=encode([r['raw_tweet'] for r in val]);vy=np.array([LABELS.index(r['human_label']) for r in val])
    pt=encode(pseudo_text);py=torch.tensor(pseudo_y)
    encoder=AutoModel.from_pretrained(str(v50.PRETRAINED),local_files_only=True)
    model=(v51.architecture(kind,torch,nn,encoder) if kind=='no_cnn' else
           v50.architecture(kind,torch,nn,encoder)).to('cuda')
    run=OUT/f'{kind}_seed{seed}';run.mkdir(exist_ok=True)
    start=time.time()
    def predict():
        model.eval();out=[]
        with torch.inference_mode():
            for j in range(0,len(val),32):
                x={k:v[j:j+32].to('cuda') for k,v in vt.items() if k in ('input_ids','attention_mask')}
                out.append(torch.softmax(model(**x),dim=1).cpu().numpy())
        return np.concatenate(out)
    def stage(enc,y,epochs,lr,label,select):
        steps=(len(y)+31)//32
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
        sch=get_linear_schedule_with_warmup(opt,max(1,int(steps*epochs*.1)),steps*epochs)
        best=-1.;best_epoch=0;stale=0
        for epoch in range(1,epochs+1):
            model.train();opt.zero_grad(set_to_none=True)
            order=torch.randperm(len(y),generator=torch.Generator().manual_seed(seed+epoch+100*int(select)))
            for j in range(0,len(y),16):
                ix=order[j:j+16]
                x={k:v[ix].to('cuda') for k,v in enc.items() if k in ('input_ids','attention_mask')}
                loss=nn.functional.cross_entropy(model(**x),y[ix].to('cuda'))/2
                loss.backward()
                if (j//16+1)%2==0 or j+16>=len(y):
                    nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();sch.step();opt.zero_grad(set_to_none=True)
            if select:
                score=v50.metrics(vy,predict())['macro_f1']
                print(f'{kind} seed{seed} {label} epoch{epoch} val_macro_f1={score:.6f}',flush=True)
                if score>best+1e-12:
                    best=score;best_epoch=epoch;stale=0;torch.save(model.state_dict(),run/'best.pt')
                else:stale+=1
                if stale>=2:break
            else:print(f'{kind} seed{seed} pseudo epoch{epoch}/{epochs}',flush=True)
        return best_epoch
    # Pseudo labels are an initialization stage; selection uses human validation only.
    stage(pt,py,PSEUDO_EPOCHS,1e-5,'pseudo',False)
    epoch=stage(ht,hy,HUMAN_EPOCHS,2e-5,'human',True)
    model.load_state_dict(torch.load(run/'best.pt',map_location='cuda',weights_only=True))
    p=predict()
    np.savez_compressed(run/'validation_predictions.npz',annotation_id=np.array([r['annotation_id'] for r in val],dtype='U32'),
                        y_true=vy,probabilities=p.astype('float32'))
    result=dict(model=kind,seed=seed,parameters=sum(x.numel() for x in model.parameters()),
                best_human_epoch=epoch,validation=v50.metrics(vy,p),seconds=round(time.time()-start,2),
                checkpoint_sha256=sha(run/'best.pt'))
    save(run/'result.json',result)
    print('COMPLETE',kind,seed,result['validation']['macro_f1'],flush=True)
    return result

def main():
    import torch
    from transformers import AutoTokenizer
    need(torch.cuda.is_available() and torch.cuda.device_count()==1,'Exactly one visible CUDA GPU required')
    v50=module(ROOT/'v50_pretrained_hybrid_validation.py','v50_for_v52')
    v51=module(ROOT/'v51_pretrained_head_ablations.py','v51_for_v52')
    human,val,manifest=v50.records()
    need(len(human)==1200 and len(val)==300,'V48 human data changed')
    need((ROOT/'pretrained_head_ablations_v51'/'SUMMARY.json').is_file(),'V51 incomplete')
    OUT.mkdir(exist_ok=True)
    lock=dict(config=dict(pool_cap=POOL_CAP,per_class=PER_CLASS,min_teacher_prob=MIN_TEACHER_PROB,
                          min_mean_prob=MIN_MEAN_PROB,pseudo_epochs=PSEUDO_EPOCHS,human_epochs=HUMAN_EPOCHS),
              inputs={name:sha(ROOT/name) for name in ('v49_human_validation.py',
                     'v50_pretrained_hybrid_validation.py','v51_pretrained_head_ablations.py')},
              human_hashes=manifest['output_hashes'],seeds=SEEDS,variants=KINDS,gold_evaluated=False)
    lock_path=OUT/'LOCKED_CONFIG.json'
    if lock_path.exists():need(json.loads(lock_path.read_text())==json.loads(json.dumps(lock)),'Changed V52 configuration')
    else:save(lock_path,lock)
    tokenizer=AutoTokenizer.from_pretrained(str(v50.PRETRAINED),local_files_only=True,use_fast=True)
    frozen=OUT/'pseudo_selection.npz'
    if frozen.exists():
        saved=json.loads((OUT/'pseudo_selection_meta.json').read_text())
        need(sha(frozen)==saved['sha256'],'Pseudo selection changed')
        with np.load(frozen,allow_pickle=False) as z:
            ids=z['cache_row'];texts=z['raw_tweet'].tolist();labels=z['pseudo_label']
        need(len(ids)==len(set(ids)),'Duplicate pseudo rows')
        print('RESUME VERIFIED PSEUDO SELECTION',len(ids),flush=True)
    else:
        ids,texts,pool_info=pool_rows(human,val)
        selected,raw,labels,counts=teacher_pseudo(ids,texts,tokenizer)
        np.savez_compressed(frozen,cache_row=selected,raw_tweet=np.array(raw,dtype=str),pseudo_label=labels)
        save(OUT/'pseudo_selection_meta.json',dict(sha256=sha(frozen),pool=pool_info,candidates=counts,
                                                   selected=len(selected),uses_silver_as_target=False))
        texts=raw
    results=[]
    for kind in KINDS:
        for seed in SEEDS:
            run=OUT/f'{kind}_seed{seed}'
            if (run/'result.json').exists():
                result=json.loads((run/'result.json').read_text())
                need(sha(run/'best.pt')==result['checkpoint_sha256'] and
                     (run/'validation_predictions.npz').is_file(),'Incomplete resume run')
                print('RESUME',kind,seed,flush=True)
            else:result=train(kind,seed,human,val,texts,labels,tokenizer,v50,v51)
            results.append(result)
    clean=json.loads((ROOT/'pretrained_head_ablations_v51'/'SUMMARY.json').read_text())['models']
    summary=dict(status='completed_exploratory_pseudo_validation',human_train=1200,human_validation=300,
                 pseudo_examples=len(labels),gold_evaluated=False,results={},limitations=[
                 'Validation reused following V49-V51 experiments; cannot establish independent superiority.',
                 'Pseudo-labels are machine-generated and never described as human labels.'])
    for kind in KINDS:
        current=[r for r in results if r['model']==kind]
        summary['results'][kind]=dict(clean_v51=clean[kind]['mean'],
            pseudo_then_human={k:float(np.mean([r['validation'][k] for r in current]))
                               for k in ('accuracy','macro_f1','macro_recall')},
            seeds=[dict(seed=r['seed'],validation=r['validation']) for r in current])
    save(OUT/'SUMMARY.json',summary)
    print('========== COPY SUMMARY START ==========',flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    print('========== COPY SUMMARY END ==========',flush=True)

if __name__=='__main__':main()
