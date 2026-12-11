#!/usr/bin/env python3
"""Matched human-label validation study; never opens the V41 gold labels."""
import csv, gzip, hashlib, json, os, random, subprocess, sys, time
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__import__("os").environ.get("SENTIMENT_PROJECT_ROOT", Path(__file__).resolve().parent))
DATA=ROOT/'human_training_package_v46/final_human_labels_v48'
OUT=ROOT/'human_validation_v49'
ARCH=ROOT/'gold_excluded_cycle_v41/model_source_v42_ablations.py'
MODEL=ROOT/'pretrained_roberta_base_v20'
TFPY=Path(__import__("os").environ.get("TF_PYTHON", sys.executable))
TORCHPY=Path(__import__("os").environ.get("TORCH_PYTHON", sys.executable))
SEEDS=(42,13,2024)
LABELS=('negative','neutral','positive')

def need(x,msg):
    if not x: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def read_data():
    m=json.loads((DATA/'FROZEN_HUMAN_TRAIN_VAL_MANIFEST.json').read_text())
    sets=[]
    for part in ('train','validation'):
        p=DATA/f'human_{part}.csv'
        need(sha(p)==m['output_hashes'][p.name],f'Frozen data changed: {p}')
        with p.open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
        need(len(rows)==(1200 if part=='train' else 300),'Wrong data length')
        need(all(r['human_label'] in LABELS for r in rows),'Unknown human label')
        sets.append(rows)
    tr,va=sets
    need(not {r['cache_row'] for r in tr}&{r['cache_row'] for r in va},'Row overlap')
    need(not {r['text_group'] for r in tr}&{r['text_group'] for r in va},'Group overlap')
    need(not {r['raw_tweet'].lower().strip() for r in tr}&{r['raw_tweet'].lower().strip() for r in va},'Text overlap')
    return tr,va,m

def metrics(y,p):
    pred=np.argmax(p,axis=1)
    cm=np.zeros((3,3),dtype=int)
    np.add.at(cm,(y,pred),1)
    recall=np.diag(cm)/np.maximum(cm.sum(axis=1),1)
    precision=np.diag(cm)/np.maximum(cm.sum(axis=0),1)
    f1=2*precision*recall/np.maximum(precision+recall,1e-12)
    return dict(accuracy=float(np.mean(pred==y)),macro_f1=float(np.mean(f1)),
                macro_recall=float(np.mean(recall)),confusion_matrix=cm.tolist())

def save_run(kind,seed,model,p,y,epochs,best,start,extra):
    run=OUT/f'{kind}_seed{seed}'
    np.savez_compressed(run/'validation_predictions.npz',
                        annotation_id=np.array([r['annotation_id'] for r in read_data()[1]],dtype='U32'),
                        y_true=y,probabilities=p.astype(np.float32))
    result=dict(model=kind,seed=seed,epochs_ran=epochs,best_epoch=best,
                validation=metrics(y,p),seconds=round(time.time()-start,2),
                checkpoint_sha256=sha(run/'checkpoint.pt' if kind=='roberta' else run/'best.weights.h5'),
                **extra)
    (run/'result.json').write_text(json.dumps(result,indent=2))
    print('RUN COMPLETE',kind,seed,'validation macro-F1',result['validation']['macro_f1'],flush=True)

def hybrid(seed):
    import importlib.util
    os.environ['TF_DETERMINISTIC_OPS']='1'
    import tensorflow as tf
    from tensorflow import keras
    need(len(tf.config.list_physical_devices('GPU'))==1,'Expected one visible GPU')
    tf.config.experimental.set_memory_growth(tf.config.list_physical_devices('GPU')[0],True)
    keras.utils.set_random_seed(seed)
    keras.mixed_precision.set_global_policy('float32')
    spec=importlib.util.spec_from_file_location('frozen_arch',ARCH)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    tr,va,_=read_data()
    counts=Counter(w for r in tr for w in r['raw_tweet'].split())
    vocab={w:i+2 for i,(w,_) in enumerate(counts.most_common(79998))}
    def encode(rows):
        x=np.zeros((len(rows),96),dtype=np.int32)
        for i,r in enumerate(rows):
            ids=[vocab.get(w,1) for w in r['raw_tweet'].split()[:96]] or [1]
            x[i,:len(ids)]=ids
        return x
    xtr,xva=encode(tr),encode(va)
    ytr=np.array([LABELS.index(r['human_label']) for r in tr],dtype=np.int32)
    yva=np.array([LABELS.index(r['human_label']) for r in va],dtype=np.int32)
    run=OUT/f'residual_hybrid_seed{seed}';run.mkdir(parents=True,exist_ok=True)
    model=mod.model_factory(tf,keras,'residual_hybrid',len(vocab)+2,96,192,4,384,128,.1)
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=2e-4,weight_decay=1e-5,clipnorm=1),
                  loss=keras.losses.SparseCategoricalCrossentropy())
    values=[]
    class ValF1(keras.callbacks.Callback):
        def on_epoch_end(self,epoch,logs=None):
            p=self.model.predict(xva,batch_size=256,verbose=0)
            v=metrics(yva,p)['macro_f1'];values.append(v);logs['val_macro_f1']=v
            print('HYBRID',seed,'epoch',epoch+1,'val macro-F1',round(v,6),flush=True)
    ckpt=run/'best.weights.h5';start=time.time()
    hist=model.fit(xtr,ytr,epochs=18,batch_size=128,verbose=2,shuffle=True,
          callbacks=[ValF1(),keras.callbacks.ModelCheckpoint(str(ckpt),monitor='val_macro_f1',mode='max',save_best_only=True,save_weights_only=True),
                     keras.callbacks.EarlyStopping(monitor='val_macro_f1',mode='max',patience=4)])
    model.load_weights(str(ckpt));p=model.predict(xva,batch_size=256,verbose=0)
    (run/'vocab.json').write_text(json.dumps(vocab))
    save_run('residual_hybrid',seed,model,p,yva,len(hist.history['loss']),int(np.argmax(values)+1),start,
             dict(parameters=model.count_params(),vocab_sha256=sha(run/'vocab.json')))

def roberta(seed):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tr,va,_=read_data()
    need(torch.cuda.is_available() and torch.cuda.device_count()==1,'Expected one visible GPU')
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);torch.cuda.manual_seed_all(seed)
    tokenizer=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True)
    def tensors(rows):
        e=tokenizer([r['raw_tweet'] for r in rows],max_length=128,truncation=True,
                    padding='max_length',return_tensors='pt')
        y=torch.tensor([LABELS.index(r['human_label']) for r in rows],dtype=torch.long)
        return e,y
    te,ty=tensors(tr);ve,vy=tensors(va);device=torch.device('cuda:0')
    model=AutoModelForSequenceClassification.from_pretrained(str(MODEL),num_labels=3,
                local_files_only=True,ignore_mismatched_sizes=True).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    steps_per_epoch=(len(tr)+31)//32;total=steps_per_epoch*5;warm=max(1,int(total*.1))
    from transformers import get_linear_schedule_with_warmup
    scheduler=get_linear_schedule_with_warmup(opt,warm,total)
    run=OUT/f'roberta_seed{seed}';run.mkdir(parents=True,exist_ok=True)
    def evaluate():
        model.eval();probs=[]
        with torch.no_grad():
            for j in range(0,len(va),32):
                out=model(**{k:v[j:j+32].to(device) for k,v in ve.items()})
                probs.append(torch.softmax(out.logits,dim=-1).cpu().numpy())
        return np.concatenate(probs)
    best=-1;best_epoch=0;stale=0;start=time.time();epochs_ran=0
    for epoch in range(1,6):
        model.train();order=torch.randperm(len(tr),generator=torch.Generator().manual_seed(seed+epoch))
        opt.zero_grad(set_to_none=True)
        for j in range(0,len(tr),16):
            idx=order[j:j+16]
            batch={k:v[idx].to(device) for k,v in te.items()}
            labels=ty[idx].to(device)
            loss=model(**batch,labels=labels).loss/2
            loss.backward()
            if (j//16+1)%2==0 or j+16>=len(tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                opt.step();scheduler.step();opt.zero_grad(set_to_none=True)
        p=evaluate();v=metrics(vy.numpy(),p)['macro_f1'];epochs_ran=epoch
        print('ROBERTA',seed,'epoch',epoch,'val macro-F1',round(v,6),flush=True)
        if v>best+1e-12:
            best=v;best_epoch=epoch;stale=0
            torch.save(model.state_dict(),run/'checkpoint.pt')
        else: stale+=1
        if stale>=2: break
    model.load_state_dict(torch.load(run/'checkpoint.pt',map_location=device,weights_only=True))
    p=evaluate()
    save_run('roberta',seed,model,p,vy.numpy(),epochs_ran,best_epoch,start,
             dict(parameters=sum(x.numel() for x in model.parameters())))

def parent():
    tr,va,m=read_data()
    need(ARCH.is_file() and MODEL.joinpath('model.safetensors').is_file(),'Model source missing')
    need(TFPY.is_file() and TORCHPY.is_file(),'Python environment missing')
    OUT.mkdir(parents=True,exist_ok=True)
    config=dict(train_sha256=m['output_hashes']['human_train.csv'],
                validation_sha256=m['output_hashes']['human_validation.csv'],
                architecture_sha256=sha(ARCH),pretrained_local_hash=sha(MODEL/'model.safetensors'),
                seeds=list(SEEDS),selection='human validation macro-F1',gold_read=False)
    lock=OUT/'LOCKED_CONFIG.json'
    if lock.exists(): need(json.loads(lock.read_text())==config,'Configuration changed')
    else: lock.write_text(json.dumps(config,indent=2))
    tf_env=os.environ.copy();torch_env=os.environ.copy()
    torch_env.pop('LD_LIBRARY_PATH',None)
    print('START: 3 seeds x 2 models; human validation only',flush=True)
    for kind in ('roberta','hybrid'):
        for seed in SEEDS:
            name='roberta' if kind=='roberta' else 'residual_hybrid'
            done=OUT/f'{name}_seed{seed}'/'result.json'
            if done.exists():
                result=json.loads(done.read_text())
                ck=OUT/f'{name}_seed{seed}'/('checkpoint.pt' if kind=='roberta' else 'best.weights.h5')
                need(sha(ck)==result['checkpoint_sha256'],'Checkpoint changed on resume')
                print('RESUME PASS',name,seed,flush=True);continue
            env=torch_env if kind=='roberta' else tf_env
            python=TORCHPY if kind=='roberta' else TFPY
            print('RUN START',name,seed,flush=True)
            subprocess.run([str(python),'-u',str(Path(__file__).resolve()),'--worker',kind,str(seed)],
                           env=env,check=True)
    results=[json.loads((OUT/f'{n}_seed{s}'/'result.json').read_text())
             for n in ('roberta','residual_hybrid') for s in SEEDS]
    summary=dict(status='completed_human_validation_only',train_rows=len(tr),
                 validation_rows=len(va),gold_evaluated=False,runs=results)
    (OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2))
    print('========== COPY SUMMARY START ==========',flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    print('========== COPY SUMMARY END ==========',flush=True)

if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--worker':
        {'roberta':roberta,'hybrid':hybrid}[sys.argv[2]](int(sys.argv[3]))
    else: parent()
