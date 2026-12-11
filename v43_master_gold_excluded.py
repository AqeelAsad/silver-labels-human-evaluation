#!/usr/bin/env python3
"""Fresh silver training with a single locked human-gold evaluation."""
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix

ROOT = Path(__import__("os").environ.get("SENTIMENT_PROJECT_ROOT", Path(__file__).resolve().parent))
FREEZE = ROOT / 'gold_excluded_cycle_v41'
SOURCE = FREEZE / 'model_source_v42_ablations.py'
OUT = ROOT / 'gold_excluded_master_v43'
SPLITS = ROOT / 'sentiment_revision_v3_20261103_001917_948423'
PROTOCOLS = ('text_group_disjoint', 'temporal_group_disjoint')
MODELS = ('residual_hybrid', 'no_gate', 'no_cnn', 'no_recurrent_attention', 'transformer')
SEEDS = (42, 13, 2024)
LABELS = ('negative', 'neutral', 'positive')
CONFIG = dict(maxlen=96, max_vocab=80000, embed_dim=192, heads=4,
              ff_dim=384, lstm_units=128, dropout=0.1, batch=256,
              predict_batch=512, epochs=18, patience=4, lr=2e-4,
              weight_decay=1e-5, precision='float32')

def need(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def atomic_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
    os.replace(tmp, path)

def metrics(y, p):
    pred = np.argmax(p, axis=1)
    return dict(n=int(len(y)), accuracy=float(accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, labels=[0,1,2], average='macro', zero_division=0)),
                macro_recall=float(recall_score(y, pred, labels=[0,1,2], average='macro', zero_division=0)),
                confusion_matrix=confusion_matrix(y, pred, labels=[0,1,2]).tolist())

def build_vocab(texts):
    count = Counter(w for s in texts for w in str(s).split())
    return {w:i+2 for i,(w,_) in enumerate(count.most_common(CONFIG['max_vocab']-2))}

def encode(texts, vocab):
    out = np.zeros((len(texts), CONFIG['maxlen']), dtype=np.int32)
    for i,s in enumerate(texts):
        ids = [vocab.get(w, 1) for w in str(s).split()[:CONFIG['maxlen']]]
        if not ids: ids = [1]
        out[i,:len(ids)] = ids
    return out

def load_module(path):
    spec = importlib.util.spec_from_file_location('frozen_architecture_v42', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def data_preflight():
    manifest = json.loads((FREEZE/'FROZEN_HUMAN_GOLD_PROTOCOL.json').read_text())
    checks = [(Path(manifest['source_cache']), manifest['source_cache_sha256']),
              (Path(manifest['source_metadata']), manifest['source_metadata_sha256']),
              (FREEZE/manifest['human_gold_file'], manifest['human_gold_sha256']),
              (FREEZE/manifest['eligible_silver_rows_file'], manifest['eligible_silver_rows_sha256'])]
    for path, expected in checks:
        need(path.is_file() and sha(path)==expected, f'Frozen input changed: {path}')
    check = json.loads((FREEZE/'model_source_v42_check.json').read_text())
    need(sha(SOURCE)==check['corrected_sha256'], 'Architecture source changed')
    cache = pd.read_parquet(checks[0][0]).reset_index(drop=True)
    gold = pd.read_csv(checks[2][0], usecols=['annotation_id','cache_row','raw_tweet'])
    eligible = pd.read_csv(checks[3][0])
    need(len(gold)==2160 and gold.cache_row.is_unique, 'Gold row integrity failure')
    need(not set(gold.cache_row)&set(eligible.cache_row), 'Gold row leakage')
    need(np.array_equal(cache.text.fillna('').iloc[gold.cache_row.to_numpy(int)].astype(str).to_numpy(),
                        gold.raw_tweet.fillna('').astype(str).to_numpy()), 'Gold text mismatch')
    need(cache[['clean_text','label']].notna().all().all(), 'Missing clean text or labels')
    return manifest, cache, gold, eligible

def protocol_data(protocol, cache, gold, eligible):
    split = pd.read_csv(SPLITS/(protocol+'.csv.gz'))
    need({'cache_row','split','text_group','label'}.issubset(split), 'Split schema mismatch')
    need(split.cache_row.is_unique, 'Duplicate split rows')
    need(split.groupby('text_group').split.nunique().max()==1, 'Text group leakage in original split')
    need(np.array_equal(cache.label.iloc[split.cache_row.to_numpy(int)].to_numpy(),split.label.to_numpy()),
         'Split labels mismatch')
    gold_groups = set(split.loc[split.cache_row.isin(gold.cache_row), 'text_group'])
    gold_raw = set(gold.raw_tweet.fillna('').astype(str).str.lower().str.split().str.join(' '))
    eligible_set = set(eligible.cache_row.to_numpy(int))
    split = split.loc[split.cache_row.isin(eligible_set) & ~split.text_group.isin(gold_groups)].copy()
    normalized = cache.text.fillna('').iloc[split.cache_row.to_numpy(int)].astype(str).str.lower().str.split().str.join(' ').to_numpy()
    split = split.loc[~np.isin(normalized, list(gold_raw))].copy()
    tr = split.loc[split.split.eq('train'),'cache_row'].to_numpy(int)
    va = split.loc[split.split.eq('validation'),'cache_row'].to_numpy(int)
    need(len(tr)>1000 and len(va)>1000, 'Insufficient train/validation rows')
    need(not (set(tr)|set(va))&set(gold.cache_row), 'Gold row leakage after filtering')
    return tr, va, dict(train=len(tr), validation=len(va), excluded_gold_groups=len(gold_groups))

def train_one(tf, keras, arch, protocol, name, seed, cache, tr, va):
    run = OUT/protocol/f'{name}_seed{seed}'
    run.mkdir(parents=True,exist_ok=True)
    done = run/'silver_validation.json'
    if done.exists():
        recorded=json.loads(done.read_text())
        need((run/'best.weights.h5').is_file() and (run/'vocab.json.gz').is_file(), f'Incomplete saved run {run}')
        need(sha(run/'best.weights.h5')==recorded['checkpoint_sha256'], f'Checkpoint changed: {run}')
        print('RESUME PASS', protocol, name, seed,flush=True)
        return recorded
    train_text=cache.clean_text.iloc[tr].astype(str).tolist()
    val_text=cache.clean_text.iloc[va].astype(str).tolist()
    vocab=build_vocab(train_text)
    xtr=encode(train_text,vocab); xva=encode(val_text,vocab)
    ytr=cache.label.iloc[tr].to_numpy(np.int32)
    yva=cache.label.iloc[va].to_numpy(np.int32)
    del train_text,val_text
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model=arch.model_factory(tf,keras,name,len(vocab)+2,CONFIG['maxlen'],CONFIG['embed_dim'],
                             CONFIG['heads'],CONFIG['ff_dim'],CONFIG['lstm_units'],CONFIG['dropout'])
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=CONFIG['lr'],
                   weight_decay=CONFIG['weight_decay'],clipnorm=1.0),
                  loss=keras.losses.SparseCategoricalCrossentropy(),metrics=['accuracy'])
    # Selection is exclusively on silver validation macro-F1.
    class SilverF1(keras.callbacks.Callback):
        def __init__(self): super().__init__(); self.values=[]
        def on_epoch_end(self,epoch,logs=None):
            p=self.model.predict(xva,batch_size=CONFIG['predict_batch'],verbose=0).argmax(1)
            value=float(f1_score(yva,p,labels=[0,1,2],average='macro',zero_division=0))
            self.values.append(value)
            logs['val_macro_f1']=value
            print(f'{protocol}/{name}/seed{seed} epoch={epoch+1} silver_val_macro_f1={value:.6f}',flush=True)
    callback=SilverF1()
    ckpt=run/'best.weights.h5'
    started=time.perf_counter()
    print('TRAIN START',protocol,name,seed,'rows',len(tr),'val',len(va),flush=True)
    history=model.fit(xtr,ytr,validation_data=(xva,yva),epochs=CONFIG['epochs'],
              batch_size=CONFIG['batch'],shuffle=True,verbose=2,callbacks=[callback,
              keras.callbacks.ModelCheckpoint(str(ckpt),monitor='val_macro_f1',mode='max',save_best_only=True,save_weights_only=True),
              keras.callbacks.EarlyStopping(monitor='val_macro_f1',mode='max',patience=CONFIG['patience'],restore_best_weights=True)])
    model.load_weights(str(ckpt))
    p=model.predict(xva,batch_size=CONFIG['predict_batch'],verbose=0)
    with gzip.open(run/'vocab.json.gz','wt',encoding='utf-8') as f: json.dump(vocab,f)
    result=dict(protocol=protocol,model=name,seed=seed,parameters=model.count_params(),
                best_epoch=int(np.argmax(callback.values)+1),epochs_ran=len(history.history['loss']),
                seconds=round(time.perf_counter()-started,2),silver_validation=metrics(yva,p),
                checkpoint_sha256=sha(ckpt),vocab_sha256=sha(run/'vocab.json.gz'))
    atomic_json(done,result)
    print('TRAIN COMPLETE',protocol,name,seed,result['silver_validation']['macro_f1'],flush=True)
    del model,xtr,xva
    keras.backend.clear_session()
    return result

def gold_evaluate(tf,keras,arch,cache,gold,all_runs):
    # This function is called only after all 30 neural runs have finished.
    need(len(all_runs)==len(PROTOCOLS)*len(MODELS)*len(SEEDS), 'Incomplete training cycle')
    locked=pd.read_csv(FREEZE/'human_gold_locked_2160.csv')
    need(np.array_equal(locked.cache_row.to_numpy(int),gold.cache_row.to_numpy(int)), 'Gold order changed')
    y=locked.human_gold_label.map({s:i for i,s in enumerate(LABELS)}).to_numpy(np.int32)
    need(np.isin(y,[0,1,2]).all(), 'Invalid human gold label')
    texts=cache.clean_text.iloc[gold.cache_row.to_numpy(int)].astype(str).tolist()
    results=[]
    for item in all_runs:
        protocol,name,seed=item['protocol'],item['model'],item['seed']
        run=OUT/protocol/f'{name}_seed{seed}'
        with gzip.open(run/'vocab.json.gz','rt',encoding='utf-8') as f: vocab=json.load(f)
        need(sha(run/'vocab.json.gz')==item['vocab_sha256'], 'Vocab changed')
        need(sha(run/'best.weights.h5')==item['checkpoint_sha256'], 'Checkpoint changed')
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        model=arch.model_factory(tf,keras,name,len(vocab)+2,CONFIG['maxlen'],CONFIG['embed_dim'],
                    CONFIG['heads'],CONFIG['ff_dim'],CONFIG['lstm_units'],CONFIG['dropout'])
        need(model.count_params()==item['parameters'], 'Parameter mismatch')
        model.load_weights(str(run/'best.weights.h5'))
        p=model.predict(encode(texts,vocab),batch_size=CONFIG['predict_batch'],verbose=0).astype(np.float32)
        result=dict(protocol=protocol,model=name,seed=seed,human_gold=metrics(y,p))
        np.savez_compressed(run/'human_gold_predictions.npz',annotation_id=gold.annotation_id.to_numpy(),
                            cache_row=gold.cache_row.to_numpy(int),y_true=y,probabilities=p)
        atomic_json(run/'human_gold_result.json',result)
        results.append(result)
        print('GOLD',protocol,name,seed,result['human_gold']['macro_f1'],flush=True)
        del model
    atomic_json(OUT/'HUMAN_GOLD_RESULTS.json',results)
    return results

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--evaluate-gold',action='store_true',help='Separate deliberate locked evaluation after training')
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    manifest,cache,gold,eligible=data_preflight()
    os.environ['TF_DETERMINISTIC_OPS']='1'
    import tensorflow as tf
    from tensorflow import keras
    gpus=tf.config.list_physical_devices('GPU')
    need(len(gpus)==1,f'Expected one visible GPU; found {len(gpus)}')
    tf.config.experimental.set_memory_growth(gpus[0],True)
    tf.config.experimental.enable_op_determinism()
    keras.mixed_precision.set_global_policy('float32')
    arch=load_module(SOURCE)
    state_path=OUT/'STATUS.json'
    freeze_hash=sha(FREEZE/'FROZEN_HUMAN_GOLD_PROTOCOL.json')
    config=dict(freeze_sha256=freeze_hash,architecture_sha256=sha(SOURCE),
                config=CONFIG,protocols=PROTOCOLS,models=MODELS,seeds=SEEDS,
                selection='silver validation macro-F1; earliest best epoch',
                gold_access='after all runs complete, via explicit --evaluate-gold')
    cfg_path=OUT/'LOCKED_CONFIG.json'
    if cfg_path.exists(): need(json.loads(cfg_path.read_text())==json.loads(json.dumps(config)), 'Run config changed')
    else: atomic_json(cfg_path,config)
    if args.evaluate_gold:
        need(state_path.exists(), 'Training phase has not finished')
        state=json.loads(state_path.read_text())
        need(state['status']=='completed_silver_training', 'Training not complete')
        need(not (OUT/'HUMAN_GOLD_RESULTS.json').exists(), 'Gold already evaluated; refusing repeat')
        results=gold_evaluate(tf,keras,arch,cache,gold,state['runs'])
        state.update(status='completed_human_gold_evaluation',human_gold_evaluated=True)
        atomic_json(state_path,state)
        print('========== COPY SUMMARY START ==========',flush=True)
        print(json.dumps(dict(status=state['status'],n=len(gold),runs=len(results),output=str(OUT)),indent=2),flush=True)
        print('========== COPY SUMMARY END ==========',flush=True)
        return
    state=json.loads(state_path.read_text()) if state_path.exists() else dict(status='running',runs=[],human_gold_evaluated=False)
    need(state['status'] in ('running','completed_silver_training'), 'Unexpected status')
    if state['status']=='completed_silver_training':
        print('Already completed silver training. Gold requires --evaluate-gold.',flush=True);return
    rows=[]
    for protocol in PROTOCOLS:
        tr,va,count=protocol_data(protocol,cache,gold,eligible)
        print('PROTOCOL',protocol,count,flush=True)
        for name in MODELS:
            for seed in SEEDS:
                result=train_one(tf,keras,arch,protocol,name,seed,cache,tr,va)
                rows.append(result)
                state['runs']=rows
                atomic_json(state_path,state)
    state.update(status='completed_silver_training',runs=rows)
    atomic_json(state_path,state)
    print('========== COPY SUMMARY START ==========',flush=True)
    print(json.dumps(dict(status=state['status'],runs=len(rows),output=str(OUT),
                          human_gold_evaluated=False),indent=2),flush=True)
    print('========== COPY SUMMARY END ==========',flush=True)

if __name__=='__main__': main()
