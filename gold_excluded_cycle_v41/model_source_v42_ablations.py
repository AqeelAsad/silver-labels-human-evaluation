#!/usr/bin/env python3
"""Validation-only neural screening on exact verified sentiment splits."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS','0')
import argparse, gzip, hashlib, importlib.metadata, json, platform, random, time, traceback, zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

PROTOCOLS=('text_group_disjoint','temporal_group_disjoint')
MODELS=('bilstm','transformer','original_hybrid','proposed_hybrid','residual_hybrid','no_gate','no_cnn','no_recurrent_attention')
LABELS=(0,1,2)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def text_sha(value): return hashlib.sha256(str(value).encode()).hexdigest()

def save_json(path,obj):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf-8')
    os.replace(tmp,path)

def scores(y,p):
    return {'n':int(len(y)),'accuracy':float(accuracy_score(y,p)),
            'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),
            'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist(),
            'class_report':classification_report(y,p,labels=LABELS,target_names=['negative','neutral','positive'],output_dict=True,zero_division=0)}

def preflight(project,split_dir,expected):
    cache_path=project/'results/covid_clean.parquet'
    if not cache_path.is_file() or sha(cache_path)!=expected['cache_sha256']: raise ValueError('Cache missing/SHA mismatch')
    for name,digest in expected['split_files'].items():
        path=split_dir/name
        if not path.is_file() or sha(path)!=digest: raise ValueError('Verified split input missing/changed: '+name)
    report=json.loads((split_dir/'REPORT.json').read_text())
    if report.get('issues'): raise ValueError('V3 split report contains issues')
    cache=pd.read_parquet(cache_path).reset_index(drop=True)
    if not {'text','clean_text','label'}.issubset(cache): raise ValueError('Cache schema mismatch')
    meta=pd.read_csv(split_dir/'metadata_manifest.csv.gz')
    result={}
    for protocol in PROTOCOLS:
        d=pd.read_csv(split_dir/(protocol+'.csv.gz'))
        rows=d.cache_row.to_numpy(int)
        if not d.cache_row.is_unique or not d.cache_row.between(0,len(cache)-1).all(): raise ValueError(protocol+': invalid rows')
        if not np.array_equal(cache.label.iloc[rows].to_numpy(int),d.label.to_numpy(int)): raise ValueError(protocol+': labels misaligned')
        if not np.array_equal(cache.text.fillna('').iloc[rows].map(text_sha).to_numpy(),d.text_hash.to_numpy()): raise ValueError(protocol+': text hashes misaligned')
        if set(d.split)!={'train','validation','test'} or d.groupby('text_group').split.nunique().max()!=1: raise ValueError(protocol+': split/group failure')
        joined=d.merge(meta[['cache_row','exclusion_reason','period']],on='cache_row',validate='one_to_one')
        if joined.exclusion_reason.notna().any(): raise ValueError(protocol+': quarantined row included')
        if protocol.startswith('temporal') and not joined.period.eq(joined.split).all(): raise ValueError(protocol+': period mismatch')
        result[protocol]=d
    return cache,result

def build_vocab(texts,max_vocab):
    counts=Counter(token for text in texts for token in str(text).split())
    return {word:i+2 for i,(word,_) in enumerate(counts.most_common(max_vocab-2))}

def encode(texts,vocab,maxlen):
    out=np.zeros((len(texts),maxlen),dtype=np.int32)
    for i,text in enumerate(texts):
        ids=[vocab.get(w,1) for w in str(text).split()[:maxlen]]
        out[i,:len(ids)]=ids
    return out

def save_vocab(path,vocab):
    with gzip.open(path,'wt',encoding='utf-8') as f: json.dump(vocab,f,ensure_ascii=False)

def import_tf(require_gpu=True,mixed_precision=True):
    import tensorflow as tf
    from tensorflow import keras
    gpus=tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        try: tf.config.experimental.set_memory_growth(gpu,True)
        except RuntimeError: pass
    if require_gpu and not gpus: raise RuntimeError('No TensorFlow GPU detected. Use --allow-cpu only for deliberate smoke tests.')
    if mixed_precision and gpus: keras.mixed_precision.set_global_policy('mixed_float16')
    return tf,keras,gpus

def model_factory(tf,keras,name,vocab_size,maxlen,embed_dim,heads,ff_dim,lstm_units,dropout):
    L=keras.layers

    class TokenPositionEmbedding(L.Layer):
        def __init__(self,**kwargs):
            super().__init__(**kwargs); self.supports_masking=True
            self.token=L.Embedding(vocab_size,embed_dim,mask_zero=True,name='token_embedding')
            self.position=L.Embedding(maxlen,embed_dim,name='position_embedding')
        def call(self,ids):
            length=tf.shape(ids)[1]; pos=tf.range(length)[None,:]
            return self.token(ids)+self.position(pos)
        def compute_mask(self,ids,mask=None): return keras.ops.not_equal(ids,0)

    class CorrectTransformer(L.Layer):
        def __init__(self,**kwargs):
            super().__init__(**kwargs); self.supports_masking=True
            self.n1=L.LayerNormalization(epsilon=1e-6); self.n2=L.LayerNormalization(epsilon=1e-6)
            self.att=L.MultiHeadAttention(num_heads=heads,key_dim=embed_dim//heads,dropout=dropout)
            self.ff=keras.Sequential([L.Dense(ff_dim,activation='gelu'),L.Dropout(dropout),L.Dense(embed_dim)])
            self.d1=L.Dropout(dropout); self.d2=L.Dropout(dropout)
        def call(self,x,mask=None,training=False):
            q=self.n1(x); am=None if mask is None else mask[:,None,:]
            x=x+self.d1(self.att(q,q,attention_mask=am,training=training),training=training)
            return x+self.d2(self.ff(self.n2(x),training=training),training=training)
        def compute_mask(self,x,mask=None): return mask

    class LegacyTransformer(L.Layer):
        def __init__(self,**kwargs):
            super().__init__(**kwargs); self.supports_masking=True
            self.att=L.MultiHeadAttention(num_heads=heads,key_dim=embed_dim)
            self.ff=keras.Sequential([L.Dense(ff_dim,activation='relu'),L.Dropout(dropout),L.Dense(embed_dim)])
            self.n1=L.LayerNormalization(epsilon=1e-6); self.n2=L.LayerNormalization(epsilon=1e-6)
            self.d1=L.Dropout(dropout); self.d2=L.Dropout(dropout)
        def call(self,x,mask=None,training=False):
            am=None if mask is None else mask[:,None,:]
            x=self.n1(x+self.d1(self.att(x,x,attention_mask=am,training=training),training=training))
            return self.n2(x+self.d2(self.ff(x,training=training),training=training))
        def compute_mask(self,x,mask=None): return mask

    class AttentionPool(L.Layer):
        def __init__(self,**kwargs): super().__init__(**kwargs); self.score=L.Dense(1)
        def call(self,x,mask=None):
            s=tf.squeeze(self.score(x),-1)
            if mask is not None: s=tf.where(mask,s,tf.cast(-1e4,s.dtype))
            a=tf.nn.softmax(s,axis=1); return tf.reduce_sum(x*tf.expand_dims(a,-1),axis=1)

    class MaskedMean(L.Layer):
        def call(self,x,mask=None):
            if mask is None:return tf.reduce_mean(x,axis=1)
            m=tf.cast(mask,x.dtype)[...,None]
            return tf.reduce_sum(x*m,axis=1)/tf.maximum(tf.reduce_sum(m,axis=1),tf.cast(1.0,x.dtype))

    def head(x):
        x=L.LayerNormalization()(x); x=L.Dropout(dropout)(x)
        x=L.Dense(192,activation='gelu')(x); x=L.Dropout(dropout)(x)
        return L.Dense(3,activation='softmax',dtype='float32',name='sentiment')(x)

    ids=L.Input((maxlen,),dtype='int32',name='tokens')
    if name=='bilstm':
        x=L.Embedding(vocab_size,embed_dim,mask_zero=True)(ids)
        x=L.Bidirectional(L.LSTM(lstm_units,dropout=dropout))(x); out=head(x)
    elif name=='transformer':
        x=TokenPositionEmbedding()(ids)
        for i in range(2): x=CorrectTransformer(name=f'transformer_{i+1}')(x)
        out=head(AttentionPool()(x))
    elif name=='original_hybrid':
        # Faithful structure: token embedding -> two legacy Tx blocks -> BiLSTM -> MLP.
        x=L.Embedding(vocab_size,embed_dim,mask_zero=True,name='token_embedding')(ids)
        for i in range(2): x=LegacyTransformer(name=f'legacy_transformer_{i+1}')(x)
        x=L.Bidirectional(L.LSTM(lstm_units,dropout=dropout))(x); out=head(x)
    elif name=='proposed_hybrid':
        emb=TokenPositionEmbedding(name='masked_token_position')(ids)
        tx=emb
        for i in range(2): tx=CorrectTransformer(name=f'masked_transformer_{i+1}')(tx)
        seq=L.Bidirectional(L.LSTM(lstm_units,return_sequences=True,dropout=dropout),name='context_bilstm')(tx)
        recurrent=AttentionPool(name='recurrent_attention_pool')(seq)
        global_ctx=MaskedMean(name='transformer_masked_mean')(tx)
        local=[]
        for kernel in (2,3,5):
            c=L.Conv1D(64,kernel,padding='same',activation='gelu',use_bias=False,name=f'local_conv_{kernel}')(emb)
            local.append(L.GlobalMaxPooling1D()(c))
        combined=L.Concatenate(name='local_global_features')([recurrent,global_ctx]+local)
        gate=L.Dense(256,activation='sigmoid',name='fusion_gate')(combined)
        candidate=L.Dense(256,activation='tanh',name='fusion_candidate')(combined)
        fused=L.Multiply(name='gated_fusion')([gate,candidate]); out=head(fused)
    elif name in ('residual_hybrid','no_gate','no_cnn','no_recurrent_attention'):
        # Preserve global Transformer/BiLSTM evidence; add CNN local evidence residually.
        emb=TokenPositionEmbedding(name='masked_token_position')(ids)
        tx=emb
        for i in range(2): tx=CorrectTransformer(name=f'masked_transformer_{i+1}')(tx)
        seq=L.Bidirectional(L.LSTM(lstm_units,return_sequences=True,dropout=dropout),name='context_bilstm')(tx)
        recurrent=(MaskedMean(name='recurrent_masked_mean')(seq) if name=='no_recurrent_attention' else AttentionPool(name='recurrent_attention_pool')(seq))
        global_ctx=MaskedMean(name='transformer_masked_mean')(tx)
        local=[]
        for kernel in (() if name=='no_cnn' else (2,3,5)):
            c=L.Conv1D(64,kernel,padding='same',activation='gelu',use_bias=False,name=f'local_conv_{kernel}')(emb)
            local.append(L.GlobalMaxPooling1D()(c))
        global_path=L.Dense(256,activation='gelu',name='global_path')(L.Concatenate(name='global_features')([recurrent,global_ctx]))
        local_path=(None if name=='no_cnn' else L.Dense(256,activation='gelu',name='local_path')(L.Concatenate(name='local_features')(local)))
        gate=(None if name in ('no_gate','no_cnn') else L.Dense(256,activation='sigmoid',name='residual_gate')(L.Concatenate(name='gate_inputs')([global_path,local_path])))
        if name=='no_cnn':
            fused=global_path
        elif name=='no_gate':
            fused=L.Add(name='ungated_residual_fusion')([global_path,local_path])
        else:
            fused=L.Add(name='residual_gated_fusion')([global_path,L.Multiply()([gate,local_path])])
        out=head(fused)
    else: raise ValueError(name)
    return keras.Model(ids,out,name=name)

class ValidationMacroF1:
    """Factory because callback base class exists only after TensorFlow import."""
    @staticmethod
    def create(keras,x,y,batch):
        class Callback(keras.callbacks.Callback):
            def __init__(self):
                super().__init__(); self.values=[]
            def on_epoch_end(self,epoch,logs=None):
                pred=self.model.predict(x,batch_size=batch,verbose=0).argmax(1)
                value=float(f1_score(y,pred,labels=LABELS,average='macro',zero_division=0))
                self.values.append(value)
                if logs is None: logs={}
                logs['val_macro_f1']=value
                print(f' epoch={epoch+1} val_macro_f1={value:.6f}',flush=True)
        return Callback()

def run_one(tf,keras,args,protocol,name,seed,cache,split,out):
    run_dir=out/protocol/f'{name}_seed{seed}'; run_dir.mkdir(parents=True,exist_ok=True)
    result_path=run_dir/'result.json'
    if result_path.exists():
        result=json.loads(result_path.read_text()); print('[resume] skip completed',protocol,name,seed,flush=True); return result
    train_rows=split.loc[split.split.eq('train'),'cache_row'].to_numpy(int)
    val_rows=split.loc[split.split.eq('validation'),'cache_row'].to_numpy(int)
    train_text=cache.clean_text.fillna('').iloc[train_rows].astype(str).tolist()
    val_text=cache.clean_text.fillna('').iloc[val_rows].astype(str).tolist()
    vocab=build_vocab(train_text,args.max_vocab); vocab_path=run_dir/'vocab.json.gz'; save_vocab(vocab_path,vocab)
    x_train=encode(train_text,vocab,args.maxlen); x_val=encode(val_text,vocab,args.maxlen)
    y_train=cache.label.iloc[train_rows].to_numpy(np.int32); y_val=cache.label.iloc[val_rows].to_numpy(np.int32)
    del train_text,val_text
    os.environ['PYTHONHASHSEED']=str(seed); random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed); keras.backend.clear_session()
    model=model_factory(tf,keras,name,len(vocab)+2,args.maxlen,args.embed_dim,args.heads,args.ff_dim,args.lstm_units,args.dropout)
    optimizer=keras.optimizers.AdamW(learning_rate=args.lr,weight_decay=args.weight_decay,clipnorm=1.0)
    loss=keras.losses.SparseCategoricalCrossentropy()
    model.compile(optimizer=optimizer,loss=loss,metrics=['accuracy'])
    checkpoint=run_dir/'best.weights.h5'; metric_cb=ValidationMacroF1.create(keras,x_val,y_val,args.predict_batch)
    callbacks=[metric_cb,
        keras.callbacks.ModelCheckpoint(checkpoint,monitor='val_macro_f1',mode='max',save_best_only=True,save_weights_only=True,verbose=1),
        keras.callbacks.EarlyStopping(monitor='val_macro_f1',mode='max',patience=args.patience,restore_best_weights=True,verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor='val_macro_f1',mode='max',factor=0.5,patience=2,min_lr=1e-6,verbose=1),
        keras.callbacks.CSVLogger(run_dir/'history.csv',append=False)]
    print(f'[train] {protocol} {name} seed={seed} train={len(y_train)} val={len(y_val)} vocab={len(vocab)+2} params={model.count_params()}',flush=True)
    started=time.perf_counter()
    history=model.fit(x_train,y_train,validation_data=(x_val,y_val),epochs=args.epochs,batch_size=args.batch,shuffle=True,callbacks=callbacks,verbose=2)
    seconds=time.perf_counter()-started
    model.load_weights(checkpoint)
    prob=model.predict(x_val,batch_size=args.predict_batch,verbose=0); pred=prob.argmax(1)
    result=scores(y_val,pred); result.update({'protocol':protocol,'model':name,'seed':seed,'partition':'validation','test_evaluated':False,
        'train_n':len(y_train),'validation_n':len(y_val),'vocab_size':len(vocab)+2,'maxlen':args.maxlen,'parameters':int(model.count_params()),
        'epochs_ran':len(history.history['loss']),'training_seconds':seconds,'best_epoch':int(np.argmax(metric_cb.values)+1),
        'checkpoint_sha256':sha(checkpoint),'vocab_sha256':sha(vocab_path)})
    np.savez_compressed(run_dir/'validation_predictions.npz',cache_row=val_rows,y_true=y_val,y_pred=pred,probabilities=prob.astype(np.float32),text_group=split.loc[split.split.eq('validation'),'text_group'].to_numpy())
    save_json(result_path,result); keras.backend.clear_session(); return result

def pack(out):
    archive=Path(str(out)+'_report.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.name not in {'best.weights.h5','vocab.json.gz'}: z.write(p,str(p.relative_to(out)))
    print('UPLOAD REPORT ZIP:',archive,flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--project',type=Path,required=True); ap.add_argument('--splits-dir',type=Path,required=True); ap.add_argument('--output-dir',type=Path)
    ap.add_argument('--protocols',nargs='+',choices=PROTOCOLS,default=list(PROTOCOLS)); ap.add_argument('--models',nargs='+',choices=MODELS,default=['transformer','original_hybrid','residual_hybrid']); ap.add_argument('--seeds',type=int,nargs='+',default=[42,13,2024])
    ap.add_argument('--maxlen',type=int,default=64); ap.add_argument('--max-vocab',type=int,default=80000); ap.add_argument('--embed-dim',type=int,default=192); ap.add_argument('--heads',type=int,default=4); ap.add_argument('--ff-dim',type=int,default=384); ap.add_argument('--lstm-units',type=int,default=128)
    ap.add_argument('--dropout',type=float,default=0.20); ap.add_argument('--batch',type=int,default=512); ap.add_argument('--predict-batch',type=int,default=1024); ap.add_argument('--epochs',type=int,default=18); ap.add_argument('--patience',type=int,default=4); ap.add_argument('--lr',type=float,default=3e-4); ap.add_argument('--weight-decay',type=float,default=1e-5)
    ap.add_argument('--allow-cpu',action='store_true'); ap.add_argument('--no-mixed-precision',action='store_true')
    args=ap.parse_args()
    if args.embed_dim%args.heads: ap.error('--embed-dim must be divisible by --heads')
    project=args.project.expanduser().resolve(); split_dir=args.splits_dir.expanduser().resolve()
    out=(args.output_dir.expanduser().resolve() if args.output_dir else project/('sentiment_neural_v7_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))); out.mkdir(parents=True,exist_ok=True)
    state={'status':'running','stage':'architecture_screen','partition':'validation_only','test_evaluated':False,'test_predictions_written':False,'runs':[],'issues':[]}
    try:
        expected=json.loads(Path(__file__).with_name('verified_inputs.json').read_text()); cache,splits=preflight(project,split_dir,expected)
        tf,keras,gpus=import_tf(not args.allow_cpu,not args.no_mixed_precision)
        config={'arguments':vars(args),'python':platform.python_version(),'tensorflow':tf.__version__,'keras':getattr(keras,'__version__','bundled'),'gpus':[str(x) for x in gpus],
                'mixed_precision_policy':keras.mixed_precision.global_policy().name,'script_sha256':sha(Path(__file__)),'cache_sha256':expected['cache_sha256'],
                'selection':'validation macro-F1 only; screen seed 42; no test access','input_view':'historical clean_text; vocabulary fit separately on each protocol training partition only',
                'proposed_model':'residual-gated hybrid: masked positional Transformer x2 + BiLSTM attention/global context with multi-kernel CNN local evidence added through a learnable residual gate'}
        save_json(out/'config.json',config); save_json(out/'verified_inputs.json',expected)
        for protocol in args.protocols:
            for model in args.models:
                for seed in args.seeds:
                    result=run_one(tf,keras,args,protocol,model,seed,cache,splits[protocol],out)
                    state['runs'].append(result); save_json(out/'STATUS.json',state)
        summary=[]
        for protocol in args.protocols:
            candidates=[x for x in state['runs'] if x['protocol']==protocol]
            for model in args.models:
                rows=[x for x in candidates if x['model']==model]
                if rows: summary.append({'protocol':protocol,'model':model,'seeds':[x['seed'] for x in rows],'accuracy_mean':float(np.mean([x['accuracy'] for x in rows])),'accuracy_std':float(np.std([x['accuracy'] for x in rows],ddof=1)) if len(rows)>1 else None,'macro_f1_mean':float(np.mean([x['macro_f1'] for x in rows])),'macro_f1_std':float(np.std([x['macro_f1'] for x in rows],ddof=1)) if len(rows)>1 else None})
        save_json(out/'validation_summary.json',summary); state['status']='completed_validation_only'
    except KeyboardInterrupt: state['status']='interrupted'; state['issues'].append('Interrupted; rerun with the same --output-dir to skip completed runs')
    except Exception as e: state['status']='failed'; state['issues'].append({'error':str(e),'traceback':traceback.format_exc()}); print(traceback.format_exc(),flush=True)
    finally:
        save_json(out/'STATUS.json',state); save_json(out/'artifact_sha256.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}); pack(out)
    return 0 if state['status']=='completed_validation_only' else 2

if __name__=='__main__': raise SystemExit(main())
