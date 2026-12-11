
import sys, json, gzip, hashlib, importlib.util
from pathlib import Path
import numpy as np

out, index = Path(sys.argv[1]), int(sys.argv[2])
job = json.loads((out/"jobs.json").read_text())[index]
run = Path(job["run"])
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""): h.update(b)
    return h.hexdigest()
for name,key in [("best.weights.h5","checkpoint_sha256"),
                 ("vocab.json.gz","vocab_sha256")]:
    if sha(run/name)!=job[key]: raise RuntimeError("Artifact changed: "+name)
source=out/"train_neural_snapshot.py"
spec=importlib.util.spec_from_file_location("training",source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with gzip.open(run/"vocab.json.gz","rt",encoding="utf-8") as f:
    vocab=json.load(f)
if len(vocab)+2!=job["vocab_size"]: raise RuntimeError("Vocabulary mismatch")
tf,keras,_=m.import_tf(True,False)
keras.backend.clear_session()
keras.mixed_precision.set_global_policy("float32")
keras.utils.set_random_seed(job["seed"])
a=job["arguments"]
model=m.model_factory(
    tf,keras,job["model_name"],len(vocab)+2,job["length"],
    a["embed_dim"],a["heads"],a["ff_dim"],a["lstm_units"],a["dropout"]
)
if model.count_params()!=job["parameters"]:
    raise RuntimeError("Parameter count mismatch")
model.load_weights(run/"best.weights.h5")
prep=json.loads((out/"data_preparation.json").read_text())
for dataset in ("COVIDSenti","TweetEval_test"):
    inp=out/(dataset+"_inputs.json.gz")
    if sha(inp)!=prep[dataset]["inputs_sha256"]:
        raise RuntimeError("Prepared inputs changed")
    with gzip.open(inp,"rt",encoding="utf-8") as f: texts=json.load(f)
    x=m.encode(texts,vocab,job["length"])
    print("PREDICT:",dataset,job["protocol"],job["source"],
          "seed",job["seed"],flush=True)

    # Resume a completed dataset only after verifying its rows/probabilities.
    target=out/"predictions"/job["protocol"]/dataset
    target.mkdir(parents=True,exist_ok=True)
    saved=target/(job["source"]+"_seed"+str(job["seed"])+".npz")
    expected_rows=np.load(
        out/(dataset+"_rows.npz"),allow_pickle=False
    )["row_id"]
    if saved.exists():
        with np.load(saved,allow_pickle=False) as prior:
            q=prior["probabilities"]
            if not np.array_equal(prior["row_id"],expected_rows):
                raise RuntimeError("Resume row mismatch")
            if q.shape!=(len(texts),3) or not np.isfinite(q).all():
                raise RuntimeError("Invalid resume probabilities")
            if (q<0).any() or not np.allclose(q.sum(1),1,atol=1e-4):
                raise RuntimeError("Invalid resume probability sums")
        print("REUSED:",saved,flush=True)
        continue

    active=x!=0
    # Right-padding must never turn from False back to True.
    if np.any(active[:,1:] & ~active[:,:-1]):
        raise RuntimeError("Non-right-padded inputs detected")
    empty=~active.any(axis=1)
    metadata=np.load(out/(dataset+"_rows.npz"),allow_pickle=False)
    if not np.array_equal(empty,metadata["empty_clean_text"]):
        raise RuntimeError("Empty-input flags do not match encoding")

    p=np.empty((len(texts),3),dtype=np.float32)
    if (~empty).any():
        p[~empty]=model.predict(
            x[~empty],batch_size=a["predict_batch"],verbose=1
        )

    if empty.any():
        print("EMPTY INPUTS:",int(empty.sum()),
              "| native LSTM fallback; same weights",flush=True)
        fallback=m.model_factory(
            tf,keras,job["model_name"],len(vocab)+2,job["length"],
            a["embed_dim"],a["heads"],a["ff_dim"],
            a["lstm_units"],a["dropout"]
        )
        changed=[]
        for layer in fallback.layers:
            if isinstance(layer,keras.layers.Bidirectional):
                for direction in (layer.forward_layer,layer.backward_layer):
                    if not hasattr(direction,"use_cudnn"):
                        raise RuntimeError("LSTM fallback API unavailable")
                    direction.use_cudnn=False
                    changed.append(direction.name)
            elif isinstance(layer,keras.layers.LSTM):
                layer.use_cudnn=False
                changed.append(layer.name)

        if job["model_name"]=="residual_hybrid" and len(changed)!=2:
            raise RuntimeError("Expected both BiLSTM directions")
        fallback.load_weights(run/"best.weights.h5")
        if fallback.count_params()!=model.count_params():
            raise RuntimeError("Fallback parameter mismatch")
        for original,other in zip(model.get_weights(),fallback.get_weights()):
            if not np.array_equal(original,other):
                raise RuntimeError("Fallback weights differ")

        # Direct eager call avoids reusing any cuDNN predict trace.
        empty_p=fallback(x[empty],training=False).numpy()
        if not np.isfinite(empty_p).all():
            raise RuntimeError("Nonfinite empty-input predictions")
        p[empty]=empty_p
        diagnostic={
            "dataset":dataset,"source":job["source"],
            "protocol":job["protocol"],"seed":job["seed"],
            "empty_rows":expected_rows[empty].tolist(),
            "native_lstm_layers":changed,
            "weights_identical":True,
            "policy":"No deletion, no synthetic tokens, no retraining"
        }
        diagnostic_path=target/(
            job["source"]+"_seed"+str(job["seed"])+"_empty_input.json"
        )
        diagnostic_path.write_text(json.dumps(diagnostic,indent=2))
        del fallback

    if p.shape!=(len(texts),3) or not np.isfinite(p).all():
        raise RuntimeError("Invalid probabilities")
    if (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-4):
        raise RuntimeError("Probability normalization failed")
    target=out/"predictions"/job["protocol"]/dataset
    target.mkdir(parents=True,exist_ok=True)
    path=target/(job["source"]+"_seed"+str(job["seed"])+".npz")
    rows=np.load(out/(dataset+"_rows.npz"),allow_pickle=False)["row_id"]
    np.savez_compressed(path,row_id=rows,probabilities=p.astype(np.float32))
    print("SAVED:",path,flush=True)
