
import sys, json, gzip, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

root, protocol, model_name, length, seed, output = sys.argv[1:]
root, length, seed = Path(root), int(length), int(seed)
folder = root / "sentiment_accuracy_v8_20261103_171239" / f"transformer_len{length}"
run = folder / protocol / f"{model_name}_seed{seed}"
source = root / "sentiment_accuracy_v8/train_neural.py"
spec = importlib.util.spec_from_file_location("training", source)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

cfg = json.loads((folder / "config.json").read_text())
a = cfg["arguments"]
meta = json.loads((run / "result.json").read_text())
assert m.sha(source) == cfg["script_sha256"], "Source changed"
assert m.sha(run / "best.weights.h5") == meta["checkpoint_sha256"]
assert m.sha(run / "vocab.json.gz") == meta["vocab_sha256"]

expected = json.loads((folder / "verified_inputs.json").read_text())
split_name = protocol + ".csv.gz"
split_path = Path(a["splits_dir"]) / split_name
assert m.sha(split_path) == expected["split_files"][split_name]
cache_path = root / "results/covid_clean.parquet"
assert m.sha(cache_path) == expected["cache_sha256"]

cache = pd.read_parquet(cache_path).reset_index(drop=True)
split = pd.read_csv(split_path)
rows = split.loc[split.split.eq("test"), "cache_row"].to_numpy(int)
assert len(rows) > 0 and len(np.unique(rows)) == len(rows)

with gzip.open(run / "vocab.json.gz", "rt", encoding="utf-8") as f:
    vocab = json.load(f)
assert len(vocab)+2 == meta["vocab_size"]

tf, keras, _ = m.import_tf(True, False)
keras.backend.clear_session()
keras.mixed_precision.set_global_policy("float32")
keras.utils.set_random_seed(seed)
model = m.model_factory(
    tf, keras, model_name, len(vocab)+2, length,
    a["embed_dim"], a["heads"], a["ff_dim"],
    a["lstm_units"], a["dropout"]
)
assert model.count_params() == meta["parameters"]
model.load_weights(run / "best.weights.h5")
x = m.encode(
    cache.clean_text.fillna("").iloc[rows].astype(str).tolist(),
    vocab, length
)
p = model.predict(x, batch_size=a["predict_batch"], verbose=1)
assert p.shape == (len(rows), 3) and np.isfinite(p).all()
assert (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-4)
np.savez_compressed(output, cache_row=rows, probabilities=p)
print("TEST PREDICTIONS SAVED:", output, flush=True)
