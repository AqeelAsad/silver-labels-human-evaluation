#!/usr/bin/env python3
"""Create a sealed, blinded, stratified human-label audit package."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

LABELS={0:"negative",1:"neutral",2:"positive"}
PERIOD_ORDER=("train","validation","test")

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache",required=True,type=Path)
    ap.add_argument("--metadata",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--per-cell",type=int,default=240)
    ap.add_argument("--seed",type=int,default=20261124)
    args=ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"Refusing to overwrite nonempty output directory: {args.out}")
    args.out.mkdir(parents=True,exist_ok=True)
    cache=pd.read_parquet(args.cache).reset_index(drop=True)
    required={"text","label"}
    if not required.issubset(cache.columns): raise ValueError(f"Cache needs {required}")
    meta=pd.read_csv(args.metadata)
    required={"cache_row","period","exclusion_reason"}
    if not required.issubset(meta.columns): raise ValueError(f"Metadata needs {required}")
    meta=meta[["cache_row","period","exclusion_reason"]].copy()
    if not meta.cache_row.is_unique: raise ValueError("metadata cache_row must be unique")
    base=meta[meta.exclusion_reason.isna()].merge(
        cache[["text","label"]],left_on="cache_row",right_index=True,validate="one_to_one")
    base=base[base.period.isin(PERIOD_ORDER) & base.label.isin(LABELS)].copy()
    rng=np.random.default_rng(args.seed)
    chosen=[]
    quotas=[]
    for period in PERIOD_ORDER:
        for label,label_name in LABELS.items():
            pool=base[(base.period==period)&(base.label==label)]
            if len(pool)<args.per_cell:
                raise ValueError(f"Insufficient {period}/{label_name} rows: {len(pool)}")
            take=pool.iloc[rng.permutation(len(pool))[:args.per_cell]].copy()
            chosen.append(take)
            quotas.append({"period":period,"stored_label":label_name,"available":int(len(pool)),"sampled":args.per_cell})
    sample=pd.concat(chosen,ignore_index=True)
    sample["annotation_id"]=[f"H{n:05d}" for n in range(1,len(sample)+1)]
    sample=sample[["annotation_id","cache_row","period","text","label"]]
    sample.rename(columns={"text":"raw_tweet","label":"stored_label"},inplace=True)
    sample["stored_label"]=sample.stored_label.map(LABELS)
    sealed=sample.copy()
    sealed.to_csv(args.out/"sealed_reference_labels.csv",index=False,encoding="utf-8")
    public=sample[["annotation_id","raw_tweet"]].copy()
    for name,offset in (("A",11),("B",23),("C",37)):
        out=public.sample(frac=1,random_state=args.seed+offset).reset_index(drop=True)
        out["sentiment_label"]=""
        out["unclear"]=""
        out["notes"]=""
        out.to_csv(args.out/f"annotator_{name}.csv",index=False,encoding="utf-8")
    manifest={
        "status":"package_created_not_annotated",
        "seed":args.seed,"per_cell":args.per_cell,"total_rows":int(len(sample)),
        "strata":quotas,"cache_sha256":sha(args.cache),"metadata_sha256":sha(args.metadata),
        "selection":"equal random sample within eligible period x stored-label cells",
        "annotation_blinding":"annotators receive raw tweet and annotation_id only",
        "withholding_requirement":"exclude every cache_row in sealed_reference_labels.csv from all future training, validation selection, and test-selection procedures"
    }
    write_json(args.out/"audit_manifest.json",manifest)
    print(json.dumps(manifest,indent=2))

if __name__=="__main__": main()
