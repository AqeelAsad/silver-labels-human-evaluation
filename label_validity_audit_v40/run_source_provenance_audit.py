#!/usr/bin/env python3
"""Audit whether stored labels are reproducible from stored sentiment scores.

This does not establish the dataset creator's intent or human validity. It records
the strongest reproducible evidence available from the original CSV schema.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

LABELS={"neg":0,"negative":0,"neu":1,"neutral":1,"pos":2,"positive":2}
EXPECTED=["id","created_at","source","original_text","lang","favorite_count","retweet_count","original_author","hashtags","user_mentions","place","clean_tweet","compound","neg","neu","pos","sentiment"]

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def to_label(score,threshold): return np.where(score>threshold,2,np.where(score<-threshold,0,1)).astype(int)
def metrics(y,p):
    return {"agreement":float(np.mean(y==p)),"confusion_rows_stored_columns_score_rule":confusion_matrix(y,p,labels=[0,1,2]).tolist()}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data-dir",type=Path,required=True); ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    paths=[]
    for p in sorted(args.data_dir.glob("*.csv")):
        q=p.name.lower()
        if ("covid" in q or "twitter" in q) and not any(x in q for x in ("covidsenti","sentiment140","1600000","noemoticon")): paths.append(p)
    if len(paths)!=3: raise ValueError(f"Expected exactly three main-corpus CSVs, found {len(paths)}: {paths}")
    frames=[]; profile=[]
    for p in paths:
        d=pd.read_csv(p); inferred=False
        if "sentiment" not in d.columns and len(d.columns)==len(EXPECTED): d=pd.read_csv(p,header=None,names=EXPECTED); inferred=True
        need={"sentiment","compound","original_text","clean_tweet","neg","neu","pos"}
        if missing:=need-set(d.columns): raise ValueError(f"{p.name}: missing {missing}")
        labels=d.sentiment.astype(str).str.strip().str.lower().map(LABELS)
        v=d.loc[labels.notna() & d.compound.notna()].copy(); y=labels.loc[v.index].astype(int).to_numpy(); score=v.compound.astype(float).to_numpy()
        tests={str(t):metrics(y,to_label(score,t)) for t in (0.0,0.05,0.1)}
        profile.append({"file":p.name,"sha256":sha(p),"rows":int(len(d)),"header_inferred":inferred,"columns":list(d.columns),"stored_score_rule_tests":tests})
        frames.append(pd.DataFrame({"stored_label":y,"compound":score}))
    all_rows=pd.concat(frames,ignore_index=True)
    result={"status":"stored_score_provenance_audit_complete","files":profile,"all_rows":int(len(all_rows)),"all_row_score_rule_tests":{str(t):metrics(all_rows.stored_label.to_numpy(),to_label(all_rows.compound.to_numpy(),t)) for t in (0.0,0.05,0.1)},"interpretation":["The fields compound, neg, neu, and pos are compatible with VADER-style output but do not alone prove the generating package or version.","Recovery of stored labels from compound thresholds demonstrates label derivation from stored scores; it does not demonstrate independent human sentiment validity.","Any final manuscript must distinguish source-label provenance from human-ground-truth validity."],"next_required":"Complete the blinded human-label audit before reporting model performance as human-sentiment accuracy."}
    (args.out/"source_provenance_audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
