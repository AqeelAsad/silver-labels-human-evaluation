#!/usr/bin/env python3
"""Validate independent annotation sheets and compute agreement/adjudication inputs."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

VALID=("negative","neutral","positive")

def norm(x): return str(x).strip().lower()
def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def fleiss_kappa(matrix):
    n=matrix.sum(axis=1)[0]
    p=matrix.sum(axis=0)/matrix.sum()
    P=((matrix**2).sum(axis=1)-n)/(n*(n-1))
    pbar=P.mean(); pe=(p**2).sum()
    return float((pbar-pe)/(1-pe)) if pe<1 else float("nan")
def alpha_nominal(matrix):
    # Krippendorff alpha for complete nominal three-rater annotations.
    n_items,n_raters=matrix.shape
    cats=list(VALID); index={c:i for i,c in enumerate(cats)}
    counts=np.zeros((n_items,len(cats)),dtype=float)
    for i,row in enumerate(matrix):
        for x in row: counts[i,index[x]]+=1
    Do=((counts.sum(1)**2-(counts**2).sum(1)).sum())/(n_items*n_raters*(n_raters-1))
    totals=counts.sum(0); N=totals.sum()
    De=(N*N-(totals**2).sum())/(N*(N-1))
    return float(1-Do/De) if De else float("nan")
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--package",type=Path,required=True)
    ap.add_argument("--a",type=Path,required=True); ap.add_argument("--b",type=Path,required=True); ap.add_argument("--c",type=Path,required=True)
    ap.add_argument("--adjudication",type=Path)
    args=ap.parse_args(); package=args.package
    sealed=pd.read_csv(package/"sealed_reference_labels.csv")
    ids=set(sealed.annotation_id)
    frames=[]
    for path,name in ((args.a,"a"),(args.b,"b"),(args.c,"c")):
        d=pd.read_csv(path,dtype=str).fillna("")
        if set(d.annotation_id)!=ids or not d.annotation_id.is_unique: raise ValueError(f"{name}: IDs mismatch")
        d["label"]=d.sentiment_label.map(norm)
        if not d.label.isin(VALID).all(): raise ValueError(f"{name}: labels must be {VALID}")
        frames.append(d[["annotation_id","label","unclear","notes"]].rename(columns={"label":name,"unclear":f"unclear_{name}","notes":f"notes_{name}"}))
    merged=sealed.merge(frames[0],on="annotation_id").merge(frames[1],on="annotation_id").merge(frames[2],on="annotation_id")
    ann=merged[["a","b","c"]].to_numpy()
    counts=np.array([[sum(row==c) for c in VALID] for row in ann])
    majority=[]
    for row in ann:
        vals,cts=np.unique(row,return_counts=True); majority.append(vals[cts.argmax()] if cts.max()>=2 else "")
    merged["majority_label"]=majority
    merged["needs_adjudication"]=(merged.majority_label.eq("") | merged[["unclear_a","unclear_b","unclear_c"]].apply(lambda x:any(str(v).strip()=="1" for v in x),axis=1))
    pairwise={f"{x}_{y}":float(cohen_kappa_score(merged[x],merged[y],labels=list(VALID))) for x,y in (("a","b"),("a","c"),("b","c"))}
    report={"status":"agreement_scored_before_adjudication","n":int(len(merged)),"complete_three_way_agreement":float(np.mean((counts==3).any(axis=1))),"fleiss_kappa":fleiss_kappa(counts),"krippendorff_alpha_nominal":alpha_nominal(ann),"pairwise_cohen_kappa":pairwise,"needs_adjudication":int(merged.needs_adjudication.sum()),"annotation_file_sha256":{k:sha(v) for k,v in {"a":args.a,"b":args.b,"c":args.c}.items()}}
    if args.adjudication:
        adj=pd.read_csv(args.adjudication,dtype=str).fillna("")
        needed=set(merged.loc[merged.needs_adjudication,"annotation_id"])
        if set(adj.annotation_id)!=needed: raise ValueError("Adjudication IDs mismatch")
        adj["adjudicated_label"]=adj.adjudicated_label.map(norm)
        if not adj.adjudicated_label.isin(VALID).all(): raise ValueError("Invalid adjudicated labels")
        merged=merged.merge(adj[["annotation_id","adjudicated_label"]],on="annotation_id",how="left")
        merged["human_gold_label"]=merged.adjudicated_label.where(merged.needs_adjudication,merged.majority_label)
        cm=confusion_matrix(merged.human_gold_label,merged.stored_label,labels=list(VALID)).tolist()
        report.update({"status":"completed_human_gold_labels","source_vs_human_confusion":cm,"adjudication_sha256":sha(args.adjudication)})
    else:
        adjudication=merged[merged.needs_adjudication][["annotation_id","raw_tweet","a","b","c","unclear_a","unclear_b","unclear_c","notes_a","notes_b","notes_c"]].copy()
        adjudication["adjudicated_label"]=""; adjudication["adjudication_rationale"]=""
        adjudication.to_csv(package/"adjudication_required.csv",index=False,encoding="utf-8")
    merged.to_csv(package/"audit_scored_rows.csv",index=False,encoding="utf-8")
    (package/"agreement_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
