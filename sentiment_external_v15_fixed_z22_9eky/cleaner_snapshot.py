#!/usr/bin/env python
# STAGE 1: clean text ONLY. No TensorFlow, no CUDA -> no segfault.
import re, glob
import pandas as pd
from pathlib import Path
OUT=Path("./results"); OUT.mkdir(exist_ok=True)
try:
    from nltk.corpus import stopwords as _sw; STOP=set(_sw.words("english"))
except Exception:
    STOP={"the","is","a","an","and","to","of","in","on","for","with","at","by"}
NEG={"not","no","nor","never","none","cannot","cant","dont","doesnt","didnt","wont",
     "wouldnt","shouldnt","couldnt","isnt","arent","wasnt","werent","aint","hasnt","havent","hadnt"}
STOP=STOP-NEG
URL=re.compile(r"http\S+|www\S+");MEN=re.compile(r"@\w+");HASH=re.compile(r"#")
NON=re.compile(r"[^a-zA-Z\s]");WS=re.compile(r"\s+")
def simple_lemma(w):
    w=str(w)
    for suf in ("ing","edly","ed","ly","es","s"):
        if len(w)>len(suf)+2 and w.endswith(suf): return w[:-len(suf)]
    return w
def clean_tweet(t):
    if not isinstance(t,str): return ""
    t=t.lower();t=URL.sub(" ",t);t=MEN.sub(" ",t);t=HASH.sub(" ",t)
    t=t.replace("n't"," not ");t=NON.sub(" ",t);t=WS.sub(" ",t).strip()
    out=[]
    for tok in t.split():
        if tok in STOP: continue
        if len(tok)<3 and tok not in NEG: continue
        out.append(simple_lemma(tok))
    return " ".join(out)

COVID_COLS=['id','created_at','source','original_text','lang','favorite_count','retweet_count',
 'original_author','hashtags','user_mentions','place','clean_tweet','compound','neg','neu','pos','sentiment']
def _read_covid(p):
    d=pd.read_csv(p)
    if "sentiment" not in d.columns and d.shape[1]==len(COVID_COLS):
        d=pd.read_csv(p,header=None,names=COVID_COLS)
    tc=next((c for c in ["original_text","text","tweet","clean_tweet"] if c in d.columns),None)
    m={"neg":0,"negative":0,"neu":1,"neutral":1,"pos":2,"positive":2}
    return pd.DataFrame({"text":d[tc].astype(str),"label":d["sentiment"].astype(str).str.strip().str.lower().map(m)})

def clean_file_set(globpat_excludes, name):
    pass

def main():
    # main COVID corpus
    ex=("covidsenti","sentiment140","1600000","noemoticon")
    paths=sorted(p for p in glob.glob("*.csv")
                 if ("covid" in p.lower() or "twitter" in p.lower())
                 and not any(e in p.lower() for e in ex))
    fr=[ _read_covid(p) for p in paths ]
    df=pd.concat(fr,ignore_index=True).dropna(subset=["text","label"])
    df["label"]=df["label"].astype(int); df=df[df["label"].isin([0,1,2])]
    df=df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"[covid] {len(df):,} rows; cleaning...")
    arr=df["text"].tolist(); cleaned=[]
    for i in range(0,len(arr),20000):
        cleaned.extend([clean_tweet(x) for x in arr[i:i+20000]])
        print(f"  {min(i+20000,len(arr)):,}/{len(arr):,}")
    df["clean_text"]=cleaned
    df=df[df["clean_text"].str.len()>0].reset_index(drop=True)
    df.to_parquet(OUT/"covid_clean.parquet")
    print(f"[covid] saved {len(df):,} -> results/covid_clean.parquet")

    # COVIDSenti
    cs=sorted(p for p in glob.glob("*.csv") if "covidsenti" in p.lower())
    if cs:
        m={"neg":0,"neu":1,"pos":2,"negative":0,"neutral":1,"positive":2,"0":0,"1":1,"2":2}
        fr=[]
        for p in cs:
            d=pd.read_csv(p)
            tc=next((c for c in ["tweet","text","Tweet","content"] if c in d.columns),d.columns[0])
            lc=next((c for c in ["label","sentiment","Label","class"] if c in d.columns),d.columns[-1])
            fr.append(pd.DataFrame({"text":d[tc].astype(str),"label":d[lc].astype(str).str.strip().str.lower().map(m)}))
        o=pd.concat(fr,ignore_index=True).dropna(subset=["label"]); o["label"]=o["label"].astype(int)
        o=o[o["label"].isin([0,1,2])].reset_index(drop=True)
        o["clean_text"]=[clean_tweet(x) for x in o["text"].tolist()]
        o=o[o["clean_text"].str.len()>0].reset_index(drop=True)
        o.to_parquet(OUT/"covidsenti_clean.parquet"); print(f"[covidsenti] saved {len(o):,}")

    # Sentiment140
    s1=[p for p in glob.glob("*.csv") if any(k in p.lower() for k in ("1600000","noemoticon","sentiment140"))]
    if s1:
        d=pd.read_csv(s1[0],encoding="latin-1",header=None,names=["polarity","id","date","query","user","text"])
        o=pd.DataFrame({"text":d["text"].astype(str),"label":d["polarity"].map({0:0,4:2})}).dropna(subset=["label"])
        o["label"]=o["label"].astype(int)
        arr=o["text"].tolist(); cl=[]
        for i in range(0,len(arr),20000):
            cl.extend([clean_tweet(x) for x in arr[i:i+20000]])
        o["clean_text"]=cl; o=o[o["clean_text"].str.len()>0].reset_index(drop=True)
        o.to_parquet(OUT/"sentiment140_clean.parquet"); print(f"[sentiment140] saved {len(o):,}")
    print("==== STAGE 1 DONE: all cleaned text cached to results/*.parquet ====")

if __name__=="__main__":
    main()
