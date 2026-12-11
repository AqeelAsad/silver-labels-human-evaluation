#!/usr/bin/env python3
"""Read-only provenance checks and candidate splits. Never trains or edits source data."""
import argparse, hashlib, json, re, sys, zipfile, traceback, math
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SCHEMA='id created_at source original_text lang favorite_count retweet_count original_author hashtags user_mentions place clean_tweet compound neg neu pos sentiment'.split()
LABEL={'negative':0,'neg':0,'neutral':1,'neu':1,'positive':2,'pos':2}
NAMES=['Covid-19 Twitter Dataset (Apr-Jun 2020).csv','Covid-19 Twitter Dataset (Apr-Jun 2021).csv','Covid-19 Twitter Dataset (Aug-Sep 2020).csv']
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def th(s):return hashlib.sha256(str(s).encode()).hexdigest()
def norm(s):
    s=re.sub(r'https?://\S+|www\.\S+',' ',str(s).lower())
    return re.sub(r'\s+',' ',re.sub(r'^\s*rt\s*:?',' ',re.sub(r'@\w+',' ',s))).strip()
def parse_dates(s):
    # Scalar parsing avoids a format inferred from the first row being applied to all years.
    # Ambiguous numeric day/month strings are deliberately withheld.
    result={};amb=[]
    for x in s.dropna().unique():
        t=str(x).strip();m=re.match(r'^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})(?:\s|$)',t)
        if m and int(m[1])<=12 and int(m[2])<=12 and m[1]!=m[2]:
            result[x]=pd.NaT;amb.append(t);continue
        if re.fullmatch(r'\d+(?:\.\d+)?',t):result[x]=pd.NaT;continue
        try:result[x]=pd.to_datetime(t,utc=True,errors='raise')
        except Exception:result[x]=pd.NaT
    return pd.to_datetime(s.map(result),utc=True),amb

def period_value(value):
    """Return a period only if all valid numeric-date interpretations agree."""
    t=str(value).strip()
    m=re.fullmatch(r'(\d{1,2})[/-](\d{1,2})[/-](\d{4})',t)
    candidates=[]
    if m:
        a,b,y=map(int,m.groups())
        for month,day in [(a,b),(b,a)]:
            try:candidates.append(date(y,month,day))
            except ValueError:pass
    else:
        dt,_=parse_dates(pd.Series([t]))
        if pd.notna(dt.iloc[0]):candidates=[dt.iloc[0].date()]
    def assign(d):
        if date(2020,1,1)<=d<date(2020,8,1):return 'train'
        if date(2020,8,1)<=d<date(2021,1,1):return 'validation'
        if date(2021,1,1)<=d<date(2022,1,1):return 'test'
        return None
    periods={assign(d) for d in candidates}
    return next(iter(periods)) if len(periods)==1 and None not in periods else None

NEAR_REPORT={}
def near_edges(texts, max_checks=20000000):
    # Exact threshold join over unique token sets using shared global-order prefixes.
    # Threshold 9/10; min 5 distinct tokens. No probabilistic LSH recall claim.
    token_sets=[frozenset(re.findall(r"\w+",t.lower())) for t in texts]
    first={};sets=[];rows=[];equal=[]
    for i,t in enumerate(token_sets):
        if len(t)<5:continue
        if t in first:equal.append((first[t],i,1.0))
        else:first[t]=i;sets.append(t);rows.append(i)
    freq=Counter(w for t in sets for w in t)
    order=sorted(range(len(sets)),key=lambda i:(len(sets[i]),rows[i]))
    inverted=defaultdict(list);checks=0;edges=list(equal)
    for step,i in enumerate(order):
        t=sets[i];n=len(t);prefix=sorted(t,key=lambda w:(freq[w],w))[:n-(9*n+9)//10+1]
        candidates=set()
        for w in prefix:
            candidates.update(j for j in inverted[w] if 10*len(sets[j])>=9*n)
        for j in sorted(candidates):
            checks+=1
            if checks>max_checks:raise RuntimeError('Near-duplicate candidate limit reached; no complete-near-search claim or final split is produced.')
            inter=len(t & sets[j]);union=n+len(sets[j])-inter
            if 10*inter>=9*union:edges.append((rows[j],rows[i],inter/union))
        for w in prefix:inverted[w].append(i)
        if step%25000==0:print(f'[near] {step}/{len(order)} unique token sets; checks={checks}; edges={len(edges)}',flush=True)
    NEAR_REPORT.update({'complete_for_declared_metric':True,'threshold':0.9,'minimum_unique_tokens':5,'representation':'Unicode word-token sets on URL/mention/RT-normalized raw text; order and multiplicity ignored','candidate_checks':checks,'verified_edges':len(edges),'short_text_rows_exact_only':sum(len(t)<5 for t in token_sets),'semantic_duplicates_measured':False})
    return edges

def components(frame):
    parent=np.arange(len(frame))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=int(parent[i])
        return i
    for col in ['clean_hash','normalized_hash']:
        first={}
        for i,v in enumerate(frame[col]):
            if v in first:
                a,b=root(i),root(first[v]);parent[max(a,b)]=min(a,b)
            else:first[v]=i
    exact_count=len({root(i) for i in range(len(frame))})
    edges=near_edges(frame['_near_text'].tolist())
    for a,b,score in edges:
        x,y=root(a),root(b);parent[max(x,y)]=min(x,y)
    groups=np.array([root(i) for i in range(len(frame))])
    NEAR_REPORT['exact_component_count']=exact_count
    NEAR_REPORT['combined_component_count']=len(set(groups))
    NEAR_REPORT['largest_component_rows']=int(pd.Series(groups).value_counts().max())
    NEAR_REPORT['edge_sample']=[{'cache_row_a':a,'cache_row_b':b,'jaccard':score} for a,b,score in edges[:200]]
    NEAR_REPORT['largest_component_sample_rows']={str(g):np.flatnonzero(groups==g)[:10].tolist() for g in pd.Series(groups).value_counts().head(10).index}
    return groups
def grouped(d,col):
    if d[col].nunique()<5:raise ValueError('Fewer than five groups; cannot prepare useful split')
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(d,groups=d[col]))
    c,e=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(d.iloc[a],groups=d.iloc[a][col]))
    s=pd.Series('test',index=d.index);s.iloc[a[c]]='train';s.iloc[a[e]]='validation';return s

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);ap.add_argument('--raw-dir',type=Path,required=True)
    args=ap.parse_args();project=args.project.expanduser().resolve();rawdir=args.raw_dir.expanduser().resolve()
    cachepath=project/'results/covid_clean.parquet'
    for p in [cachepath]+[rawdir/n for n in NAMES]:
        if not p.is_file():ap.error('Missing required input: '+str(p))
    out=project/('sentiment_revision_v3_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    report={'status':'candidate_protocols_not_training_ready','issues':[], 'protocols':{},'limitations':['No model training or checkpoint replay.','Near-duplicate matching is lexical token-set Jaccard >=0.9 for at least 5 distinct tokens, plus exact equivalence; it is not semantic similarity. Review transitive groups before training.','Stored-score agreement does not identify the generating software/version or prove independent human annotation.','Author-disjoint protocol is a separate diagnostic; text overlap is measured, not automatically removed.','Human-annotated evaluation and source documentation remain required.']}
    def save(n,v):(out/n).write_text(json.dumps(v,indent=2,default=str),encoding='utf-8')
    try:
        print('[1/5] Reading and fingerprinting exact inputs',flush=True)
        frames=[];profiles=[];fingerprints={str(cachepath):digest(cachepath)}
        for name in NAMES:
            p=rawdir/name;d=pd.read_csv(p,dtype=str,keep_default_na=False)
            if 'sentiment' not in d and len(d.columns)==17:d=pd.read_csv(p,header=None,names=SCHEMA,dtype=str,keep_default_na=False)
            required={'original_text','sentiment','compound','created_at','original_author'}
            if not required.issubset(d):raise ValueError(f'{name}: missing {required-set(d.columns)}')
            d['source_file']=name;d['raw_row']=np.arange(len(d));d['label']=d.sentiment.str.strip().str.lower().map(LABEL)
            d['date'],amb=parse_dates(d.created_at.replace('',pd.NA));periods={v:period_value(v) for v in d.created_at.unique()};d['period']=d.created_at.map(periods);c=pd.to_numeric(d.compound,errors='coerce')
            valid=np.isfinite(c)&d.label.notna();pred=np.where(c>0,2,np.where(c<0,0,1))
            profile={'file':name,'rows':len(d),'date_min':str(d.date.min()),'date_max':str(d.date.max()),'year_counts':d.date.dt.year.value_counts().to_dict(),'invalid_dates':int(d.date.isna().sum()),'ambiguous_date_strings':amb[:30],'invalid_date_examples':d.loc[d.date.isna(),'created_at'].value_counts().head(15).to_dict(),'period_counts':d.period.value_counts(dropna=False).to_dict(),'period_recovered_without_exact_date':int((d.period.notna()&d.date.isna()).sum()),'invalid_labels':int(d.label.isna().sum()),'invalid_scores':int((~np.isfinite(c)).sum()),'score_sign_n':int(valid.sum()),'score_sign_mismatches':int((pred[valid]!=d.loc[valid,'label']).sum())}
            # Optional diagnostic on the dataset creator's supplied cleaned text, not our cache cleaning.
            try:
                from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
                analyzer=SentimentIntensityAnalyzer();idx=d.index[valid];idx=np.random.default_rng(42).choice(idx,min(1000,len(idx)),replace=False)
                checks={}
                for col in ['original_text','clean_tweet']:
                    if col not in d:continue
                    vals=np.array([analyzer.polarity_scores(str(t))['compound'] for t in d.loc[idx,col]])
                    delta=np.abs(vals-c.loc[idx].to_numpy(float));checks[col]={'n':len(idx),'score_equal_at_1e-6':int((delta<=1e-6).sum()),'mean_absolute_score_difference':float(delta.mean()),'sign_label_agreement':float((np.where(vals>0,2,np.where(vals<0,0,1))==d.loc[idx,'label'].to_numpy()).mean())}
                profile['vader_source_text_sample']=checks
            except ImportError:profile['vader_source_text_sample']='skipped: vaderSentiment unavailable'
            profiles.append(profile);frames.append(d);fingerprints[str(p)]=digest(p)
        raw=pd.concat(frames,ignore_index=True);save('raw_profiles.json',profiles);save('input_sha256.json',fingerprints)
        print('[2/5] Linking raw evidence to historical cache',flush=True)
        cache=pd.read_parquet(cachepath).reset_index(drop=True)
        if not {'text','clean_text','label'}.issubset(cache):raise ValueError('Cache requires text, clean_text, label')
        if not cache.label.isin([0,1,2]).all():raise ValueError('Invalid cache labels')
        d=pd.DataFrame({'cache_row':np.arange(len(cache)),'label':cache.label.astype(int),'text_hash':cache.text.fillna('').map(th),'clean_hash':cache.clean_text.fillna('').map(th),'normalized_hash':cache.text.fillna('').map(norm).map(th)})
        linkage={}
        for col in ['label','original_author','date','source_file','period']:
            source=raw[['original_text',col]].copy();source=source[source.original_text.ne('')].dropna()
            if col=='original_author':source=source[source[col].str.strip().ne('')]
            source=source.drop_duplicates();counts=source.groupby('original_text')[col].nunique();unique=source[source.original_text.isin(counts[counts==1].index)].drop_duplicates('original_text').set_index('original_text')[col]
            mapped=cache.text.map(unique);linkage[col]={'mapped_rows':int(mapped.notna().sum()),'ambiguous_raw_texts':int((counts>1).sum())}
            if col=='label':
                bad=mapped.notna()&mapped.ne(cache.label);linkage[col]['mismatched_labels']=int(bad.sum());d['raw_label_match']=mapped.eq(cache.label)&mapped.notna()
            elif col=='original_author':d['author_hash']=mapped.map(lambda x:th(x) if pd.notna(x) else pd.NA)
            else:d[col]=mapped
        d['date']=pd.to_datetime(d.date,utc=True)
        save('raw_cache_linkage.json',linkage)
        print('[3/5] Forming exact-equivalence groups and quarantine',flush=True)
        d['_near_text']=cache.text.fillna('').map(norm)
        d['text_group']=components(d)
        d=d.drop(columns=['_near_text'])
        save('near_duplicate_report.json',NEAR_REPORT)
        conflicts=d.groupby('text_group').label.nunique();badgroups=set(conflicts[conflicts>1].index)
        reasons=pd.Series('',index=d.index)
        for mask,reason in [(~d.raw_label_match,'raw_label_missing_or_mismatch;'),(cache.clean_text.fillna('').str.strip().eq(''),'empty_clean_text;'),(d.text_group.isin(badgroups),'conflicting_group_labels;')]:reasons.loc[mask]+=reason
        d['exclusion_reason']=reasons;eligible=d.loc[reasons.eq('')].copy()
        d.to_csv(out/'metadata_manifest.csv.gz',index=False)
        report['rows']=len(d);report['eligible_rows']=len(eligible);report['exclusion_reasons']=reasons[reasons.ne('')].value_counts().to_dict()
        def emit(name,x,s,required_group=None,temporal=False):
            x=x.copy();x['split']=s;summary={'counts':{},'overlap':{},'status':'candidate_passed_checks'}
            for split in ['train','validation','test']:
                part=x[x.split==split]
                summary['counts'][split]={'rows':len(part),'classes':part.label.value_counts().to_dict(),'date_min':str(part.date.min()),'date_max':str(part.date.max()),'exact_date_missing':int(part.date.isna().sum())}
                if len(part)==0 or set(part.label.unique())!={0,1,2}:raise ValueError(name+': empty partition or missing class')
            for a,b in [('train','validation'),('train','test'),('validation','test')]:
                vals={}
                for c in ['text_group','author_hash']:
                    left=set(x.loc[x.split==a,c].dropna());right=x.loc[x.split==b,c]
                    vals[c]=int(right.notna().mul(right.isin(left)).sum())
                summary['overlap'][a+'_to_'+b]=vals
                if required_group and vals[required_group]:raise AssertionError(name+': required group overlap')
            if temporal:
                assert (x['period']==x['split']).all()
                for part,lo,hi in [('train','2020-01-01','2020-08-01'),('validation','2020-08-01','2021-01-01'),('test','2021-01-01','2022-01-01')]:
                    known=x.loc[x.split.eq(part),'date'].dropna()
                    assert ((known>=pd.Timestamp(lo,tz='UTC'))&(known<pd.Timestamp(hi,tz='UTC'))).all()
            x[['cache_row','label','text_hash','clean_hash','text_group','split']].to_csv(out/(name+'.csv.gz'),index=False)
            report['protocols'][name]=summary
        print('[4/5] Preparing three distinct candidate protocols',flush=True)
        for name in ['text_group_disjoint','author_disjoint','temporal_group_disjoint']:
            try:
                if name=='text_group_disjoint':emit(name,eligible,grouped(eligible,'text_group'),'text_group')
                elif name=='author_disjoint':
                    x=eligible.dropna(subset=['author_hash']);report['author_missing_excluded']=len(eligible)-len(x);emit(name,x,grouped(x,'author_hash'),'author_hash')
                else:
                    x=eligible.dropna(subset=['period']).copy();report['temporal_missing_period_excluded']=len(eligible)-len(x)
                    report['temporal_rows_recovered_without_exact_date']=int(x.date.isna().sum())
                    # Fixed before training: earlier 2020 train, later 2020 validation, 2021 test.
                    # Period derives from valid interpretations of source dates, not filename.
                    crossing=x.groupby('text_group').period.nunique();bad=set(crossing[crossing>1].index)
                    # Quarantine all cross-period groups, retaining original timestamps.
                    report['temporal_cross_period_group_rows_excluded']=int(x.text_group.isin(bad).sum());x=x[~x.text_group.isin(bad)]
                    emit(name,x,x.period,'text_group',True)
            except Exception as e:report['issues'].append({'protocol':name,'error':str(e)})
        report['date_parsing_note']='Exact dates remain missing where day/month is ambiguous. Period is recovered only when all valid interpretations fall in the same predefined period. No daily date is fabricated.'
        report['split_note']='GroupShuffleSplit seed 42; approximate 64/16/20 rows, not guaranteed class stratification. No seed search based on model performance.'
    except Exception as e:report['issues'].append({'fatal':str(e),'traceback':traceback.format_exc()})
    print('[5/5] Writing review bundle',flush=True);save('REPORT.json',report)
    save('code_sha256.json',{Path(__file__).name:digest(Path(__file__))})
    save('output_sha256.json',{p.name:digest(p) for p in out.iterdir() if p.is_file()})
    archive=Path(str(out)+'.zip')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.is_file():z.write(p,p.name)
    print('UPLOAD THIS ZIP:',archive,flush=True)
    print('Candidate splits only. Review REPORT.json before training. Original inputs unchanged.')
    return 0 if not report['issues'] else 2
if __name__=='__main__':sys.exit(main())
