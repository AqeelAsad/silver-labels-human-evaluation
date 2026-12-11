"""Offline checks. Run: python test_checks.py"""
import itertools, random
from datetime import date
import pandas as pd
from prepare_revision_v3 import period_value, parse_dates, near_edges
assert period_value('5/1/2021')=='test'
assert period_value('6/12/2021')=='test'
assert period_value('5/9/2020') is None
assert period_value('13/5/2020')=='train'
assert period_value('2020-09-01')=='validation'
assert period_value('2/30/2021') is None
assert period_value('') is None
assert period_value('2022-01-01') is None
p,a=parse_dates(pd.Series(['5/1/2021','2021-05-13T12:00:00Z','2020-09-01']))
assert p.notna().sum()==2 and len(a)==1
rng=random.Random(42);sets=[]
for _ in range(70):
 base=set(rng.sample([f'token{k}' for k in range(80)],rng.randrange(5,30)))
 sets.extend([base,base|{f'new{rng.randrange(10)}'},set(base)])
texts=[' '.join(sorted(s)) for s in sets]
actual=near_edges(texts)
def groups(edges):
 parent=list(range(len(sets)))
 def root(a):
  while parent[a]!=a:a=parent[a]
  return a
 for i,j,*_ in edges:
  a,b=root(i),root(j);parent[max(a,b)]=min(a,b)
 return [root(i) for i in range(len(sets))]
expected=[(i,j) for i,j in itertools.combinations(range(len(sets)),2) if 10*len(sets[i]&sets[j])>=9*len(sets[i]|sets[j])]
assert groups(actual)==groups(expected),'Prefix join components differ from exhaustive all-pairs oracle'
try:near_edges(texts,max_checks=0)
except RuntimeError:pass
else:raise AssertionError('Candidate cap did not fail closed')
print('PASS: date recovery, ambiguity, invalid dates, exhaustive Jaccard oracle and fail-closed limit.')
