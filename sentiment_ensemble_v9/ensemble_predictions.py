#!/usr/bin/env python3
import argparse, json, zipfile, tempfile, shutil
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

LABELS=[0,1,2]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--report',required=True,help='transformer_len128_report.zip')
    ap.add_argument('--output',required=True)
    args=ap.parse_args(); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='ensemble_v9_'))
    try:
      with zipfile.ZipFile(args.report) as z: z.extractall(tmp)
      summary=[]
      for protocol in ('text_group_disjoint','temporal_group_disjoint'):
        files=sorted((tmp/protocol).glob('transformer_seed*/validation_predictions.npz'))
        if len(files)!=3: raise RuntimeError(f'{protocol}: expected 3 Transformer seed files, found {len(files)}')
        arrays=[np.load(f) for f in files]
        y=np.asarray(arrays[0]['y_true']).astype(int)
        probs=np.mean([np.asarray(a['probabilities']) for a in arrays],axis=0)
        if not all(np.array_equal(y,np.asarray(a['y_true']).astype(int)) for a in arrays): raise RuntimeError(f'{protocol}: y_true mismatch')
        pred=probs.argmax(axis=1)
        cm=confusion_matrix(y,pred,labels=LABELS).tolist()
        item={'protocol':protocol,'model':'transformer_seed_probability_ensemble','seeds':[42,13,2024],
              'n':int(len(y)),'accuracy':float(accuracy_score(y,pred)),
              'macro_f1':float(f1_score(y,pred,labels=LABELS,average='macro',zero_division=0)),
              'confusion_matrix':cm,
              'classification_report':classification_report(y,pred,labels=LABELS,target_names=['negative','neutral','positive'],output_dict=True,zero_division=0)}
        summary.append(item); np.savez_compressed(out/(protocol+'_ensemble_predictions.npz'),y_true=y,probabilities=probs,predictions=pred)
        print(f'[{protocol}] ensemble accuracy={item["accuracy"]:.6f} macro-F1={item["macro_f1"]:.6f}')
      (out/'ensemble_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
      print('ENSEMBLE COMPLETE | test_evaluated=false')
    finally: shutil.rmtree(tmp,ignore_errors=True)
if __name__=='__main__': main()
