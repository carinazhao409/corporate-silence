"""Validation-only threshold selection and context perturbation; optional locked test."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, average_precision_score
from inference import Predictor, LABELS

IDS = ['E01','E02','E04','E06','E08']
OUT = Path('experiments/evaluation')

def run(test=False):
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    val = pd.read_csv('data/val.csv')
    if test:
        policy = json.loads((OUT/'thresholds.json').read_text())
        df = pd.read_csv('data/test.csv')
    else:
        df = val
        policy = {}
    y = df.label.eq('fully_evasive').to_numpy()
    original = val[val.label.eq('direct')].sample(n=300,random_state=42).reset_index(drop=True)
    rng = np.random.default_rng(42)
    changed = original.copy()
    changed['question'] = [rng.choice(val.loc[val.question.ne(q),'question'].to_numpy()) for q in original.question]
    results, context, curves = {}, [], []
    for id in IDS:
        model = Predictor(id)
        p = model.predict(df)
        pred = np.array(LABELS)[p.argmax(1)]
        report = classification_report(df.label,pred,labels=LABELS,output_dict=True,zero_division=0)
        results[id] = {'report':report,'confusion_matrix':confusion_matrix(df.label,pred,labels=LABELS).tolist(),'average_precision':float(average_precision_score(y,p[:,2]))}
        if not test:
            precision, recall, thresholds = precision_recall_curve(y,p[:,2])
            for t,pr,re in zip(thresholds,precision,recall):
                curves.append({'experiment':id,'threshold':t,'precision':pr,'recall':re})
            candidates = np.r_[thresholds, np.nextafter(p[:,2].max(),np.inf)]
            def cost(t):
                flag = p[:,2]>=t
                return int(5*(y & ~flag).sum()+(~y & flag).sum())
            policy[id] = float(min(candidates,key=cost))
            before,after = model.predict(original),model.predict(changed)
            for i in range(len(original)):
                context.append({'experiment':id,'uid':original.uid.iloc[i],'original_question':original.question.iloc[i],'replacement_question':changed.question.iloc[i],'answer':original.answer.iloc[i],'before':before[i,2],'after':after[i,2],'delta':after[i,2]-before[i,2],'direct_delta':after[i,0]-before[i,0]})
        flag = p[:,2]>=policy[id]
        tp,fp,fn = int((y&flag).sum()),int((~y&flag).sum()),int((y&~flag).sum())
        results[id]['screening']={'threshold':policy[id],'tp':tp,'fp':fp,'fn':fn,'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),'cost_at_5':5*fn+fp}
        print(id,round(report['macro avg']['f1-score'],4),results[id]['screening'],flush=True)
    if not test:
        (OUT/'thresholds.json').write_text(json.dumps(policy,indent=2))
        pd.DataFrame(curves).to_csv(OUT/'precision_recall.csv',index=False)
        c = pd.DataFrame(context)
        c.to_csv('outputs/context_pairs.csv',index=False)
        summary=c.groupby('experiment').agg(mean_delta=('delta','mean'),median_delta=('delta','median'),fraction_increased=('delta',lambda x:(x>1e-7).mean()),mean_direct_delta=('direct_delta','mean'))
        summary.to_csv(OUT/'context_summary.csv')
        print(summary)
    (OUT/('test.json' if test else 'validation.json')).write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--test',action='store_true'); run(p.parse_args().test)
