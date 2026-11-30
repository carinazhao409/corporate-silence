"""Download, audit, deduplicate and split EvasionBench."""
import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

URL = 'https://huggingface.co/datasets/FutureMa/EvasionBench/resolve/main/evasionbench_17k_eva4b_labels_dedup.parquet'
LABELS = ['direct', 'intermediate', 'fully_evasive']

def prepare(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(raw)[['uid','question','answer','eva4b_label']].rename(columns={'eva4b_label':'label'})
    n = len(df)
    df = df.dropna().copy()
    for c in ['question','answer']:
        df[c] = df[c].str.strip()
    df = df[(df.question != '') & (df.answer != '')].copy()
    if not set(df.label).issubset(LABELS):
        raise ValueError('Unexpected labels')
    for c in ['question','answer']:
        df[c+'_key'] = df[c].str.casefold().str.replace(r'\s+', ' ', regex=True)
    keys = ['question_key','answer_key']
    conflicts = df.groupby(keys).label.transform('nunique') > 1
    conflict_rows = int(conflicts.sum())
    df = df.loc[~conflicts].drop_duplicates(keys).copy()
    # Group by normalized answer to prevent identical answers crossing splits.
    groups = df.groupby('answer_key').label.agg(lambda s: s.mode().iloc[0]).reset_index()
    train, rest = train_test_split(groups, test_size=.30, random_state=42, stratify=groups.label)
    val, test = train_test_split(rest, test_size=.5, random_state=42, stratify=rest.label)
    audit = {'raw_rows':n,'clean_rows':len(df),'conflicting_rows_removed':conflict_rows,'class_counts':df.label.value_counts().to_dict(),'splits':{}}
    for name, part in [('train',train),('val',val),('test',test)]:
        subset = df[df.answer_key.isin(part.answer_key)]
        subset[['uid','question','answer','label']].to_csv(out/f'{name}.csv',index=False)
        audit['splits'][name] = {'rows':len(subset),'counts':subset.label.value_counts().to_dict()}
    audit['length_words'] = {c:df[c].str.split().str.len().describe().to_dict() for c in ['question','answer']}
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    ax = df.label.value_counts().reindex(LABELS).plot.bar(rot=0, title='Cleaned class distribution')
    ax.bar_label(ax.containers[0]); ax.set_ylabel('Rows'); plt.tight_layout(); plt.savefig(out/'class_distribution.png'); plt.close()
    print(json.dumps(audit,indent=2))

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,default=Path('data/evasion.parquet')); p.add_argument('--output',type=Path,default=Path('data')); a=p.parse_args()
    if not a.input.exists():
        a.input.parent.mkdir(parents=True,exist_ok=True)
        urlretrieve(URL,a.input)
    prepare(a.input,a.output)
