"""Create blinded, stratified validation audit; keep reference labels separate."""
from pathlib import Path
import pandas as pd
p=Path('outputs'); p.mkdir(exist_ok=True)
df=pd.read_csv('data/val.csv').groupby('label').sample(n=15,random_state=42).sample(frac=1,random_state=42).reset_index(drop=True)
df['audit_id']=range(1,len(df)+1)
df[['audit_id','uid','label']].to_csv(p/'audit_key.csv',index=False)
blind=df[['audit_id','question','answer']].copy()
for c in ['human_label','relevance','completeness','specificity','notes']: blind[c]=''
blind.to_csv(p/'human_audit.csv',index=False,encoding='utf-8-sig')
print('Review outputs/human_audit.csv without opening audit_key.csv.')
