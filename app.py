import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'src'))
import json
import pandas as pd
import streamlit as st
import torch
from inference import Predictor, LABELS
st.set_page_config(page_title='Corporate Silence',layout='wide')
st.title('Corporate Silence')
st.caption('Earnings call communication screening • research prototype')
st.warning('Scores reflect weakly supervised labels, not calibrated probabilities or evidence of dishonesty.')
@st.cache_resource
def load(id):
    torch.set_num_threads(4)
    return Predictor(id)
mode=st.sidebar.selectbox('Model',['E08','E06','E02'],format_func=lambda x:{'E08':'E08 — precision-oriented','E06':'E06 — high recall','E02':'E02 — general classification'}[x])
policy_path=Path('experiments/evaluation/thresholds.json')
policy=json.loads(policy_path.read_text()) if policy_path.exists() else {}
threshold=st.sidebar.slider('Evasive score threshold',0.0,1.0,min(1.,policy.get(mode,.5)),.01)
a,b,c,d,e=st.tabs(['Response analyzer','Batch screening','Model laboratory','Context sensitivity','Decision analysis'])
with a:
    q=st.text_area('Analyst question'); ans=st.text_area('Executive answer')
    if st.button('Analyze') and q.strip() and ans.strip():
        p=load(mode).predict(pd.DataFrame({'question':[q],'answer':[ans]}))[0]
        st.write('Predicted class:',LABELS[p.argmax()]); st.write('Review flag:',bool(p[2]>=threshold)); st.bar_chart(pd.Series(p,index=LABELS))
with b:
    f=st.file_uploader('CSV with question and answer columns',type='csv')
    if f and st.button('Screen batch'):
        df=pd.read_csv(f)
        if not {'question','answer'}.issubset(df.columns) or df.empty or df[['question','answer']].isna().any().any(): st.error('Provide nonempty question and answer columns without missing values.')
        else:
            p=load(mode).predict(df); df['predicted_class']=[LABELS[i] for i in p.argmax(1)]; df['evasive_score']=p[:,2]; df['review_flag']=p[:,2]>=threshold
            st.dataframe(df); st.download_button('Export results',df.to_csv(index=False),'screening.csv')
with c:
    df=pd.read_csv('experiments/model_comparison.csv'); st.dataframe(df); st.bar_chart(df.set_index('experiment')[['macro_f1','evasive_recall','evasive_precision']])
    for id in ['E03','E04','E05','E06','E07','E08']:
        h=pd.read_json(f'experiments/{id}/history.json'); st.line_chart(h.set_index('epoch')['macro_f1'])
with d:
    q1=st.text_area('Original question'); q2=st.text_area('Replacement question'); a1=st.text_area('Fixed answer')
    if st.button('Compare context') and all(x.strip() for x in [q1,q2,a1]):
        p=load(mode).predict(pd.DataFrame({'question':[q1,q2],'answer':[a1,a1]})); st.bar_chart(pd.DataFrame(p,index=['Original','Replacement'],columns=LABELS)); st.metric('Change in evasive score',float(p[1,2]-p[0,2]))
    path=Path('experiments/evaluation/context_summary.csv')
    if path.exists(): st.dataframe(pd.read_csv(path))
with e:
    ratio=st.slider('Hypothetical missed-response cost',1.,12.,5.)
    st.caption('Validation argmax errors; assumed cost units, not financial losses.')
    rows=[]
    for id in ['E02','E06','E08']:
        path=Path('experiments/baseline_validation.json') if id=='E02' else Path(f'experiments/{id}/validation.json')
        r=json.loads(path.read_text()); r=r['question_answer'] if id=='E02' else r
        cm=r['confusion_matrix']; fp=cm[0][2]+cm[1][2]; fn=cm[2][0]+cm[2][1]; rows.append({'model':id,'cost':fp+ratio*fn})
    st.bar_chart(pd.DataFrame(rows).set_index('model'))
