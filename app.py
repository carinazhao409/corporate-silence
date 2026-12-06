"""Corporate Silence | financial communication research dashboard."""
import sys, json, os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT/'src'))
import pandas as pd
import altair as alt
import streamlit as st
import torch
from inference import Predictor, LABELS

st.set_page_config(page_title='Corporate Silence', page_icon='📊', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1400px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {background:#eef3f7; border:1px solid #dce5ec; border-radius:10px; padding:16px; color:#142438;}
[data-testid="stMetricValue"] {font-size:1.8rem;}
[data-testid="stSidebar"] {border-right:1px solid #dce5ec;}
h1,h2,h3 {letter-spacing:-.025em;}
</style>''', unsafe_allow_html=True)
NAMES={'E01':'Answer-only TF-IDF','E02':'Question-aware TF-IDF','E06':'High-recall attention','E08':'Optimized attention'}
EV=ROOT/'experiments/evaluation'
def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}
val=read_json(EV/'validation.json'); test=read_json(EV/'test.json'); policy=read_json(EV/'thresholds.json')
@st.cache_resource(show_spinner='Loading model…')
def load(mid):
    torch.set_num_threads(4)
    return Predictor(mid)
def predict(mid,df):
    return load(mid).predict(df)
def pct(x): return f'{x:.2%}'
def metrics(mid):
    r=test.get(mid,{}).get('report',{})
    if r:
        a,b,c=st.columns(3)
        a.metric('Test Macro-F1',pct(r['macro avg']['f1-score']))
        b.metric('Evasive precision',pct(r['fully_evasive']['precision']))
        c.metric('Evasive recall',pct(r['fully_evasive']['recall']))
        st.caption('Held-out test • three-class argmax classification')
def score_chart(p):
    df=pd.DataFrame({'Class':LABELS,'Score':p})
    base=alt.Chart(df).encode(y=alt.Y('Class:N',sort=list(LABELS),title=None),x=alt.X('Score:Q',scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='%')),tooltip=['Class',alt.Tooltip('Score:Q',format='.3f')])
    st.altair_chart((base.mark_bar(color='#147d83',cornerRadiusEnd=4)+base.mark_text(align='right',dx=-5,color='white').encode(text=alt.Text('Score:Q',format='.1%'))).properties(height=145),use_container_width=True)
def result_frame(df,p,threshold):
    out=df.copy()
    for i,label in enumerate(LABELS): out['score_'+label]=p[:,i]
    out['predicted_class']=[LABELS[i] for i in p.argmax(1)]
    out['review_flag']=p[:,2]>=threshold
    return out

def export(df,name):
    st.download_button('Download results (CSV)',df.to_csv(index=False).encode('utf-8'),name,mime='text/csv')

st.sidebar.title('CORPORATE SILENCE')
st.sidebar.caption('FINANCIAL COMMUNICATION INTELLIGENCE')
page=st.sidebar.radio('Workspace',['Research overview','Response analyzer','Batch screening','Model laboratory','Context sensitivity','Decision analysis'])
mid=st.sidebar.selectbox('Screening model',list(NAMES),index=3,format_func=lambda x:f'{x} · {NAMES[x]}')
threshold=st.sidebar.slider('Evasive score threshold',0.,1.,float(policy.get(mid,.5)),.0001,format='%.4f',key='threshold_'+mid)
if mid in policy:
    st.sidebar.caption(f'Validation-selected threshold: {policy[mid]:.6f}')
    if st.sidebar.checkbox('Use exact validation threshold',value=True,key='locked_'+mid): threshold=float(policy[mid])
st.sidebar.caption('A lower threshold generally flags more responses. Scores are not calibrated probabilities.')
st.title(page)
st.caption('CORPORATE SILENCE  /  Earnings call communication research')
if page=='Research overview':
    st.subheader('Reading between the lines of earnings calls')
    a,b,c,d=st.columns(4)
    for col,label,value in zip([a,b,c,d],['Cleaned Q&A pairs','Model experiments','Held-out pairs','Fully evasive test labels'],['16,658','8','2,489','92']): col.metric(label,value)
    st.markdown('The project evaluates whether question-aware neural models improve detection of incomplete or evasive executive responses. It is a screening aid, not a measure of managerial honesty.')
    if test:
        rows=[{'Model':k,'Macro-F1':v['report']['macro avg']['f1-score'],'Evasive F1':v['report']['fully_evasive']['f1-score']} for k,v in test.items()]
        df=pd.DataFrame(rows).sort_values('Macro-F1',ascending=False)
        st.subheader('Held-out model performance')

        chart_data = df.melt(
            id_vars='Model',
            var_name='Metric',
            value_name='Score'
        )

        chart = alt.Chart(chart_data).mark_bar(
            cornerRadiusEnd=4
        ).encode(
            x=alt.X('Model:N', title='Model'),
            xOffset='Metric:N',
            y=alt.Y(
                'Score:Q',
                title='Performance',
                axis=alt.Axis(format='%'),
                scale=alt.Scale(domain=[0, 1])
            ),
            color=alt.Color(
                'Metric:N',
                scale=alt.Scale(
                    domain=['Macro-F1', 'Evasive F1'],
                    range=['#142438', '#147d83']
                )
            ),
            tooltip=[
                'Model:N',
                'Metric:N',
                alt.Tooltip('Score:Q', format='.2%')
            ]
        ).properties(height=350)

        st.altair_chart(chart, use_container_width=True)
        st.dataframe(df.style.format({'Macro-F1':'{:.2%}','Evasive F1':'{:.2%}'}),hide_index=True)
    st.info('Traditional baselines remain competitive. Random question replacement produced very small average changes in evasiveness scores.')
    st.caption('Reference labels are AI-generated. Company-level separation, calibration and independent human agreement are not established.')
elif page=='Response analyzer':
    metrics(mid)
    examples=[('Custom input','',''),('Direct explanation','Why did operating margins decline this quarter?','Operating margins declined because raw material costs increased by 8% and transportation expenses increased by 5%.'),('Potential evasion','How much revenue did your largest customer contribute this quarter?','We are very pleased with our customer relationships and remain focused on delivering sustainable long-term shareholder value.'),('Legitimate uncertainty','What will your revenue growth be next quarter?','We cannot provide a precise estimate because regulatory approval remains pending. We expect to update our guidance once the approval process is completed.')]
    ex=st.selectbox('Illustrative example',range(len(examples)),format_func=lambda i:examples[i][0])
    q=st.text_area('Analyst question',examples[ex][1],key=f'q{ex}',height=110)
    a=st.text_area('Executive answer',examples[ex][2],key=f'a{ex}',height=160)
    if st.button('Analyze response',type='primary'):
        if not q.strip() or not a.strip(): st.error('Enter both a question and an answer.')
        else:
            df=pd.DataFrame({'question':[q],'answer':[a]})
            st.session_state['single']=(mid,q,a,predict(mid,df))
    saved=st.session_state.get('single')
    if saved and saved[:3]==(mid,q,a):
        p=saved[3]; out=result_frame(pd.DataFrame({'question':[q],'answer':[a]}),p,threshold)
        st.subheader(out.predicted_class.iloc[0].replace('_',' ').title())
        if out.review_flag.iloc[0]: st.warning('Flagged for analyst review')
        else: st.info('Not flagged at the selected threshold. This does not guarantee an informative response.')
        st.caption(f'Fully evasive score: {p[0,2]:.4f}  |  Threshold: {threshold:.6f}')
        score_chart(p[0]); export(out,'response_analysis.csv')
elif page=='Batch screening':
    st.write('Upload a CSV with question and answer columns. Maximum 2,000 rows per run for local CPU inference.')
    st.download_button('Download CSV template','question,answer\n"Why did margins decline?","Costs increased."\n','template.csv')
    f=st.file_uploader('Upload earnings call Q&A',type='csv')
    if f:
        raw=f.getvalue()
        if st.button('Screen batch',type='primary'):
            try:
                df=pd.read_csv(f)
                if not {'question','answer'}.issubset(df.columns) or not 0<len(df)<=2000 or df[['question','answer']].isna().any().any() or df[['question','answer']].astype(str).apply(lambda s:s.str.strip().eq('')).any().any(): raise ValueError('Provide 1–2,000 rows with nonempty question and answer columns.')
                df[['question','answer']]=df[['question','answer']].astype(str)
                st.session_state['batch']=(mid,raw,df,predict(mid,df))
            except (ValueError,UnicodeError) as e: st.error(str(e))
        saved=st.session_state.get('batch')
        if saved and saved[:2]==(mid,raw):
            out=result_frame(saved[2],saved[3],threshold); n=int(out.review_flag.sum())
            a,b,c=st.columns(3); a.metric('Responses',len(out)); b.metric('Flagged',n); c.metric('Review rate',pct(n/len(out)))
            st.subheader("Classification distribution")

            counts = (
                out["predicted_class"]
                .value_counts()
                .reindex(
                    ["direct", "intermediate", "fully_evasive"],
                    fill_value=0
                )
                .rename_axis("Class")
                .reset_index(name="Count")
            )

            chart = alt.Chart(counts).mark_bar(
                color="#147d83",
                cornerRadiusEnd=4
            ).encode(
                x=alt.X(
                    "Count:Q",
                    title="Number of responses",
                    axis=alt.Axis(
                        format="d",
                        tickMinStep=1
                    ),
                    scale=alt.Scale(
                        domain=[0, max(1, int(counts["Count"].max()))]
                    )
                ),
                y=alt.Y(
                    "Class:N",
                    title=None,
                    sort=["direct", "intermediate", "fully_evasive"]
                ),
                tooltip=["Class:N", "Count:Q"]
            ).properties(height=180)

            st.altair_chart(chart, use_container_width=True)

            st.dataframe(
                out.sort_values(
                    "score_fully_evasive",
                    ascending=False
                ),
                hide_index=True
            )

            export(out, "batch_screening.csv")
elif page=='Model laboratory':
    path=ROOT/'experiments/model_comparison.csv'
    if path.exists():
                df = pd.read_csv(path)

    st.subheader("Eight validation experiments")

    metrics = {
            "macro_f1": "Macro-F1",
            "evasive_precision": "Evasive precision",
            "evasive_recall": "Evasive recall"
        }

    chart_data = df.melt(
            id_vars="experiment",
            value_vars=list(metrics.keys()),
            var_name="Metric",
            value_name="Score"
        )

    chart_data["Metric"] = chart_data["Metric"].map(metrics)

    chart = alt.Chart(chart_data).mark_bar(
            cornerRadiusEnd=3
        ).encode(
            x=alt.X(
                "experiment:N",
                title="Experiment",
                axis=alt.Axis(labelAngle=0)
            ),
            xOffset="Metric:N",
            y=alt.Y(
                "Score:Q",
                title="Validation performance",
                axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1])
            ),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    domain=[
                        "Macro-F1",
                        "Evasive precision",
                        "Evasive recall"
                    ],
                    range=[
                        "#142438",
                        "#147d83",
                        "#94a3b8"
                    ]
                )
            ),
            tooltip=[
                "experiment:N",
                "Metric:N",
                alt.Tooltip("Score:Q", format=".2%")
            ]
        ).properties(height=350)

    st.altair_chart(chart, use_container_width=True)

    st.dataframe(
            df.style.format({
                col: "{:.2%}"
                for col in df.columns
                if col != "experiment"
            }),
            hide_index=True
        )
    ids=[i for i in ['E03','E04','E05','E06','E07','E08'] if (ROOT/f'experiments/{i}/history.json').exists()]
    if ids:
        i=st.selectbox('Training history',ids,index=len(ids)-1); h=pd.read_json(ROOT/f'experiments/{i}/history.json').set_index('epoch'); a,b=st.columns(2)
        a.caption('Training loss'); a.line_chart(h['train_loss']); b.caption('Validation Macro-F1'); b.line_chart(h['macro_f1'])
    if test:
        i=st.selectbox('Held-out confusion matrix',list(test),index=list(test).index('E08') if 'E08' in test else 0); metrics(i)
        cm=pd.DataFrame(test[i]['confusion_matrix'],index=LABELS,columns=LABELS).rename_axis('Reference').reset_index().melt('Reference',var_name='Predicted',value_name='Count')
        base=alt.Chart(cm).encode(x=alt.X('Predicted:N',sort=list(LABELS)),y=alt.Y('Reference:N',sort=list(LABELS)))
        st.altair_chart((base.mark_rect().encode(color=alt.Color('Count:Q',scale=alt.Scale(scheme='tealblues')),tooltip=['Reference','Predicted','Count'])+base.mark_text().encode(text='Count:Q',color=alt.condition(alt.datum.Count>450,alt.value('white'),alt.value('#142438')))).properties(height=260),use_container_width=True)
elif page=='Context sensitivity':
    st.write('Hold the executive answer fixed and change only the analyst question.')
    q1=st.text_area('Original question','Why did operating margins decline?'); q2=st.text_area('Replacement question','Will you increase dividends next year?'); a=st.text_area('Fixed answer','Raw material and transportation costs increased.')
    if st.button('Compare context',type='primary'):
        if not all(x.strip() for x in [q1,q2,a]): st.error('Complete all three inputs.')
        else: st.session_state['context']=(mid,q1,q2,a,predict(mid,pd.DataFrame({'question':[q1,q2],'answer':[a,a]})))
    saved=st.session_state.get('context')
    if saved and saved[:4]==(mid,q1,q2,a):
        p=saved[4]; st.metric('Change in evasive score',f'{100*(p[1,2]-p[0,2]):+.2f} pp'); st.bar_chart(pd.DataFrame(p, index=["Original", "Replacement"], columns=LABELS), stack=False)
    path=EV/'context_summary.csv'
    if path.exists():
        st.subheader('Validation robustness experiment · 300 pairs'); df=pd.read_csv(path); st.bar_chart(df.set_index('experiment')['mean_delta']*100); st.caption('Mean evasive score change in percentage points'); st.dataframe(df,hide_index=True)
    st.info('Random replacement does not guarantee semantic mismatch. Attention is not proof of contextual understanding.')
else:
    st.write('Explore the trade-off between missed detections and unnecessary analyst reviews.')
    split=st.radio('Evaluation split',['Validation','Held-out test'],horizontal=True); data=val if split=='Validation' else test
    ratio=st.slider('Relative cost of a missed detection',1.,12.,5.,.5)
    rows=[]
    for i,v in data.items():
        s=v['screening']; rows.append({'Model':i,'Threshold':s['threshold'],'Precision':s['precision'],'Recall':s['recall'],'Review workload':s['tp']+s['fp'],'FP':s['fp'],'FN':s['fn'],'Cost':s['fp']+ratio*s['fn']})
    if rows:
        df=pd.DataFrame(rows).sort_values('Cost'); st.bar_chart(df.set_index('Model')['Cost']); st.dataframe(df.style.format({'Threshold':'{:.4f}','Precision':'{:.2%}','Recall':'{:.2%}','Cost':'{:.1f}'}),hide_index=True); export(df,'screening_costs.csv')
    st.caption('Fixed validation-selected thresholds. Changing the cost ratio does not re-optimize thresholds. Costs are hypothetical units, not dollar losses.')
    path=EV/'precision_recall.csv'
    if path.exists():
        st.subheader('Validation precision–recall curves'); df=pd.read_csv(path); st.altair_chart(alt.Chart(df).mark_line().encode(x=alt.X('recall:Q',scale=alt.Scale(domain=[0,1])),y=alt.Y('precision:Q',scale=alt.Scale(domain=[0,1])),color='experiment:N',order='threshold:Q',tooltip=['experiment','precision','recall','threshold']).properties(height=340),use_container_width=True)
st.divider(); st.caption('Academic research prototype • Weakly supervised reference labels • Human review required • Not investment advice')
