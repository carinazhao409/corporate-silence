"""Compare answer-only and question-aware TF-IDF classifiers on validation data."""
import json
from pathlib import Path
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from prepare_data import LABELS

def text(df, context):
    return df.question + ' QUESTION_END ' + df.answer if context else df.answer

def run():
    train, val = [pd.read_csv(f'data/{s}.csv') for s in ['train','val']]
    results = {}
    for context in [False,True]:
        model = make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=30000,sublinear_tf=True), LogisticRegression(max_iter=500,class_weight='balanced',random_state=42))
        model.fit(text(train,context),train.label)
        pred = model.predict(text(val,context))
        results['question_answer' if context else 'answer_only'] = {'report':classification_report(val.label,pred,labels=LABELS,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(val.label,pred,labels=LABELS).tolist()}
    Path('outputs').mkdir(exist_ok=True)
    Path('outputs/baseline_validation.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
if __name__ == '__main__': run()
