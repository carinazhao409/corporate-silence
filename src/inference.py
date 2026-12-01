"""Inference using the original training architecture and preprocessing."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from train_neural import Classifier, loader, LABELS
from baseline import text

class Predictor:
    def __init__(self, experiment):
        self.id = experiment
        if experiment in ('E01', 'E02'):
            train = pd.read_csv('data/train.csv')
            self.model = make_pipeline(TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=30000, sublinear_tf=True), LogisticRegression(max_iter=500,class_weight='balanced',random_state=42))
            self.model.fit(text(train, experiment=='E02'), train.label)
        else:
            ck = torch.load(Path('checkpoints') / f'{experiment}.pt', map_location='cpu', weights_only=True)
            self.vocab = ck['vocab']
            context, attention, _ = ck['config']
            self.model = Classifier(len(self.vocab), context, attention, ck.get('dropout', .3))
            self.model.load_state_dict(ck['state_dict'])
            self.model.eval()
    def predict(self, df):
        df = df.copy()
        if self.id in ('E01','E02'):
            p = self.model.predict_proba(text(df,self.id=='E02'))
            return p[:,[list(self.model.classes_).index(y) for y in LABELS]]
        df['label'] = 'direct'
        with torch.inference_mode():
            return np.concatenate([self.model(q,a).softmax(1).numpy() for q,a,_ in loader(df,self.vocab,32,False)])
