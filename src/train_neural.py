"""Train compact sequence classifiers using the existing train/validation splits."""
import argparse, json, random, re
from collections import Counter
from pathlib import Path
from xml.parsers.expat import model
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from prepare_data import LABELS

def tokens(text):
    return re.findall(r"\w+|[^\w\s]", str(text).lower())

def vocabulary(df):
    counts = Counter(t for c in ['question','answer'] for s in df[c] for t in tokens(s))
    return {'<pad>':0,'<unk>':1, **{t:i+2 for i,(t,n) in enumerate(counts.most_common(19998))}}

def encode(s, vocab, limit):
    return [vocab.get(t,1) for t in tokens(s)[:limit]] or [1]

def loader(df, vocab, batch, shuffle):
    rows = [(encode(q,vocab,128),encode(a,vocab,320),LABELS.index(y)) for q,a,y in zip(df.question,df.answer,df.label)]
    def collate(rows):
        def pad(seqs):
            return nn.utils.rnn.pad_sequence([torch.tensor(s) for s in seqs],batch_first=True)
        q,a,y = zip(*rows)
        return pad(q),pad(a),torch.tensor(y)
    return DataLoader(rows,batch_size=batch,shuffle=shuffle,collate_fn=collate,num_workers=0)

class Classifier(nn.Module):
    def __init__(self, size, context=True, attention=False, dropout=0.3):
        super().__init__()
        self.context,self.attention=context,attention
        self.embedding=nn.Embedding(size,128,padding_idx=0)
        self.encoder=nn.LSTM(128,64,batch_first=True,bidirectional=True)
        if attention:
            self.query=nn.Linear(128,128,bias=False)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(512 if context else 128, 3)
        )
    def encode(self,x):
        lengths=x.ne(0).sum(1).cpu()
        packed=pack_padded_sequence(self.embedding(x),lengths,batch_first=True,enforce_sorted=False)
        out,(h,_)=self.encoder(packed)
        out,_=pad_packed_sequence(out,batch_first=True,total_length=x.shape[1])
        return out,torch.cat([h[-2],h[-1]],dim=1)
    def forward(self,q,a):
        seq,av=self.encode(a)
        if not self.context: return self.head(av)
        _,qv=self.encode(q)
        if self.attention:
            scores=(seq*self.query(qv).unsqueeze(1)).sum(-1)/(128**.5)
            weights=scores.masked_fill(a.eq(0),float('-inf')).softmax(1)
            av=(seq*weights.unsqueeze(-1)).sum(1)
        return self.head(torch.cat([qv,av,torch.abs(qv-av),qv*av],1))

CONFIG = {
    'E03': (False, False, False),
    'E04': (True, False, False),
    'E05': (True, False, True),
    'E06': (True, True, True),
    'E07': (True, True, True),
    'E08': (True, True, True)
}

def run(args):
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    train,val=[pd.read_csv(f'data/{s}.csv') for s in ['train','val']]
    vocab=vocabulary(train)
    if args.smoke:
        train=train.groupby('label').head(16); val=val.groupby('label').head(8)
    tr=loader(train,vocab,args.batch_size,True); va=loader(val,vocab,args.batch_size,False)
    context,attention,weighted=CONFIG[args.experiment]
    # Hyperparameter optimization
    tuned = args.experiment in ['E07', 'E08']

    dropout = 0.5 if tuned else 0.3
    learning_rate = 0.0005 if tuned else 0.001

    model = Classifier(
    len(vocab),
    context,
    attention,
    dropout=dropout
    )

    # Class weighting
    counts = train.label.value_counts().reindex(LABELS).to_numpy()
    class_weights = len(train) / (3 * counts)

    if args.experiment == 'E08':
        class_weights = np.sqrt(class_weights)

    weights = (
    torch.tensor(class_weights, dtype=torch.float32)
    if weighted else None
    )

    loss = nn.CrossEntropyLoss(weight=weights)

    opt = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
    )

    print(json.dumps({
    "experiment": args.experiment,
    "dropout": dropout,
    "learning_rate": learning_rate,
    "class_weights": class_weights.tolist() if weighted else None
    }), flush=True)

    out=Path('outputs')/('smoke' if args.smoke else args.experiment); out.mkdir(parents=True,exist_ok=True)
    ck=Path('checkpoints'); ck.mkdir(exist_ok=True)
    history=[]; best=-1; stale=0
    for epoch in range(1,args.epochs+1):
        model.train(); total=0
        for q,a,y in tr:
            opt.zero_grad(); l=loss(model(q,a),y); l.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); total+=l.item()
        model.eval(); actual=[]; pred=[]
        with torch.no_grad():
            for q,a,y in va:
                actual.extend(y.tolist()); pred.extend(model(q,a).argmax(1).tolist())
        report=classification_report(actual,pred,labels=[0,1,2],target_names=LABELS,output_dict=True,zero_division=0)
        score=report['macro avg']['f1-score']; history.append({'epoch':epoch,'train_loss':total/len(tr),'macro_f1':score})
        print(json.dumps(history[-1]),flush=True)
        if score>best:
            best=score; stale=0
            result={'experiment':args.experiment,'best_epoch':epoch,'report':report,'confusion_matrix':confusion_matrix(actual,pred,labels=[0,1,2]).tolist()}
            (out/'validation.json').write_text(json.dumps(result,indent=2))
            torch.save({'state_dict': model.state_dict(), 'vocab': vocab, 'config': CONFIG[args.experiment], 'dropout': dropout, 'learning_rate': learning_rate, 'experiment': args.experiment}, ck / (('smoke' if args.smoke else args.experiment) + '.pt'))
        else: stale+=1
        (out/'history.json').write_text(json.dumps(history,indent=2))
        if stale>=2: break
    print('Best validation Macro-F1:',best)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--experiment',choices=CONFIG,default='E03'); p.add_argument('--epochs',type=int,default=6); p.add_argument('--batch-size',type=int,default=32); p.add_argument('--threads',type=int,default=4); p.add_argument('--smoke',action='store_true'); run(p.parse_args())
