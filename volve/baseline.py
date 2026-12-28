"""Retrospective daily prediction benchmark. Uses a finite linear response, not TLS."""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from audit import load, windows, START, CUT, END, DAY, OUT

EDGES=[0,1,2,4,8,16,32,64,128]
PENALTIES=10.**np.arange(-5,2)
WELLS=['15/9-F-1 C','15/9-F-11','15/9-F-14','15/9-F-15 D']

def features(q):
    """Average a rectangular lag density and constant daily rates over each gauge day."""
    cols=[]
    for a,b in zip(EDGES,EDGES[1:]):
        h=np.zeros(b+1)
        h[a:b+1]=1./(b-a)
        h[[a,b]]*=.5
        assert np.isclose(h.sum(),1.)
        cols.append(np.convolve(q,h,mode='full')[:len(q)])
    return np.stack(cols,axis=1)[EDGES[-1]:]

def predict(X,y,train,hold,penalties):
    ok=train & np.isfinite(y)
    mu=X[ok].mean(axis=0)
    scale=X[ok].std(axis=0)
    U=(X-mu)/np.where(scale>1e-12,scale,1.)
    A,d,V=np.linalg.svd(U[ok],full_matrices=False)
    intercept=np.mean(y[ok])
    proj=A.T@(y[ok]-intercept)
    # Minimize mean squared residual plus alpha times the squared standardized weights.
    weights=(proj*d)[:,None]/(d[:,None]**2+ok.sum()*np.asarray(penalties)[None,:])
    return intercept+U[hold]@V.T@weights

def forecast(X,y,n):
    idx=np.arange(len(y))
    errors=[]
    # Three consecutive 56-day validation blocks, entirely before the final cutoff.
    for end in [n-112,n-56,n]:
        plus=(idx>=end-56)&(idx<end)&np.isfinite(y)
        v=predict(X,y,idx<end-56,plus,PENALTIES)
        errors.append(abs(v-y[plus,None]))
    loss=np.vstack(errors).mean(axis=0)
    alpha=PENALTIES[np.argmin(loss)]
    return predict(X,y,idx<n,idx>=n,[alpha])[:,0],alpha

def main(file):
    df=load(file)
    dates=pd.date_range(START,END)
    n=int(sum(dates<=CUT))
    days=pd.date_range(START-EDGES[-1]*DAY,END)
    vol=df.pivot(index='date',columns='well',values='volume').reindex(days)
    assert vol.shape==(589,7) and vol.notna().all().all()
    X={well:features(vol[well].to_numpy()) for well in vol}
    full=np.hstack(list(X.values()))
    assert full.shape==(461,56)
    out=[]
    for well in WELLS:
        g=df[df.well==well].set_index('date').reindex(dates)
        y=g.pressure.where(g.screen).to_numpy()
        assert np.all(np.isfinite(y[n:]))
        pred={'persistence':(np.repeat(y[n-1],len(y)-n),None)}
        yt=y.copy()
        yt[n:]=np.nan
        pred['own_well']=forecast(X[well],yt,n)
        pred['all_seven']=forecast(full,yt,n)
        # Use pressure only to screen the retrospective evaluation after all fits are frozen.
        intervals=[('all',CUT+DAY,END)]
        for r in windows(df[df.well==well]):
            if r['split']=='test':
                intervals.append(('shut_in',r['start'],r['end']))
        for selection,start,end in intervals:
            mask=(dates[n:]>=start)&(dates[n:]<=end)
            for model,(estimate,alpha) in pred.items():
                err=(estimate-y[n:])[mask]
                out.append([well,selection,start.date(),end.date(),int(mask.sum()),model,
                            alpha,err.mean(),abs(err).mean(),np.sqrt(np.mean(err**2))])
    scores=pd.DataFrame(out,columns=['well','selection','start','end','days','model',
                                        'ridge_alpha','bias_bar','mae_bar','rmse_bar'])
    scores.to_csv(OUT/'baseline_scores.csv',index=False,float_format='%.8g')
    assert len(scores)==24
    for key,rows in scores.groupby('selection'):
        print(key,rows.pivot(index=['well','start'],columns='model',values='mae_bar').round(3))
        for model,gr in rows.groupby('model'):
            print(key,model,gr.days.sum(),np.average(gr.mae_bar,weights=gr.days))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('workbook',type=Path)
    main(ap.parse_args().workbook)
