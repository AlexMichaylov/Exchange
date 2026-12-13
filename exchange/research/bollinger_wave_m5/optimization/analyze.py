"""Построение таблиц. Для экспорта полной сетки задайте BB_EXPORT."""
from pathlib import Path
import os, numpy as np, pandas as pd
ROOT=Path(os.getenv('BB_RESULTS','grid'))
TABLE=Path(os.getenv('BB_TABLES','tables'))
TABLE.mkdir(exist_ok=True,parents=True)
DIM=(49,16,30,30)
P,K,S,T=[v.ravel() for v in np.indices(DIM,dtype='int16')]
P+=12
K=(K+20)/10
S=(S+1)/10
T=(T+1)/10
SIDES=['L','S','LS']
def params(i):
    return int(P[i]),float(K[i]),float(S[i]),float(T[i])

def read(sym,part):
    a=np.load(ROOT/f'{sym}_{part}.npy',mmap_mode='r')
    assert a.shape==(49,2,16,30,30,4)
    return a
def view(a,d):
    v=a[:,d] if d<2 else a[:,0]+a[:,1]
    return v.reshape(-1,4)
def scores(arr):
    n=arr[:,:3].sum(1)
    return n,np.divide(arr[:,0],n,out=np.zeros(len(n))-1,where=n>0)
def rank(n,wr,num=1,mask=None):
    idx=np.flatnonzero(wr>=0 if mask is None else mask & (wr>=0))
    if num==1:
        top=idx[wr[idx]==np.max(wr[idx])]
        return top[[n[top].argmax()]]
    return idx[np.lexsort((-n[idx],-wr[idx]))[:num]]
def record(sym,side,i,fit,test):
    p,k,s,t=params(i)
    line=dict(sample=sym,side=side,id=int(i),period=p,k=k,sl=s,tp=t,breakeven=100*s/(s+t))
    for label,ar in [('fit',fit),('test',test)]:
        w,l,b,u=map(int,ar[i])
        total=w+l+b
        vals=dict(n=total,win=w,loss=l,both=b,open=u,wr=100*w/total if total else np.nan,
                  wr_max=100*(w+b)/total if total else np.nan,
                  R=(w*t/s-l-b)/total if total else np.nan)
        line.update({label+'_'+key:val for key,val in vals.items()})
    return line
def export(sym,a,b):
    if not os.getenv('BB_EXPORT'):return
    root=Path(os.environ['BB_EXPORT'])
    root.mkdir(exist_ok=True,parents=True)
    data=dict(period=P,k=K,sl=S,tp=T)
    for part,ar in [('fit',a),('test',b)]:
        for d in range(2):
            v=view(ar,d)
            for j,metric in enumerate(['win','loss','both','open']):
                data[f'{part}_{SIDES[d]}_{metric}']=v[:,j]
        for d,side in enumerate(SIDES):
            _,wr=scores(view(ar,d))
            data[f'{part}_{side}_wr_pct']=np.where(wr<0,np.nan,np.round(100*wr,4)).astype('float32')
    pd.DataFrame(data).to_parquet(root/(sym+'.parquet'),index=False,compression='zstd')
def main():
    best=[];top=[];same=[];fixed=[];maps=[];chosen={}
    allnames=sorted(f.name[:-8] for f in ROOT.glob('*_fit.npy'))
    for tag in ['MOEX16','GitHub']:
        names=[x for x in allnames if x.startswith('GH_')==(tag=='GitHub')]
        if not names:continue
        fit=np.zeros((49,2,16,30,30,4),np.int32)
        test=np.zeros_like(fit)
        for name in names:
            print(name,flush=True)
            a,b=read(name,'fit'),read(name,'test')
            fit+=a;test+=b
            export(name,a,b)
            for d,side in enumerate(SIDES):
                f,e=view(a,d),view(b,d)
                idx=rank(*scores(f))[0]
                best.append(record(name,side,idx,f,e))
        export(tag,fit,test)
        for d,side in enumerate(SIDES):
            f,e=view(fit,d),view(test,d)
            n,wr=scores(f)
            ids=rank(n,wr,100)
            chosen[tag,side]=ids[0]
            best.append(record(tag,side,ids[0],f,e))
            top.extend(record(tag,side,i,f,e) for i in ids)
            eq=rank(n,wr,mask=S==T)[0]
            same.append(record(tag,side,eq,f,e))
            for key in ['MOEX16','GitHub']:
                if (key,side) not in chosen:continue
                idx=chosen[key,side]
                fixed.append(dict(selected=key,**record(tag,side,idx,f,e)))
                for sym in names:
                    a,b=read(sym,'fit'),read(sym,'test')
                    fixed.append(dict(selected=key,**record(sym,side,idx,view(a,d),view(b,d))))
            if tag=='MOEX16':
                # Срезы сетки при фиксированных двух других параметрах победителя.
                i=ids[0]
                keep=((S==S[i])&(T==T[i])) | ((P==P[i])&(K==K[i]))
                maps.extend(record(tag,side,j,f,e) for j in np.flatnonzero(keep))
    for file,rows in [('best',best),('top100',top),('symmetric',same),('transfer',fixed),('slices',maps)]:
        data=pd.DataFrame(rows)
        if file=='slices':
            data=data.loc[data.side=='LS',['period','k','sl','tp','fit_wr','test_wr']]
        data.to_csv(TABLE/(file+'.csv'),index=False,float_format='%.8f')
if __name__=='__main__':main()
