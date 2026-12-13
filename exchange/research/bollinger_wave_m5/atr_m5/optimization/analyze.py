"""Рейтинг строится только по fit. Расширение границ от 1 до 8 ATR."""
from pathlib import Path
import os, numpy as np, pandas as pd
ROOT=Path(os.getenv('BB_RESULTS','grid_m5'))
TABLE=Path(os.getenv('BB_TABLES','tables'))
TABLE.mkdir(exist_ok=True,parents=True)
DIM=(49,16,80,80)
SIDES=['L','S','LS']
def read(sym,part):
    a=np.load(ROOT/f'{sym}_{part}.npy',mmap_mode='r')
    assert a.shape==(49,2,16,80,80,4)
    return a
def params(i):
    p,k,s,t=map(int,np.unravel_index(i,DIM))
    return p+12,(k+20)/10,(s+1)/10,(t+1)/10
def cell(ar,d,i):
    p,k,s,t=np.unravel_index(i,DIM)
    block=ar[p,:,k,s,t,:]
    return block[d] if d<2 else block.sum(axis=0)
def record(sym,side,i,fit,test):
    p,k,s,t=params(i)
    line=dict(sample=sym,side=side,id=int(i),period=p,k=k,sl=s,tp=t,breakeven=100*s/(s+t))
    for label,ar in [('fit',fit),('test',test)]:
        w,l,b,u=map(int,cell(ar,SIDES.index(side),i))
        total=w+l+b
        vals=dict(n=total,win=w,loss=l,both=b,open=u,wr=100*w/total if total else np.nan,
                  wr_max=100*(w+b)/total if total else np.nan,
                  R=(w*t/s-l-b)/total if total else np.nan)
        line.update({label+'_'+key:val for key,val in vals.items()})
    return line
def metrics(a,d):
    v=a[:,d] if d<2 else np.add(a[:,0],a[:,1],dtype=np.int32)
    w=v[...,0].astype(np.int32)
    n=w+v[...,1]+v[...,2]
    wr=np.divide(w,n,out=np.full(w.shape,-1.),where=n>0)
    return n.ravel(),wr.ravel()
def rank(n,wr,num=1,subset=None):
    if subset is None:
        cut=wr.max() if num==1 else np.partition(wr,-num)[-num]
        idx=np.flatnonzero(wr>=cut)
    else:
        vals=wr[subset]
        idx=subset[vals==vals.max()]
    if wr[idx[0]]<0:raise ValueError('Нет сделок с касанием')
    return idx[np.lexsort((idx,-n[idx],-wr[idx]))[:num]]
def main():
    best=[];top=[];same=[];fixed=[];maps=[];chosen={};frontier=[];cross=[]
    allnames=sorted(f.name[:-8] for f in ROOT.glob('*_fit.npy'))
    if not allnames:raise ValueError('Сначала запустите optimize.py')
    idx=np.arange(np.prod(DIM),dtype=np.int32).reshape(DIM)
    diagonal=idx.diagonal(axis1=2,axis2=3).ravel()
    for tag in ['MOEX16','GitHub']:
        names=[x for x in allnames if x.startswith('GH_')==(tag=='GitHub')]
        if not names:continue
        fit=np.zeros((49,2,16,80,80,4),np.int32)
        test=np.zeros_like(fit)
        for name in names:
            print(name,flush=True)
            a,b=read(name,'fit'),read(name,'test')
            fit+=a;test+=b
            for d,side in enumerate(SIDES):
                i=rank(*metrics(a,d))[0]
                best.append(record(name,side,i,a,b))
            del a,b
        for d,side in enumerate(SIDES):
            n,wr=metrics(fit,d)
            ids=rank(n,wr,100)
            chosen[tag,side]=ids[0]
            best.append(record(tag,side,ids[0],fit,test))
            top.extend(record(tag,side,i,fit,test) for i in ids)
            eq=rank(n,wr,subset=diagonal)[0]
            same.append(record(tag,side,eq,fit,test))
            for bound in range(1,9):
                cap=bound*10
                i=rank(n,wr,subset=idx[:,:,:cap,:cap].ravel())[0]
                frontier.append(dict(cap=bound,**record(tag,side,i,fit,test)))
            for key in ['MOEX16','GitHub']:
                if (key,side) not in chosen:continue
                i=chosen[key,side]
                fixed.append(dict(selected=key,**record(tag,side,i,fit,test)))
                for sym in names:
                    fixed.append(dict(selected=key,**record(sym,side,i,read(sym,'fit'),read(sym,'test'))))
            if tag=='MOEX16' and side=='LS':
                caps={r['cap']:r for r in frontier if r['sample']==tag and r['side']==side}
                for bb in [3,8]:
                    for sltp in [3,8]:
                        first=np.unravel_index(caps[bb]['id'],DIM)
                        second=np.unravel_index(caps[sltp]['id'],DIM)
                        row_id=idx[first[:2]+second[2:]]
                        cross.append(dict(bands_from=bb,levels_from=sltp,**record(tag,side,row_id,fit,test)))
                p,k,s,t=np.unravel_index(ids[0],DIM)
                for j in np.union1d(idx[:,:,s,t],idx[p,k,:,:]):
                    row=record(tag,side,j,fit,test)
                    maps.append({key:row[key] for key in ['period','k','sl','tp','fit_wr','test_wr']})
            del n,wr
        print(tag,'done',flush=True)
        if os.getenv('BB_EXPORT'):
            from export import export
            export(tag,fit,test)
        del fit,test
    for file,rows in [('best',best),('top100',top),('symmetric',same),('transfer',fixed),('slices',maps),('limits',frontier),('cross',cross)]:
        pd.DataFrame(rows).to_csv(TABLE/(file+'.csv'),index=False,float_format='%.8f')
if __name__=='__main__':main()
