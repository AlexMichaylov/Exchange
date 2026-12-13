"""M5 · полная поверхность риска при фиксированных полосах 15 и 2,2σ."""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'optimization'))
from optimize import sources,prepare,vbt,np,pd
from replay import direct
from numba import njit,prange
import time

@njit(cache=True)
def accumulate(o,h,l,c,seg,atr,slots,sigs,side,s,t,delta,fees):
    trades=direct(o,h,l,c,seg,atr,sigs,side,s,t)
    w=wn=unclosed=amb=0
    for j in range(len(trades)):
        a=int(trades[j,0]); b=int(trades[j,1])
        unit=1./(s*atr[a-1])
        fee=o[a]*.0001*unit
        fees[slots[a]]+=fee
        previous=o[a]
        for m in range(a,b):
            delta[slots[m]]+=side*(c[m]-previous)*unit
            previous=c[m]
        delta[slots[b]]+=side*(trades[j,3]-previous)*unit
        w+=trades[j,6]>0
        wn+=trades[j,6]>fee
        unclosed+=trades[j,2]==3
        amb+=trades[j,2]==2
    return len(trades),w,wn,unclosed,amb

@njit(cache=True)
def drawdown(delta,fees):
    eq=peak=100.
    high=-1
    maxdd=0.
    start=low=-1
    for j in range(len(delta)):
        eq+=delta[j]-fees[j]
        if eq>peak:
            peak=eq
            high=j
        dd=100.*(peak-eq)/peak
        if dd>maxdd:
            maxdd=dd
            start=high
            low=j
    return eq-100.,maxdd,start,low

@njit(cache=True,parallel=True)
def sweep(bars,positions,size):
    result=np.empty((6400,15))
    for ix in prange(6400):
        s=(ix//80+1)/10
        t=(ix%80+1)/10
        delta=np.zeros(size)
        fees=np.zeros(size)
        n=win=win_net=u=amb=0
        for x in range(len(bars)):
            o,h,l,c,seg,atr=bars[x]
            slots,buys,sells=positions[x]
            for side in (1,-1):
                ids=buys if side==1 else sells
                m,w,v,r,b=accumulate(o,h,l,c,seg,atr,slots,ids,side,s,t,delta,fees)
                n+=m;win+=w;win_net+=v;u+=r;amb+=b
        gross,dd,i,j=drawdown(delta,np.zeros(size))
        net,ndd,ni,nj=drawdown(delta,fees)
        row=(s,t,float(n),float(win),float(win_net),float(u),float(amb),gross,dd,float(i),float(j),net,ndd,float(ni),float(nj))
        for k in range(15):
            result[ix,k]=row[k]
    return result

def inputs(data,p=15,k=2.2):
    timeline=pd.DatetimeIndex(np.unique(np.concatenate([z.index.to_numpy(dtype='datetime64[ns]') for z in data])))
    bars=[];pos=[]
    for z in data:
        bb=vbt.BBANDS.run(z.close.astype(float),window=p,alpha=k,ddof=0)
        lo=z.low<=bb.lower
        hi=z.high>=bb.upper
        valid=(z.age>=p)&(z.atr>0)
        slots=timeline.get_indexer(z.index)
        assert slots.min()>=0 and np.all(np.diff(slots)>0)
        bars.append(tuple(np.array(z[key],dtype=np.float64,order='C',copy=True) for key in ['open','high','low','close','segment','atr']))
        pos.append(tuple(np.array(x,dtype=np.int64,order='C',copy=True) for x in [slots,np.flatnonzero(valid&lo&~hi),np.flatnonzero(valid&hi&~lo)]))
    from numba.typed import List
    return List(bars),List(pos),timeline

def main():
    before=time.time()
    groups={'MOEX16':[],'GitHub':[]}
    for name,raw in sources():
        z=prepare(raw)
        groups['GitHub' if name.startswith('GH_') else 'MOEX16'].append(z[z.index.year>=2024].copy())
    for tag,data in groups.items():
        if not data:continue
        assert len(data)==(16 if tag=='MOEX16' else 2)
        p=int(os.getenv("BB_PERIOD","15"));k=float(os.getenv("BB_K","2.2"))
        bars,pos,times=inputs(data,p,k)
        print(tag,len(times),times.min(),times.max(),time.time()-before,flush=True)
        a=sweep(bars,pos,len(times))
        df=pd.DataFrame(a,columns='sl tp trades wins wins_net forced ambiguous result dd peak trough result_net dd_net peak_net trough_net'.split())
        for col in ['trades','wins','wins_net','forced','ambiguous']:
            df[col]=df[col].astype(int)
        for col in ['peak','trough','peak_net','trough_net']:
            df[col]=[times[int(i)].strftime('%Y-%m-%d %H:%M') if i>=0 else 'start' for i in df[col]]
        df['wr']=100*df.wins/df.trades
        df['wr_net']=100*df.wins_net/df.trades
        assert np.isfinite(a).all() and (df.trades>0).all()
        df.to_csv(HERE/(tag+os.getenv('BB_SUFFIX','')+'.csv'),index=False,float_format='%.8f')
        print(df.iloc[6320].to_dict(),flush=True)
        print(df[['dd','dd_net','wr','wr_net','result']].describe(),time.time()-before,flush=True)
if __name__=='__main__':main()


