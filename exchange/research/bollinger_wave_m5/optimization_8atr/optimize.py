"""Полная оптимизация отбоя M5. Запуск из клона Exchange: python optimize.py"""
import os,time
from pathlib import Path
import numpy as np
import pandas as pd
import vectorbt as vbt
from vectorbt.indicators.nb import ma_nb,mstd_nb
from numba import njit,prange,set_num_threads
from numba import config as nc
set_num_threads(min(nc.NUMBA_NUM_THREADS,int(os.getenv('BB_THREADS','5'))))
OUT=Path(os.getenv('BB_RESULTS','grid8'))
OUT.mkdir(exist_ok=True,parents=True)
S=80
SIZE=49*16*S*S
LABELS=['long','short']
def sources():
    if os.getenv('BB_M5'):
        for f in sorted(Path(os.environ['BB_M5']).glob('*.parquet')):
            if f.stem!='silver_book':
                yield f.stem,pd.read_parquet(f)
    root=Path(os.environ['GH_M5']) if os.getenv('GH_M5') else next(p/'data/raw/moex_algopack' for p in (Path.cwd(),*Path.cwd().parents) if (p/'data/raw/moex_algopack').exists())
    for name in ['br','ng']:
        files=sorted((root/name/'5m').glob('*.csv'))
        yield 'GH_'+name.upper(),pd.concat(pd.read_csv(f,parse_dates=['begin']) for f in files).rename(columns={'secid':'contract'}).set_index('begin')

def prepare(z):
    z=z.sort_index().copy()
    assert z.index.is_unique and z.contract.notna().all() and (z.index.minute%5==0).all()
    assert (z[['open','high','low','close']]>0).all().all()
    # В BR за 2012 год эти открытия выше high также в первой минутной записи.
    bad=z.high<z.open
    assert z.index[bad].isin(pd.to_datetime(['2012-10-03 19:00','2012-12-03 19:00'])).all()
    z.loc[bad,'high']=z.loc[bad,'open']
    assert (z.low<=z[['open','close']].min(axis=1)).all() and (z.high>=z[['open','close']].max(axis=1)).all()
    roll=z.contract.ne(z.contract.shift())
    # Поправка на склейку только для расчёта дневного ATR, известна на открытии.
    factor=z.close.shift().div(z.open).where(roll,1.).fillna(1.).cumprod()
    dates=z.index.normalize()
    day=z[['high','low','close']].mul(factor,axis=0).groupby(dates).agg({'high':'max','low':'min','close':'last'})
    atr=vbt.ATR.run(day.high,day.low,day.close,window=14,ewm=False).atr.shift(1)
    z['atr']=atr.reindex(dates).to_numpy()/factor
    z['age']=z.groupby(roll.cumsum()).cumcount()
    validation=z.index.year>=2024
    z['segment']=(roll | (validation!=np.r_[False,validation[:-1]])).cumsum()
    return z

@njit(cache=True)
def barriers(o,h,l,atr,seg):
    # Первый бар, достигший каждого уровня. Пропускаем свечи с более слабым экстремумом.
    n=len(o)
    at=np.empty((n,2,S),np.int32)
    jump=np.empty(n,np.int32)
    end=np.empty(n,np.int32)
    for way in range(2):
        price=h if way==0 else -l
        for a in range(n-1,-1,-1):
            stop=a+1 if a==n-1 or seg[a+1]!=seg[a] else end[a+1]
            end[a]=stop
            b=a+1
            while b<stop and price[b]<=price[a]:
                b=jump[b]
            jump[a]=b
            if a==0 or not atr[a-1]>0 or seg[a]!=seg[a-1]:
                continue
            b=a
            base=o[a] if way==0 else -o[a]
            for j in range(S):
                level=base+atr[a-1]*((j+1)/10)
                while b<stop and price[b]<level:
                    b=jump[b]
                at[a,way,j]=b
    return at,end

@njit(cache=True,nogil=True)
def one_period(p,o,h,l,c,atr,age,seg,at,end,res):
    n=len(o)
    mean=ma_nb(c,p,False).ravel()
    std=mstd_nb(c,p,False,False,0).ravel()
    nxt=np.empty(n+1,np.int32)
    # Отдельная позиция на направление. Сигнал на закрытии бара выхода допустим.
    for side in range(2):
        for k in range(16):
            mult=(20+k)/10
            a0=n
            nxt[n]=n
            for i in range(n-1,-1,-1):
                if i+1<n and age[i]>=p and atr[i]>0 and seg[i+1]==seg[i]:
                    w=std[i]*mult
                    lo=l[i]<=mean[i]-w
                    hi=h[i]>=mean[i]+w
                    if lo!=hi and lo==(side==0):
                        a0=i+1
                nxt[i]=a0
            for s in range(S):
                for t in range(S):
                    a=a0
                    win=loss=both=unfinished=0
                    while a<n:
                        target=at[a,side,t]
                        stop=at[a,1-side,s]
                        b=min(stop,target)
                        if b==end[a]:
                            unfinished+=1
                            a=nxt[b]
                            continue
                        if target<stop:
                            win+=1
                        elif stop<target:
                            loss+=1
                        else:
                            direction=1 if side==0 else -1
                            entry=o[a]*direction
                            first=o[b]*direction
                            if first>=entry+atr[a-1]*((t+1)/10):
                                win+=1
                            elif first<=entry-atr[a-1]*((s+1)/10):
                                loss+=1
                            else:
                                both+=1
                        a=nxt[b]
                    if max(win,loss,both,unfinished)>=65535:
                        win=65535
                    res[side,k,s,t,0]=win
                    res[side,k,s,t,1]=loss
                    res[side,k,s,t,2]=both
                    res[side,k,s,t,3]=unfinished

@njit(parallel=True,cache=True)
def grid(o,h,l,c,atr,age,seg,at,end,res):
    for j in prange(res.shape[0]):
        one_period(j+12,o,h,l,c,atr,age,seg,at,end,res[j])

def evaluate(z,count=49):
    o,h,l,c,atr=[np.ascontiguousarray(z[key],dtype=np.float64) for key in ['open','high','low','close','atr']]
    age,seg=[np.ascontiguousarray(z[key],dtype=np.int32) for key in ['age','segment']]
    at,end=barriers(o,h,l,atr,seg)
    res=np.empty((count,2,16,S,S,4),np.uint16)
    grid(o,h,l,c.reshape(-1,1),atr,age,seg,at,end,res)
    return res

def main():
    start=time.time()
    print('VectorBT',vbt.__version__,flush=True)
    for name,raw in sources():
        z=prepare(raw)
        cut='2024-01-01'
        # В проверку переносится история для прогрева, но не открытая позиция.
        for part,x in [('fit',z[z.index<cut]),('test',z[z.index>=cut])]:
            file=OUT/f'{name}_{part}.npy'
            if file.exists():continue
            nper=int(os.getenv('BB_TEST_PERIODS','49'))
            if nper!=49 and name!='BR':return
            print(name,part,len(x),x.index.min(),x.index.max(),round(time.time()-start,1),flush=True)
            r=evaluate(x,nper)
            print('ready',r.shape,r.max(),round(time.time()-start,1),flush=True)
            assert r.max()<65535
            if nper==49:
                tmp=file.with_suffix('.tmp')
                with open(tmp,'wb') as f:np.save(f,r)
                tmp.replace(file)
            del r

if __name__=='__main__':main()

