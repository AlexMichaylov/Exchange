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
OUT=Path(os.getenv('BB_RESULTS','grid_m5'))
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
    # Завершённая сигнальная свеча входит в ATR. Не смешиваем разные контракты.
    z['age']=z.groupby(roll.cumsum()).cumcount()
    tr=vbt.ATR.run(z.high.astype(float),z.low.astype(float),z.close.astype(float),window=14,ewm=False).tr.copy()
    tr.loc[roll]=(z.high-z.low).loc[roll]
    z['atr']=tr.rolling(14,min_periods=14).mean().where(z.age>=13)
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
    # Порядок событий: открытие раньше экстремумов той же свечи.
    # Конец контракта кодируется одинаковым недостижимым уровнем.
    for a in range(1,n):
        if not atr[a-1]>0 or seg[a]!=seg[a-1]:continue
        for side in range(2):
            direction=1 if side==0 else -1
            for j in range(S):
                b=at[a,side,j]
                if b==end[a]:
                    at[a,side,j]=2*b+1
                else:
                    gap=o[b]*direction>=o[a]*direction+atr[a-1]*((j+1)/10)
                    at[a,side,j]=2*b+int(not gap)
    return at,end

@njit(cache=True,nogil=True)
def simulate(signals,side,at,end,res):
    # Обрабатываем блоки уровней. Состояние позиции независимо в каждой ячейке.
    state=np.empty((12,S),np.int32)
    wins=np.empty_like(state)
    losses=np.empty_like(state)
    count=np.empty_like(state)
    opened=np.empty_like(state)
    for begin in range(0,S,12):
        width=min(12,S-begin)
        state.fill(0);wins.fill(0);losses.fill(0);count.fill(0);opened.fill(0)
        for i in range(len(signals)):
            a=signals[i]
            bound=2*end[a]
            enter=2*a
            for k in range(width):
                stop=at[a,1-side,begin+k]
                for t in range(S):
                    limit=at[a,side,t]
                    early=min(stop,limit)
                    free=state[k,t]<enter
                    state[k,t]=early if free else state[k,t]
                    wins[k,t]+=free & (limit<stop)
                    losses[k,t]+=free & (stop<limit)
                    count[k,t]+=free
                    opened[k,t]+=free & (early>=bound)
        for k in range(width):
            for t in range(S):
                res[begin+k,t,0]=wins[k,t]
                res[begin+k,t,1]=losses[k,t]
                res[begin+k,t,2]=count[k,t]-wins[k,t]-losses[k,t]-opened[k,t]
                res[begin+k,t,3]=opened[k,t]

@njit(cache=True,nogil=True)
def one_period(p,o,h,l,c,atr,age,seg,at,end,res):
    n=len(o)
    mean=ma_nb(c,p,False).ravel()
    std=mstd_nb(c,p,False,False,0).ravel()
    ids=np.empty((2,n),np.int32)
    for k in range(16):
        mult=(20+k)/10
        cnt=np.zeros(2,np.int64)
        for i in range(n-1):
            if age[i]>=p and atr[i]>0 and seg[i+1]==seg[i]:
                w=std[i]*mult
                lo=l[i]<=mean[i]-w
                hi=h[i]>=mean[i]+w
                if lo!=hi:
                    side=0 if lo else 1
                    ids[side,cnt[side]]=i+1
                    cnt[side]+=1
        for side in range(2):
            simulate(ids[side,:cnt[side]],side,at,end,res[side,k])

@njit(parallel=True,cache=True)
def grid(o,h,l,c,atr,age,seg,at,end,res):
    for j in prange(res.shape[0]):
        one_period(j+12,o,h,l,c,atr,age,seg,at,end,res[j])

def evaluate(z,count=49):
    o,h,l,c,atr=[np.ascontiguousarray(z[key],dtype=np.float64) for key in ['open','high','low','close','atr']]
    age,seg=[np.ascontiguousarray(z[key],dtype=np.int32) for key in ['age','segment']]
    at,end=barriers(o,h,l,atr,seg)
    res=np.empty((count,2,16,S,S,4),np.int32)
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
            assert r.min()>=0
            if nper==49:
                tmp=file.with_suffix('.tmp')
                with open(tmp,'wb') as f:np.save(f,r.astype(np.uint16) if r.max()<65535 else r)
                tmp.replace(file)
            del r

if __name__=='__main__':main()

