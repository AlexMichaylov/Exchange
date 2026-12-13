import sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'optimization'))
from optimize import prepare,sources,vbt,np,pd
from replay import replay
def collect():
    records=[]
    data={}
    for sym,raw in sources():
        if sym.startswith('GH_'):break
        z=prepare(raw)
        z=z[z.index.year==2024].copy()
        bb=vbt.BBANDS.run(z.close.astype(float),window=15,alpha=2.2,ddof=0)
        z['mid']=bb.middle
        z['top']=bb.upper
        z['bot']=bb.lower
        # Не показываем полосы, в которых смешаны разные контракты.
        z.loc[z.age<14,['mid','top','bot']]=np.nan
        for side in [0,1]:
            for a,b,code,px,tp,sl,r in replay(z,side,15,2.2,2.3,5.5):
                a,b=int(a),int(b)
                assert a>=1 and z.contract.iloc[a-1]==z.contract.iloc[b]
                assert (z.low.iloc[a-1]<=z.bot.iloc[a-1] if side==0 else z.high.iloc[a-1]>=z.top.iloc[a-1])
                records.append(dict(sym=sym,contract=z.contract.iloc[a],side=['L','S'][side],a=a,b=b,bars=b-a+1,signal=z.index[a-1],start=z.index[a],end=z.index[b],entry=z.open.iloc[a],atr=z.atr.iloc[a-1],tp=tp,sl=sl,exit=px,result=['TP','SL','both','end'][int(code)],R=r))
        data[sym]=z[['open','high','low','close','top','mid','bot','contract','segment']]
    df=pd.DataFrame(records).sort_values(['sym','start','side']).reset_index(drop=True)
    assert len(df)>0
    assert np.allclose((df.entry-df.sl).abs()/df.atr,2.3)
    assert np.allclose((df.entry-df.tp).abs()/df.atr,5.5)
    print(len(df),(df.R>0).sum(),df.R.sum(),df.result.value_counts())
    print(pd.crosstab(df.sym,[df.side,df.result],margins=True))
    print(df.groupby('sym').bars.agg(['min','median','max']))
    return df,data
if __name__=='__main__':
    df,data=collect()
    df.to_csv(BASE/'recalculated_trades.csv.gz',index=False)
