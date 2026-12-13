"""Независимая сверка по свечам и журнал сделок выбранных настроек."""
from optimize import sources,prepare,vbt,np,pd,Path,os
from analyze import read,TABLE,SIDES
from numba import njit

@njit(cache=True)
def direct(o,h,l,c,segment,d,signals,side,s,t):
    out=np.empty((len(signals),7))
    j=0
    free=0
    for i in signals:
        a=i+1
        if i<free or a>=len(c) or segment[a]!=segment[i]:continue
        loss=s*d[i]; gain=t*d[i]
        upper=o[a]+(gain if side==1 else loss)
        lower=o[a]-(loss if side==1 else gain)
        tp=upper if side==1 else lower
        sl=lower if side==1 else upper
        b=a
        while True:
            if o[b]>=upper or o[b]<=lower:
                code=0 if (o[b]-o[a])*side>0 else 1
                px=o[b]
                break
            up,down=h[b]>=upper,l[b]<=lower
            if up or down:
                if up and down:
                    code=2;px=sl
                elif up==(side==1):
                    code=0;px=tp
                else:
                    code=1;px=sl
                break
            if b==len(c)-1 or segment[b+1]!=segment[a]:
                code=3;px=c[b]
                break
            b+=1
        out[j,0]=a;out[j,1]=b;out[j,2]=code
        out[j,3]=px;out[j,4]=tp;out[j,5]=sl
        out[j,6]=side*(px-o[a])/loss
        j+=1
        free=b
    return out[:j]

def replay(z,side,p,k,s,t):
    bb=vbt.BBANDS.run(z.close.astype(float),window=int(p),alpha=float(k),ddof=0)
    lo=z.low<=bb.lower
    hi=z.high>=bb.upper
    hit=(lo & ~hi) if side==0 else (hi & ~lo)
    idx=np.flatnonzero(hit & (z.age>=p) & (z.atr>0))
    return direct(*(z[x].to_numpy(dtype=float) for x in ['open','high','low','close','segment','atr']),idx,1 if side==0 else -1,s,t)

def check(z,sym,part,configs):
    ar=read(sym,part)
    audit=[]
    logs=[]
    for label,side,p,k,s,t in configs:
        r=replay(z,side,p,k,s,t)
        actual=np.bincount(r[:,2].astype(int),minlength=4)
        ref=ar[int(p)-12,side,round(k*10)-20,round(s*10)-1,round(t*10)-1]
        assert np.array_equal(actual,ref),(sym,part,label,actual,ref)
        audit.append([sym,part,label,side,p,k,s,t,*actual])
        if label!='control':
            a,b=r[:,0].astype(int),r[:,1].astype(int)
            entry=z.open.to_numpy(dtype=np.float64)[a]
            logs.append(pd.DataFrame(dict(sample=sym,period=part,model=label,side=SIDES[side],entry_time=z.index[a],exit_time=z.index[b],
                result=np.take(['TP','SL','both','end'],r[:,2].astype(int)),entry=entry,exit=r[:,3],tp=r[:,4],sl=r[:,5],R=r[:,6],
                R_cost1bp=r[:,6]-0.0001*entry/np.abs(entry-r[:,5]))))
    return audit,logs

def main():
    best=pd.read_csv(TABLE/'best.csv')
    limits=pd.read_csv(TABLE/'limits.csv')
    cross=pd.read_csv(TABLE/'cross.csv') if (best['sample']=='MOEX16').any() else pd.DataFrame()
    import pyarrow as pa, pyarrow.parquet as pq
    audit=[];buckets=[];grouped=[];writer=None
    for sym,raw in sources():
        z=prepare(raw)
        cfg=[('control',d,*q) for d in [0,1] for q in [(12,2.,.1,.1),(60,3.5,8.,8.),(29,2.7,.3,7.9),(46,3.1,6.3,.4),(12,2.1,8.,.1),(60,3.4,.1,8.)]]
        for d in [0,1]:
            for model,p,k,s,t in [('base',20,2.,.5,.5),('old3',13,2.,3.,.1),('old8',15,2.2,8.,.1),('selected',15,2.2,2.3,5.5)]:
                cfg.append((model,d,p,k,s,t))
        for tag in ['MOEX16','GitHub']:
            if tag=='GitHub' and not sym.startswith('GH_'):continue
            for row in limits[(limits['sample']==tag)&(limits.side=='LS')&(limits.cap<8)].itertuples():
                for d in range(2):
                    cfg.append((tag+'_cap'+str(row.cap),d,row.period,row.k,row.sl,row.tp))
            for row in best[best['sample']==tag].itertuples():
                for d in range(2):
                    if row.side==SIDES[d] or row.side=='LS':
                        cfg.append((tag+('_joint' if row.side=='LS' else '_split'),d,row.period,row.k,row.sl,row.tp))
        if not sym.startswith('GH_'):
            for row in cross.itertuples():
                if row.bands_from!=row.levels_from:
                    for d in range(2):
                        cfg.append((f'cross_{row.bands_from}_{row.levels_from}',d,row.period,row.k,row.sl,row.tp))
        for row in best[best['sample']==sym].itertuples():
            for d in range(2):
                if row.side==SIDES[d] or row.side=='LS':
                    label='individual' if row.side=='LS' else 'individual_split'
                    cfg.append((label,d,row.period,row.k,row.sl,row.tp))
        for part,x in [('fit',z[z.index.year<2024]),('test',z[z.index.year>=2024])]:
            checks,detail=check(x,sym,part,cfg)
            audit.extend(checks)
            # Дополнительная сверка с классическим пробоем 0,5 ATR из первого теста.
            bb=vbt.BBANDS.run(x.close.astype(float),window=20,alpha=2.,ddof=0)
            lo=x.low<=bb.lower
            hi=x.high>=bb.upper
            for d in [0,1]:
                signals=np.flatnonzero((hi if d==0 else lo)&(hi!=lo)&(x.age>=20)&(x.atr>0))
                rr=direct(*(x[k].to_numpy(dtype=float) for k in ['open','high','low','close','segment','atr']),signals,1 if d==0 else -1,.5,.5)
                counts=np.bincount(rr[:,2].astype(int),minlength=4)
                ref=read(sym,part)[8,1-d,0,4,4]
                assert np.array_equal(counts,ref[[1,0,2,3]])
                audit.append([sym,part,'breakout',d,20,2.,.5,.5,*counts])
            source='GitHub' if sym.startswith('GH_') else 'MOEX16'
            for v in detail:
                if not len(v):continue
                v['source']=source
                model=v.model.iloc[0];side=v.side.iloc[0]
                u=v.result=='end'
                both=v.result=='both'
                n=len(v);w=int((v.R>0).sum())
                buckets.append([source,part,model,sym,side,n,w,int((v.R_cost1bp>0).sum()),v.R.sum(),v.R_cost1bp.sum(),u.sum(),v.loc[u,'R'].sum(),both.sum(),(v.result=='TP').sum(),(v.result=='SL').sum()])
                table=pa.Table.from_pandas(v,preserve_index=False)
                if writer is None:writer=pq.ParquetWriter(TABLE/'trades.parquet',table.schema,compression='zstd')
                writer.write_table(table.cast(writer.schema))
            del detail
        print(sym,len(audit),flush=True)
    writer.close()
    pd.DataFrame(audit,columns='sample part model dir period k sl tp win loss both open'.split()).to_csv(TABLE/'audit.csv',index=False)
    m=pd.DataFrame(buckets,columns='source part model sample side N wins wins_net sum_R net_sum_R forced forced_R both tp sl'.split())
    for fname,keys in [('markets',['sample']),('replay',['side']),('summary',[])]:
        g=m.groupby(['source','part','model']+keys).sum(numeric_only=True).reset_index()
        g['wr']=100*g.wins/g.N
        g['wr_net']=100*g.wins_net/g.N
        g['wr_max']=100*(g.wins+g.both)/g.N
        g['mean_R']=g.sum_R/g.N
        g['net_R']=g.net_sum_R/g.N
        g.to_csv(TABLE/(fname+'.csv'),index=False,float_format='%.9g')
if __name__=='__main__':main()

