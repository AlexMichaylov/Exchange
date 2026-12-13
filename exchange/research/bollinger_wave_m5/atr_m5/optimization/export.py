"""Экспорт полного перебора по частям. Винрейт указан в процентах."""
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import os
ROOT=Path(os.getenv('BB_RESULTS','grid_m5'))
TARGET=Path(os.getenv('BB_EXPORT','full'))
TARGET.mkdir(exist_ok=True,parents=True)

def export(name,a,b):
    dest=TARGET/(name+'.parquet')
    tmp=dest.with_suffix('.tmp')
    if dest.exists() and pq.ParquetFile(dest).metadata.num_rows==5017600:return
    writer=None
    for start in range(0,49,4):
        stop=min(49,start+4)
        p,k,s,t=np.indices((stop-start,16,80,80),dtype=np.int16).reshape(4,-1)
        fields=dict(period=p+start+12,k=(k+20)/10,sl=(s+1)/10,tp=(t+1)/10)
        for label,ar in [('fit',a),('test',b)]:
            block=ar[start:stop]
            for d,side in enumerate(['L','S','LS']):
                vals=(block[:,d] if d<2 else np.add(block[:,0],block[:,1],dtype=np.int32)).reshape(-1,4)
                if d<2:
                    for j,metric in enumerate(['win','loss','both','open']):
                        fields[f'{label}_{side}_{metric}']=np.ascontiguousarray(vals[:,j])
                n=vals[:,0].astype(np.int32)+vals[:,1]+vals[:,2]
                wr=np.divide(vals[:,0]*100.,n,out=np.full(len(n),np.nan),where=n>0)
                fields[f'{label}_{side}_wr_pct']=np.round(wr,4).astype('float32')
        batch=pa.table(fields)
        if writer is None:writer=pq.ParquetWriter(tmp,batch.schema,compression='zstd',compression_level=1)
        writer.write_table(batch)
    writer.close()
    assert pq.ParquetFile(tmp).metadata.num_rows==5017600
    tmp.replace(dest)
if __name__=='__main__':
    for f in ROOT.glob('*_fit.npy'):
        sym=f.name[:-8]
        export(sym,np.load(f,mmap_mode='r'),np.load(ROOT/(sym+'_test.npy'),mmap_mode='r'))
