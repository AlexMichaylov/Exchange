"""Графики 10 сделок для каждого ряда из collect.py. Python 3.11, Pillow."""
from pathlib import Path
import math, itertools, io, os, json, base64, csv, sys
from functools import lru_cache
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
SCALE=2
W,H=1440,938
ink='#172c44'; faint='#556a80'; grid='#e1e9f1'; up='#007d65'; down='#bd3d4d'
blue='#1559ba'; purple='#7052ad'; band='#eceafd'; line='#8c82cb'; gold='#fff0c1'
def number(v,dec=None):
    if dec is None:dec=2 if abs(v)>1000 else 5 if abs(v)>=10 else (5 if abs(v)>=.1 else 7)
    return f'{v:.{dec}f}'.rstrip('0').rstrip('.').replace('.',',')
def rr(v):return f'{v:+.3f}'.replace('.',',')+' R'
def dt(v):return v.strftime('%d.%m %H:%M')
def kind(row):
    return {'SL':'Стоп','TP':'Цель','end':'Конец года' if row.end.date()==pd.Timestamp('2024-12-30').date() else 'Смена контракта','both':'Двойное касание'}[row.result]
def side(row):return 'Покупка' if row.side=='L' else 'Продажа'
def select(df):
    # Максимальное покрытие способов выхода, затем близость дат к центрам пяти частей года.
    keep=[]
    for (_,direction),g in df.groupby(['sym','side']):
        g=g.sort_values('start')
        types=list(g.result.unique())
        names=[1<<types.index(i) for i in g.result]
        dates=(g.start.dt.dayofyear.to_numpy()-.5)/366
        states={(0,0):(0,())}
        for idx,stamp,bit in zip(g.index,dates,names):
            for (sz,mask),(score,seq) in list(states.items()):
                if sz>=5:continue
                key=(sz+1,mask|bit)
                item=(score+(stamp-(sz+.5)/5)**2,seq+(idx,))
                if key not in states or states[key]>item:states[key]=item
        keep.extend(states[5,(1<<len(types))-1][1])
    out=df.loc[keep].sort_values(['sym','start','side']).copy()
    out['no']=out.groupby('sym').cumcount()+1
    assert len(out)==160 and out.index.is_unique and (out.groupby(['sym','side']).size()==5).all()
    return out

@lru_cache(None)
def font(size,bold):
    for family in [('segoeui.ttf','segoeuib.ttf'),('DejaVuSans.ttf','DejaVuSans-Bold.ttf')]:
        try:return ImageFont.truetype(family[int(bold)],int(size*SCALE))
        except OSError:pass
    raise OSError('Install Segoe UI or DejaVu Sans')
def chart(row,z):
    a,b=int(row.a),int(row.b)
    good=row.R>0
    islong=row.side=='L'
    col=up if good else down
    i0,i1=np.flatnonzero(z.segment.to_numpy()==z.segment.iloc[a])[[0,-1]]
    im=Image.new('RGB',(W*SCALE,H*SCALE),'white')
    d=ImageDraw.Draw(im)
    def xy(x,y):return round(x*SCALE),round(y*SCALE)
    def txt(x,y,s,size=17,fill=ink,bold=False,anchor='lm'):
        d.text(xy(x,y),str(s),font=font(size,bold),fill=fill,anchor=anchor)
    def seg(x,y,r,t,color=grid,w=1):
        d.line([xy(x,y),xy(r,t)],fill=color,width=max(1,round(w*SCALE)))
    def rect(x,y,r,t,color):
        d.rectangle([xy(x,y),xy(r,t)],fill=color)
    def dash(x,y,r,color,w=1.5):
        for u in np.arange(x,r,10):seg(u,y,min(r,u+6),y,color,w)
    def circle(x,y,rad,color):
        d.ellipse([xy(x-rad,y-rad),xy(x+rad,y+rad)],fill=color,outline='white',width=2*SCALE)
    def cross(x,y):
        for clr,w in [('white',7),(ink,3.8)]:
            for m in (-1,1):seg(x-7,y-m*7,x+7,y+m*7,clr,w)
    def poly(xx,yy,clr,w=1.5):
        points=[xy(u,v) for u,v in zip(xx,yy) if np.isfinite(v)]
        if len(points)>1:d.line(points,fill=clr,width=round(w*SCALE))
    def ribbon(xx,top,bot):
        ok=np.isfinite(top)&np.isfinite(bot)
        if ok.sum()>1:
            upper=[xy(i,j) for i,j in zip(xx[ok],top[ok])]
            lower=[xy(i,j) for i,j in zip(xx[ok],bot[ok])]
            d.polygon(upper+lower[::-1],fill=band)
    rect(0,0,W,6,blue)
    txt(40,42,row.sym+'   /   '+side(row),31,ink,True)
    txt(40,81,f'{row.contract}    ·    {dt(row.start)}  —  {dt(row.end)}    ·    2024, МСК',18,faint)
    txt(1400,36,'MOEX    /    M5      •      '+f'{row.no:02d} / 10',18,blue,True,'rm')
    txt(1400,78,'Боллинджер  15  /  2,2σ      ·      ATR(14)  M5   '+number(row.atr),18,faint,False,'rm')
    rect(36,109,1404,194,'#f1f5fa')
    for x,label,value,color in [(54,'Вход',number(row.entry),blue),(313,'Стоп   ·   2,3 ATR',number(row.sl),down),(589,'Цель   ·   5,5 ATR',number(row.tp),up),(860,'Выход   ·   '+kind(row).lower(),number(row.exit),ink),(1200,'До расходов',rr(row.R),col)]:
        txt(x,132,label,16,faint)
        txt(x,166,value,23,color,True)
    txt(40,225,'Вся сделка',21,ink,True)
    txt(186,226,f'{int(row.bars):,}'.replace(',',' ')+' свечей M5',17,faint)
    for x,color,word in [(742,ink,'Закрытие'),(910,line,'Полосы'),(1050,blue,'Вход'),(1162,up,'Цель'),(1270,down,'Стоп')]:
        seg(x,226,x+28,226,color,3);txt(x+37,226,word,16,faint)
    def draw_part(l,r,L,T,R,B,mode):
        part=z.iloc[l:r+1]
        xs=np.arange(l,r+1)
        step=(R-L)/len(xs)
        X=lambda u:L+(u-l+.5)*step
        xx=X(xs)
        op,hi,lo,cl,top,mid,bot=[part[k].to_numpy(dtype=float) for k in ['open','high','low','close','top','mid','bot']]
        low=np.nanmin([lo,bot]);high=np.nanmax([hi,top])
        if mode==0:
            high=max(high,row.sl,row.tp);low=min(low,row.sl,row.tp)
        pad=max((high-low)*.085,high*1e-8)
        low-=pad;high+=pad
        Y=lambda p:B-(p-low)/(high-low)*(B-T)
        # Для длинных сделок верхняя панель показывает огибающую полос и все закрытия.
        if mode==0 and len(xs)>1200:
            bins=np.floor(xx-L).astype(int)
            ix=np.r_[0,np.flatnonzero(np.diff(bins))+1]
            ribbon(xx[ix],Y(np.fmax.reduceat(top,ix)),Y(np.fmin.reduceat(bot,ix)))
        else:ribbon(xx,Y(top),Y(bot))
        ticks=np.linspace(low+pad*.65,high-pad*.65,5)
        precision=max(0,min(9,1-int(np.floor(np.log10((high-low)/4)))))
        for value in ticks:
            y=Y(value)
            seg(L,y,R,y)
            txt(L-9,y,number(value,max(1,precision)),15,faint,False,'rm')
        for q in np.unique(np.linspace(l,r,6 if mode==0 else 4,dtype=int)):
            x=X(q);seg(x,T,x,B,grid)
            txt(x,B+19,dt(z.index[q]),15,faint,False,'mm')
        if mode==0:
            if len(xs)<1200:
                poly(xx,Y(top),line,1);poly(xx,Y(bot),line,1)
            else:
                poly(xx[ix],Y(np.fmax.reduceat(top,ix)),line,1)
                poly(xx[ix],Y(np.fmin.reduceat(bot,ix)),line,1)
            poly(xx,Y(cl),ink,1.3)
            lastlabel=T-16
            for value,color,label in sorted([(row.sl,down,'Стоп'),(row.tp,up,'Цель'),(row.entry,blue,'Вход')],reverse=True):
                y=Y(value)
                dash(X(a),y,max(X(b),X(a)+1),color,1.8)
                if X(b)<R-3:seg(X(b),y,R,y,color,.7)
                lastlabel=max(y,lastlabel+17)
                txt(R+8,lastlabel,label,15,color,True)
            circle(X(a),Y(row.entry),6.5,blue)
            cross(X(b),Y(row.exit))
        else:
            if mode==1:
                rect(X(a-1)-step*.5,T,X(a-1)+step*.5,B,'#fff0c1')
            poly(xx,Y(top),purple,1.6);poly(xx,Y(bot),purple,1.6);poly(xx,Y(mid),'#8f88b4',1.25)
            for k,x in enumerate(xx):
                clr=up if cl[k]>=op[k] else down
                seg(x,Y(hi[k]),x,Y(lo[k]),clr,1.25)
                yc,yo=sorted((Y(op[k]),Y(cl[k])))
                rect(x-step*.29,yc,x+step*.29,max(yo,yc+1),clr)
            if mode==1:
                dash(X(a),Y(row.entry),R,blue)
                circle(X(a),Y(row.entry),6.2,blue)
                touch=z.low.iloc[a-1] if islong else z.high.iloc[a-1]
                xx0=X(a-1);yy=Y(touch)
                seg(xx0-5,yy,xx0+5,yy,'#a55b00',2.8)
            else:
                val={'TP':row.tp,'SL':row.sl,'both':row.sl,'end':row.exit}[row.result]
                if low<=val<=high:dash(L,Y(val),X(b),col)
                cross(X(b),Y(row.exit))
    draw_part(max(i0,a-16),min(i1,b+9),118,254,1331,493,0)
    seg(38,543,1402,543)
    txt(40,573,'Касание и вход',21,ink,True)
    txt(676,574,dt(row.start),17,blue,True,'rm')
    txt(749,573,'Выход   /   '+kind(row),21,ink,True)
    txt(1396,574,dt(row.end),17,ink,True,'rm')
    draw_part(max(i0,a-31),min(i1,a+16),113,605,663,830,1)
    draw_part(max(i0,b-32),min(i1,b+15),823,605,1374,830,2)
    seg(721,568,721,863)
    rect(40,885,56,901,gold);txt(68,893,'Сигнальная свеча',16,faint)
    circle(273,894,6,blue);txt(289,893,'Вход на открытии',16,faint)
    cross(492,894);txt(510,893,'Выход',16,faint)
    txt(1402,894,'Время начала свечи  ·  перерывы в торгах сжаты',16,faint,False,'rm')
    img=im.resize((W,H),Image.Resampling.LANCZOS)
    buf=io.BytesIO()
    img.quantize(160,method=Image.Quantize.MEDIANCUT,dither=Image.Dither.NONE).save(buf,format='PNG',optimize=True)
    return buf.getvalue()

