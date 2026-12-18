from build9 import *
def read(s):return pd.read_csv(D/(s+'.csv'),dtype={'sym':str})
def main():
    e=read('events').sort_values(['buy','bar'])
    v=read('unique')
    q=read('trades')
    data=[]
    for tag in ['archive','factor']:
        f=v[(v.tag==tag)&v.bull]
        t=e[(e.tag==tag)&e.bull&(e.distinct==1)&(e.pull==1)].drop_duplicates(['sym','d0'])
        peak=f.d0.value_counts().index[0]
        for label,g in [('all',f),('early',f[f.stage=='early']),('late',f[f.stage=='late']),('triple',f[f.votes==3]),('other',f[f.votes!=3]),('shrink',f[f.progressive==1]),('retest',t),('retest_hit',t[t.levels>=2])]:
            for test,z in [('raw',g),('omit',g[g.d0!=peak]),('exSepOct',g[~g.d0.between('2024-09-24','2024-10-10')]),('omit25',g[~g.buy.str.startswith('2025')])]:
                p=z.groupby('d0')[['hit1','hit3','fast']].mean()
                data.append(dict(label=label,test=test,tag=tag,maxdate=peak,n=len(z),days=len(p),fast=z.fast.mean(),hit1=z.hit1.mean(),hit3=z.hit3.mean(),equal1=p.hit1.mean(),equal3=p.hit3.mean()))
    write(data,'clusters')
    print(pd.DataFrame(data).query("test in ['raw','omit']")[['tag','label','test','maxdate','n','days','fast','hit1','hit3','equal3']].round(3).to_string(index=False))
    rows=[]
    for (tag,start),u in q[q.label=='fixed'].groupby(['tag','start']):
        for (bull,stage),g in u.groupby(['bull','stage']):
            rows.append(dict(tag=tag,start=start,bull=bull,stage=stage,n=len(g),wins=(g.pnl>0).mean(),avgR=g.R.mean(),totalR=g.R.sum(),net=g.pnl.sum()))
    write(rows,'early_fills')
    print(pd.DataFrame(rows).query("stage=='early' or (start=='2023-01-01' and stage=='late')").round(2).to_string(index=False))
    print(v[(v.tag=='archive')&v.bull].groupby('d0').size().nlargest(4))
    print(e[(e.tag=='archive')&e.sym.isin(['300444','601966'])&(e.d0=='2024-09-30')][['sym','d0','buy','firstday','firstslot','bar','vr2','ar2','dist','distinct','entry','pivot','hit3','fast']].round(3))
    print(read('omit').query("label=='guard'")[['tag','start','test','net']])
    print(read('review').query("label=='contract' and clock=='normal' and end=='2026-07-31'")[['tag','start','streak','peak','recover','missing','open_n']])
    print(read('hour_sources').same.value_counts())
if __name__=='__main__':main()
