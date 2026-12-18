from verify6 import *
def read(file):return pd.read_csv(D/(file+'.csv'),dtype={'sym':str}).fillna('')
def review():
    eng=Test()
    aa,ll,bb,zz=[read('final_'+f) for f in ['trades','sales','decisions','equity']]
    summary=[];runners=[];pairs=[];tests6=[];largest=[]
    for name in focus:
        cfg=variants[name];a=aa[aa.label==name];l=ll[ll.label==name];b=bb[bb.label==name];z=zz[zz.label==name]
        agg=a.groupby('buy').initial_risk.sum()
        assert agg.max()<=3000.01
        assert a.debit.max()<=75000.01 and a.qty.mod(100).sum()==0
        assert ((a.entry-a.stop)/a.entry).between(.03,.05,inclusive='left').all()
        assert (l.day>l.buy).all()
        assert (l.qty%100==0).all()
        assert (l.left>=0).all()
        assert not ((l.left>0)&(l.qty<200)&l.sym.str.startswith('688')).any()
        cash=z.day.map(l.groupby('day').credit.sum()).fillna(0)-z.day.map(a.groupby('buy').debit.sum()).fillna(0)
        assert np.allclose(CASH+cash.cumsum(),z.cash,rtol=0,atol=.001)
        for q in a.itertuples():
            sales=l[(l.sym==q.sym)&(l.buy==q.buy)]
            if q.sold:
                assert abs(sales.credit.sum()-q.debit-q.pnl)<.001 and sales.qty.sum()==q.qty
            assert q.qty>=minlot(q.sym)
            if q.gap!='' and cfg['mode']!='old':assert float(q.gap)>=5
            if not q.stub or not q.sold:continue
            ix=sales[sales.left==100].iloc[0]
            other=(ix.qty+100)*ix.price
            impact=sales.iloc[-1].credit+ix.credit-(other-fee(other))
            x,_,_,_=eng.data[q.sym]
            held=np.searchsorted(x[0],nday(q.sold))-np.searchsorted(x[0],nday(q.buy))
            duration=np.searchsorted(x[0],nday(q.sold))-np.searchsorted(x[0],nday(q.stub))
            runners.append(dict(label=name,sym=q.sym,buy=q.buy,stub=q.stub,stage=ix.reason,closed=q.sold,days=duration,total=held,impact=impact))
        for row in b[b.status=='full'].drop_duplicates('buy').itertuples():
            if not row.holdings:continue
            entries={s:float(v) for s,v in [p.split('=') for p in row.holdings.split(',')]}
            old=min(entries,key=entries.get)
            di=eng.idays[row.buy]
            if eng.cal[di+5]>END:continue
            def forward(s):
                x,h,_,_=eng.data[s]
                j=np.searchsorted(x[0],eng.ds[di]);k=np.searchsorted(x[0],eng.ds[di+5])
                if k>=len(x[0]) or x[0,k]!=eng.ds[di+5] or not np.isfinite(h[j,1,0]):return np.nan
                return x[4,k]/h[j,1,0]-1
            rnew=forward(row.sym);rold=forward(old)
            pairs.append(dict(label=name,date=row.buy,new=row.sym,old=old,score=row.score,weakest=row.weakest,stronger=row.stronger,new5=rnew,old5=rold,lift=rnew-rold))
        summary.append(dict(label=name,n=len(a),maxday=agg.max(),maxdebit=a.debit.max(),cashmin=z.cash.min(),n_stub=sum(a.stub!=''),full_days=b[b.status=='full'].buy.nunique(),exits=len(l),fallback=sum(a.fallback>0)))
        z=z.copy();z['month']=z.day.str[:7]
        m=z.groupby('month').change.sum().to_frame()
        m['trades']=a.groupby(a.buy.str[:7]).size();m['days']=a.groupby(a.buy.str[:7]).buy.nunique()
        tests6.append(m.fillna(0).reset_index().assign(label=name))
    for name,x in [('stub',runners),('pairs',pairs),('audit',summary),('monthly',pd.concat(tests6))]:write(x,name)
    v=pd.DataFrame(runners)
    print(v.groupby(['label','stage']).impact.agg(['size','sum','median','max','min']).round(1).to_string())
    g=pd.DataFrame(pairs).dropna();g['better']=g.lift>0
    print(g[g.label.isin(['plain','soft','weak'])].groupby(['label','stronger']).agg(n=('lift','size'),avg=('lift','mean'),median=('lift','median'),beat=('better','mean')).round(4))
    print(pd.DataFrame(summary).round(2))
    print(v[v.label=='soft'].sort_values('impact').iloc[[0,-1]])
    protected()
if __name__=='__main__':review()
