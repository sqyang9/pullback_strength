"""Assertions for boundaries, path assumptions, matched anchors and data integrity."""
import sys,hashlib,json
from signals import D,S,np,pd
from simulate import inside,simulate
from metrics import ci,clean
from robust import trade_sets
def check():
    assert inside(100,97,101) and not inside(100,95,101)
    assert not inside(100,96,100) and not inside(100,95.00000000000001,101)
    a=np.ones((7,6))*100.
    a[2,:]=102
    a[3,:]=98
    a[3,0]=95
    a[1,1]=92
    t=simulate(a,0,5,96)
    assert t['sell']==1 and t['gross']==-2
    a[3,0]=98
    a[2,1]=110
    a[3,1]=91
    t=simulate(a,0,5,96,'combo')
    assert t['gross']==-2 and t['sell']==1
    a[2,1]=a[3,1]=a[4,1]=a[1,1]=90
    a[1,2]=89
    t=simulate(a,0,5,96)
    assert t['sell']==2 and t['gross']==-2.75 and t['delay']==1
    a[1:5,:]=100
    a[2,1]=a[4,1]=110
    a[3,2]=98
    t=simulate(a,0,5,96,'combo')
    assert t['gross']==1 and t['sell']==2 and t['reason']=='trail'
    for f,h in json.loads((S/'sha256.json').read_text(encoding='utf8')).items():
        assert hashlib.sha256((S/(S/f).name).read_bytes()).hexdigest()==h
    for tag in ['archive','factor']:
        tx=pd.read_parquet(D/(tag+'_trades.parquet'))
        assert (tx.d1<tx.buy).all() and (tx.buy<tx.sell).all()
        for key,d in trade_sets(tag):
            assert len(d)==len(d.drop_duplicates(['sym','d0']))
            if 'fee' in d: assert (1/d.fee).round(12).between(.03,.05,inclusive='left').all()
        for name in ['','_turn','_broad']:
            r=pd.read_csv(D/(tag+name+'_summary.csv'))
            assert not r.pass_gate.any()
    print('PASS: boundaries, T+1, gap, locked bar, ambiguous bar, partial, frozen checksums, dates and stability gates')
def anchor():
    # Attribute zero to a skipped setup; use exactly the same calendar anchors for all rules.
    e=pd.read_parquet(D/'archive_events.parquet')
    ref=pd.read_parquet(S/'signals_fixed.parquet')
    ref=ref[ref.strict & (ref.bars_avail==60) & (ref.d1>='2017')]
    cols=['sym','d0','d1']
    match=ref[cols].copy()
    for key,d in trade_sets('archive'):
        if key not in ('base','base5','combo5'): continue
        tmp=d[cols+['buy','net']].rename(columns={'buy':'buy_'+key,'net':key})
        match=match.merge(tmp,on=cols,how='left',validate='1:1')
    match.to_csv(D/'common_anchors.csv',index=False)
    for rule in ('base5','combo5'):
        z=match[['base',rule]].fillna(0.)
        delta=pd.DataFrame({'net':z[rule]-z.base,'buy':match.d1})
        print(rule,'anchors',len(z),'avg_base',z.base.mean(),'avg',z[rule].mean(),'delta',delta.net.mean(),'monthCI',ci(delta),'blockCI',ci(delta,3))
        print('baseline big',sum(z.base>=3),'retained entry',sum((z.base>=3)&match[rule].notna()),'retained big',sum((z.base>=3)&(z[rule]>=3)),'other big',sum((z.base<3)&(z[rule]>=3)))
if __name__=='__main__':
    check()
    anchor()
