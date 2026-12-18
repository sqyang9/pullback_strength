from replay import *
from stats import read,streak,dd
from journal import intent,evaluate,settle
from types import SimpleNamespace
from robust import trade_sets
def test_model():
    assert inside(100,97,102) and not inside(100,95,102)
    assert not inside(100,96,100)
    assert quote('slip',100,95.01,101,None,1)[0]=='slippage'
    bars=pd.DataFrame(dict(clock=['10:30','11:30'],open=[100,100],low=[97,80],close=[100,80]))
    assert quote('hour',100,96,102,bars,1)[0]=='fill'
    assert quote('hour',100,96,102,bars.iloc[:1],1)[0]=='missing_hour'
    bars.loc[0,'low']=95
    assert quote('hour',100,96,102,bars,1)[0]=='first_hour'
    assert streak([-1,-2,1,-1])==2 and dd([1,-3,1,-2])==4
    d=pd.DataFrame(dict(buy=['01','01','01','02','04'],sym=['A','B','C','B','B'],
        d0=['00']*5,d1=['00']*5,sell=[None,'03',None,'04','05'],status=['outside','fill','outside','fill','fill'],
        net=[np.nan,6,np.nan,2,1],cost40=[np.nan,5.9,np.nan,1.9,.9]))
    q=allocate(d)
    assert list(q.index)==[0,1,2,4] and q.loc[1,'capped']==2 and np.isclose(q.used.sum(),4/3)
    ts=('2026-12-11','2026-12-14')
    assert intent('保留','2026-12-11 16:30',*ts)=='保留'
    assert intent('放弃','2026-12-14 09:30',*ts)=='时间无效'
    assert intent('','',*ts)=='未记录'
    score=evaluate([dict(choice=s,status=t,base5=v) for s,t,v in [
        ('保留','完成',1),('放弃','完成',4),('放弃','完成',-2),('未记录','完成',9),
        ('放弃','未成交',0),('保留','等待完整窗口',None)]],'base5')
    assert score['delta']==-2 and score['paired']==4 and score['all_net']==12 and score['missed']==1
    print('PASS: limits, price, first-hour timing, exposure, de-duplication, journal pairing')

def verify(tag):
    o,a=read(tag)
    refs=dict(trade_sets(tag))
    start='2017' if tag=='archive' else '2024'
    for rule in RULES:
        x=refs[rule]
        x=x[(x.d1>=start)&(x.d1<=END)]
        got=o[(o.rule==rule)&(o.scenario=='open')&(o['fill']==1)&(o.d1>=start)]
        pair=x.merge(got,on=['sym','d0','d1','buy','sell'],validate='1:1')
        assert len(pair)==len(x)==len(got) and np.allclose(pair.net_x,pair.net_y)
        print(tag,rule,'opening replay',len(pair))
    exec1=pd.read_csv(ROOT/(tag+'_execution.csv'),dtype={'sym':str})
    for scenario in ('slip','hour'):
        limit=max(start,'2023') if scenario=='hour' else start
        x=exec1[(exec1.scenario==scenario)&exec1.d1.between(limit,END)]
        got=o[(o.rule=='combo5')&(o.scenario==scenario)&(o['fill']==1)&(o.d1>=limit)]
        pair=x.merge(got,on=['sym','d0','d1','buy','sell'],validate='1:1')
        assert len(pair)==len(x)==len(got) and np.allclose(pair.net_x,pair.net_y)
        print(tag,'matched first phase',scenario,len(pair))
    for (_,rule),g in o.groupby(['scenario','rule']):
        assert np.allclose(g.groupby('buy').weight.sum(),1.)
        assert (g.groupby('buy').used.sum()<=1+1e-9).all()
        assert not g.duplicated(['sym','buy']).any()
        assert (g.loc[g.status!='fill','used']==0).all()
    # Independent journal replay using only stored event identifiers, pivot and close.
    first=o[(o.rule=='base5')&(o.scenario=='slip')&(o.d1>=start)]
    other=o[(o.rule=='combo5')&(o.scenario=='slip')&(o.d1>=start)]
    z=first.merge(other,on=['sym','d0','d1','buy','decision'],validate='1:1')
    assert len(z)==len(first)==len(other)
    for r in z.itertuples():
        x=load(tag,r.sym)
        d=dates(x[0]).tolist()
        k=d.index(r.decision)
        s=SimpleNamespace(d0=r.d0,confirm=r.d1,pivot=r.pivot_x,close=x[4,k])
        res=settle(x,s,r.decision,r.buy)
        assert res['status'] in ('未成交','完成') and np.allclose([res['base5'],res['combo5']],[r.net_x,r.net_y])
    print(tag,'journal replay',len(z),'including skipped signals')
    if tag=='archive':
        for f,h in json.loads((ROOT/'frozen/sha256.json').read_text(encoding='utf8')).items():
            assert hashlib.sha256((ROOT/'frozen'/Path(f).name).read_bytes()).hexdigest()==h
            assert hashlib.sha256((ROOT.parent/f).read_bytes()).hexdigest()==h
        print('16 frozen inputs match original SHA256')
    r=pd.read_csv(HERE/'summary.csv')
    for table in ('annual','monthly','days','crowding'):
        sub=pd.read_csv(HERE/(table+'.csv'))
        fields=['source','start','rule','scenario']
        cols=['n','units','net','capped','big']
        s=sub.groupby(fields)[cols].sum()
        assert np.allclose(s,r.set_index(fields).sort_index()[cols],atol=1.e-6)
    print('Tables reconcile')
if __name__=='__main__':
    test_model()
    for t in ('archive','factor'):verify(t)
