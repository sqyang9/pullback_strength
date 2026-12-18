"""Final validation. Writes only research manifest in this directory."""
from screen4 import *
from build4 import protected
import re
def checks():
    p=read_plans()
    w=pd.read_csv(D/'watch.csv',dtype={'sym':str})
    # Selection is invariant when future fields are missing or replaced by nonsense.
    g=w[(w.source=='archive')&(w.buy=='2023-02-09')]
    assert decide(g,set(),'joint')[0]['sym']=='603083'
    assert decide(g,set(),'joint')==decide(g.assign(fill=0,net_H=-123),set(),'joint')
    assert not any(k['decision']=='attempt' for k in decide(g,{'s1','s2','s3','s4'},'reserve'))
    assert decide(g.iloc[:1],set(),'reserve')[0]['weight']==.5
    assert decide(g.iloc[:1],set(),'joint')[0]['weight']==0
    assert decide(g.iloc[:1],{'s1','s2'},'reserve')[0]['weight']==0
    a=pd.read_csv(D/'attempts.csv',dtype={'sym':str})
    summary=pd.read_csv(D/'summary.csv')
    assert len(summary)==100 and not summary.profit.any() and summary.experience.sum()==11
    # No order placed from a future slot, budget not refilled retrospectively.
    fields=['env','ranker','style','k']
    for key,g in a.groupby(fields):
        assert g.groupby('buy').weight.sum().max()<=1
        assert g.groupby('buy').sym.nunique().max()<=key[-1]
        held={}
        for x in g.sort_values('buy').itertuples():
            held={s:dt for s,dt in held.items() if dt>=x.buy}
            assert x.sym not in held
            if x.fill:held[x.sym]=x.sell
            assert len(held)<=4
        filt=summary.set_index(fields).loc[key]
        assert np.isclose(g.net.sum(),filt.net) and g['fill'].sum()==filt.n
    assert len(pd.read_csv(D/'screen_audit.csv'))==1916
    audit=json.loads((D/'independent/audit.json').read_text(encoding='utf-8'))
    assert audit['issues']==0 and audit['sha256']==hashlib.sha256((D/'plans.csv').read_bytes()).hexdigest()
    path=pd.read_csv(D/'daily_path.csv')
    for k,expect,months in [('reserve',51.1711,22),('joint',45.2964,21)]:
        v=path[path.env==k]
        assert abs(v.daily.sum()-expect)<.0001 and abs(v.realized.sum()-expect)<.0001
        assert (v.groupby(v.date.str[:7]).daily.sum()>0).sum()==months
    for d in D.glob('*.md'):
        for link in re.findall(r'\]\(([^)]+)\)',d.read_text(encoding='utf-8')):
            if not link.startswith('http'):assert (D/link).is_file(),link
    protected()
    manifest={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in D.iterdir() if f.suffix in ('.py','.csv','.png','.html','.tpl','.cjs')}
    (D/'checksums.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    print('PASS: all 100 budget and position constraints, screener, paths, originals and local links.',len(manifest))
if __name__=='__main__':checks()
