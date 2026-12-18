"""Independent research screener. No live order path, no production writes."""
from book import *
import json,argparse
def decide(candidates,held,mode):
    if mode not in ('joint','reserve'):raise ValueError('unknown mode')
    data=candidates[COLUMNS].copy()
    if data.empty:return []
    if data.duplicated('sym').any() or data.buy.nunique()!=1 or data.source.nunique()!=1:raise ValueError('need a single, unique candidate batch')
    if data[COLUMNS].isna().any().any() or not data.plan_width.between(.03,.05,inclusive='left').all():raise ValueError('missing features or invalid risk distance')
    if data.morning.nunique()!=1 or not data.morning.between(0,1).all():raise ValueError('invalid breadth')
    if len(held)>4:raise ValueError('over four positions')
    available=data[~data.sym.isin(held)].copy()
    n=len(available)
    strong=gate('joint',n,0,data.morning.iloc[0])
    slots=4-len(held)
    allowed=strong or (mode=='reserve' and len(held)<2)
    order=arrangement(list(available.itertuples()),'mix')
    indexes={r.sym:k+1 for k,r in enumerate(order)}
    for col,asc in [('plan_width',True),('rs60',False),('hour_ret',False)]:
        available[col+'_rank']=available[col].rank(method='average',ascending=asc)
    ranks=available.set_index('sym')
    out=[]
    for z in data.itertuples():
        rank=indexes.get(z.sym,0)
        state='held' if not rank else 'gate' if not allowed else 'full' if not slots else 'rank' if rank!=1 else 'attempt'
        sub=[float(ranks.at[z.sym,t+'_rank']) for t in ('plan_width','rs60','hour_ret')] if rank else []
        out.append(dict(id=z.Index,buy=z.buy,sym=z.sym,eligible=n,free=slots,strong=strong,decision=state,rank=rank,
            weight=(1 if strong else .5) if state=='attempt' else 0,sub=sub,plan_width=z.plan_width,rs60=z.rs60,hour_ret=z.hour_ret,morning=z.morning))
    return sorted(out,key=lambda r:(r['rank'] or 999,r['sym']))
def export():
    d=read_plans()
    d=d[(d.source=='archive')&(d.buy<=STUDY_END)]
    plan=pd.read_csv(D/'decisions.csv',dtype={'sym':str})
    plan=plan[(plan['style']=='H')&(plan.k==1)&plan.env.isin(['reserve','joint'])]
    syms=pd.read_csv(D.parents[3]/'pipeline/lists/stocks.csv',dtype=str)
    name=dict(zip(syms.raw.str.zfill(6),syms.name))
    hold={m:{} for m in ['joint','reserve']}
    check=plan.set_index(['env','id'])[['decision','rank','free','eligible']].to_dict('index')
    db=[];rows=[]
    for dt,g in d.groupby('buy'):
        info=dict(date=dt,up=g.morning.iloc[0],prev=g.m20_prev.iloc[0],n=int(g.covered.iloc[0]),stocks={})
        for mode in hold:
            held={s:h for s,h in hold[mode].items() if h>=dt}
            batch=decide(g,set(held),mode)
            info[mode]=dict(held=list(held),priority=[])
            for r in batch:
                key=(mode,r['id'])
                assert all(r[k]==v for k,v in check.pop(key).items()),key
                rows.append(dict(mode=mode,**r))
                info[mode]['priority'].append([r['sym'],r['rank'],r['decision'],r['weight'],r['sub']])
                v=d.loc[r['id']]
                factor=v.factor
                if r['decision']=='attempt' and v['fill']:
                    held[r['sym']]=v.sell_H
                assert len(held)<=4
                info['stocks'][r['sym']]=dict(name=name.get(r['sym'],'') or '',d0=v.d0,w=v.plan_width,rs=v.rs60,h=v.hour_ret,close=v.confirm/factor,p=v['pivot']/factor,top=min(v['pivot']/.95,v.ceiling)/factor,
                    status=v.status,buy=v.price/factor if v['fill'] else None,quote=v.quote/factor if np.isfinite(v.quote) else None,
                    sell=v.sell_H if v['fill'] else '',result=float(v.net_H),partial=bool(v.partial_H))
            hold[mode]=held
        db.append(info)
    assert not check
    csv(rows,'screen_audit')
    json_data=json.dumps(db,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    (D/'同批选股复盘.html').write_text((D/'viewer.tpl').read_text(encoding='utf-8').replace('__DATA__',json_data),encoding='utf8')
    print('independent screener matches decision logs',len(rows),len(db),'days')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--date')
    p.add_argument('--mode',choices=['joint','reserve'],default='joint')
    p.add_argument('--source',choices=['archive','factor'],default='factor')
    p.add_argument('--held',default='',help='Comma-separated tickers of positions not available for re-entry today')
    p.add_argument('--input',type=Path,default=D/'watch.csv')
    p.add_argument('--export',action='store_true')
    a=p.parse_args()
    if a.export:return export()
    if not a.date:p.error('provide --date YYYY-MM-DD or --export')
    x=pd.read_csv(a.input,dtype={'sym':str},usecols=COLUMNS)
    s=x[(x.buy==a.date)&(x.source==a.source)]
    held={v.strip().zfill(6) for v in a.held.split(',') if v.strip()}
    q=decide(s,held,a.mode)
    print(json.dumps(dict(date=a.date,source=a.source,mode=a.mode,held=sorted(held),candidates=q),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
