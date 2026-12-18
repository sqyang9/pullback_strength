from analyze import *
g=pd.read_csv(D/'pairs.csv',dtype={'code':str})
t=pd.read_csv(D/'trades.csv',dtype={'sym':str})
v=g[g.group=='仅原策略成交'].copy()
v['detail']=v.b_why
for r in v[v.b_why=='五根内未转强'].itertuples():
    day,o,h,l,c,vol,raw=load('archive',r.code)
    ds=dates(day).tolist()
    i,j=ds.index(r.breakout),ds.index(r.confirm)
    P=h[i-60:i].max()
    top=min(P/.95,c[i])
    up=[k for k in range(j+1,j+6) if c[k]>c[k-1]]
    assert not any(inside(c[k],P,c[i]) for k in up)
    desc='无收涨日' if not up else '收涨日仅低于下端'
    if any(c[k]>=top-1e-10 for k in up):desc='有收涨日触及或超过上限'
    v.at[r.Index,'detail']=desc
    assert min(l[j+1:j+6])>=P-1e-9
    if r.code in ('301018','688499','002092'):
        print(r.code,r.confirm,'band',P/.97,top,'C',c[j:j+6],'low',min(l[j+1:j+6]),'P',P)
v['cy']=v.confirm.str[:4]
v['big']=v.a_net>=3
v['loss']=v.a_net<0
tab=[]
for key,s in [('全期',v),*list(v.groupby('cy'))]:
    q=s.groupby(['b_why','detail']).agg(n=('a_net','size'),total=('a_net','sum'),big=('big','sum'),loss=('loss','sum')).reset_index()
    q['year']=key;tab.append(q)
d=pd.concat(tab);csv(d,'skipped')
csv(v,'skipped_detail')
(D/'skip_reasons.json').write_text(json.dumps(dict(zip(v.anchor,v.detail)),ensure_ascii=False),encoding='utf8')
matched=t.merge(g[['anchor','group']],on='anchor',validate='many_to_one')
matched['part']=np.select([
    matched['group'].eq('两者成交'),
    matched['group'].eq('仅转强成交'),
    matched.anchor.isin(v.loc[v.detail.eq('等待中跌破前高'),'anchor']),
    matched.anchor.isin(v.loc[v.detail.eq('有收涨日触及或超过上限'),'anchor'])],
    ['both','added','broken','above'],default='other')
matched['month']=matched.buy.str[:7]
monthly=matched.groupby(['month','rule']).agg(n=('net','size'),net=('net','sum'),g3=('gain3','sum')).reset_index()
csv(monthly,'by_month')
out=[]
for year,u in matched.groupby('year'):
    x=u[u.rule=='base'];y=u[u.rule=='base5']
    m={'year':year,'original':x.net.sum(),'wait':y.net.sum(),'diff':y.net.sum()-x.net.sum()}
    for part in ['both','added','broken','above','other']:
        xx=x[x.part==part];yy=y[y.part==part]
        m.update({part+'_a':len(xx),part+'_b':len(yy),part:yy.net.sum()-xx.net.sum()})
    assert np.isclose(m['diff'],sum(m[k] for k in ['both','added','broken','above','other']))
    out.append(m)
result=pd.DataFrame(out)
csv(result,'by_entry_year')
print(result[['year','diff','both_a','both_b','both','added','broken','above_a','above','other']].round(3).to_string(index=False))
print('2025 added winners',matched[matched.part.eq('added')].nlargest(3,'net')[['sym','name','buy','net']])
print(d[d.year.isin(['全期','2024','2025'])].to_string(index=False))
both=t[t.rule=='base'].merge(t[t.rule=='base5'],on='anchor',suffixes=('_a','_b'))
print('sign',pd.crosstab(both.net_a>0,both.net_b>0))
print('same exits',((both.sell_a==both.sell_b)&np.isclose(both.exit_a,both.exit_b)).sum())
print('cross-year', (both.year_a!=both.year_b).sum())
for name,u in t.groupby('rule'):
    print(name,u[u.year!=2025].net.sum(),u[u.year!=2025].net_pct.mean(),u.loc[(u.year!=2025)&(u.net>0),'net'].sum(),u.net_pct.mean())
    print(u.nlargest(5,'net')[['sym','name','net','width','buy','sell']].to_string(index=False))
    print('2025',u[u.year==2025].groupby(u.buy.str[:7]).net.agg(['size','sum']))
    print('Giveback',u[(u.net<0)&(u.peak_close_r>=3)].nlargest(4,'peak_close_r')[['sym','name','peak_close_r','buy','sell','net','reason']])
print('across',g.loc[(g.group=='两者成交') & ((g.a_net>0)!=(g.b_net>0))].to_string(index=False))
