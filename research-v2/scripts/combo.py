import pandas as pd, numpy as np, pickle, os, glob
BASE='/home/hatch/workspace/pullback-replication'
rng=np.random.default_rng(42)

mkt=pd.read_csv(f'{BASE}/trough2_market.csv',parse_dates=['date']).set_index('date')
def state(row):
    if pd.isna(row.mkt_dd250): return '未知'
    if row.mkt_dd250<-0.20: return '熊末深跌'
    if row.mkt_above60 and row.mkt_dd250>-0.10 and row.breadth60>0.5: return '强势'
    return '震荡'
mkt['state']=[state(r) for _,r in mkt.iterrows()]
print(mkt.state.value_counts())

def load_stock(sym):
    p=f'{BASE}/data/{sym}.pkl'
    if not os.path.exists(p): return None
    d=pickle.load(open(p,'rb')); kl=d['kline']
    if not kl: return None
    df=pd.DataFrame(kl); df['date']=pd.to_datetime(df['day'])
    for c in ['open','high','low','close','volume']: df[c]=df[c].astype(float)
    df=df.sort_values('date').drop_duplicates('date').reset_index(drop=True)
    fac=sorted([(pd.Timestamp(x['d']),float(x['f'])) for x in d['factor']])
    if fac:
        fd=np.array([x[0].value for x in fac]); fv=np.array([x[1] for x in fac])
        idx=np.searchsorted(fd,df['date'].values.astype('datetime64[ns]').astype(np.int64),side='right')-1
        f=np.where(idx>=0,fv[np.maximum(idx,0)],fv[0])
        for c in ['open','high','low','close']: df[c]=df[c].values/f
    return df[(df.close>0)&(df.volume>0)].reset_index(drop=True)

# platform balanced: recompute exit
plat=pd.read_csv(f'{BASE}/score_balanced.csv',parse_dates=['date'])
rows=[]
for _,s in plat.iterrows():
    df=load_stock(s.sym)
    if df is None: continue
    i=df.index[df.date==s.date]
    if len(i)==0: continue
    t1=i[0]; E=df.close[t1]; P=E*(1-s.width); maxc=E; exit_i=min(t1+60,len(df)-1)
    for k in range(t1+1,min(t1+61,len(df))):
        protect=max(P,0.85*maxc)
        if df.low[k]<=protect: exit_i=k; break
        maxc=max(maxc,df.close[k])
    rows.append(dict(sym=s.sym,form='平台',date=s.date,buy_date=s.date,exit_date=df.date[exit_i],r=s.r_trail))
plat2=pd.DataFrame(rows); print('plat',len(plat2),plat2.r.mean())

vcp=pd.read_csv(f'{BASE}/vcp_trades.csv',parse_dates=['date','exit_date'])
vcp=vcp[vcp.group=='strict_fixed'][['sym','date','exit_date','r']].copy(); vcp['form']='VCP'; vcp['buy_date']=vcp.date
tr=pd.read_csv(f'{BASE}/trough2_final_signals.csv',parse_dates=['date','buy_date','exit_date'])
tr=tr[['sym','date','buy_date','exit_date','r_trail']].rename(columns={'r_trail':'r'}); tr['form']='trough'
sig=pd.concat([plat2,vcp,tr],ignore_index=True).sort_values('buy_date')
print(sig.groupby('form').r.agg(['count','mean']))

# market state at buy_date (prior trading day info: use same-day close state is known at close; buy next day for trough/vcp approx; platform buy at T1 close -> use previous market row)
def get_state(d,lag=1):
    sub=mkt[mkt.index<=d]
    if len(sub)<=lag: return '未知'
    return sub.state.iloc[-1-lag] if lag else sub.state.iloc[-1]
sig['state']=[get_state(d,1) for d in sig.buy_date]

# RS features for platform & vcp (trough already has, recompute uniformly)
def rs_feat(sym,date):
    df=load_stock(sym)
    if df is None: return np.nan,np.nan
    df=df[df.date<=date].tail(130)
    if len(df)<70: return np.nan,np.nan
    idx=mkt['idx'].reindex(df.date).values
    rs=df.close.values/idx
    rs_dd60=rs[-1]/np.nanmax(rs[-60:])-1
    rs_ret60=rs[-1]/rs[-61]-1 if len(rs)>61 else np.nan
    return rs_dd60,rs_ret60
feats=[rs_feat(s.sym,s.date) for _,s in sig.iterrows()]
sig['rs_dd60']=[f[0] for f in feats]; sig['rs_ret60']=[f[1] for f in feats]
sig.to_csv(f'{BASE}/combo_signals.csv',index=False)

def stats(df):
    if len(df)==0: return dict(n=0)
    r=df.r.values
    # bootstrap by month
    df=df.copy(); df['ym']=df.buy_date.dt.to_period('M').astype(str)
    months=df.groupby('ym').r.apply(list).values
    boots=[]
    for _ in range(2000):
        pick=rng.choice(len(months),len(months),replace=True)
        vals=np.concatenate([months[i] for i in pick]); boots.append(vals.mean())
    # max consec losses by exit order
    rr=df.sort_values('exit_date').r.values; cur=mx=0
    for x in rr:
        cur=cur+1 if x<=0 else 0; mx=max(mx,cur)
    yrs=(df.buy_date.max()-df.buy_date.min()).days/365.25
    return dict(n=len(df),per_year=round(len(df)/max(yrs,1),1),R=round(r.mean(),2),
        ci=(round(np.percentile(boots,2.5),2),round(np.percentile(boots,97.5),2)),
        win=round((r>0).mean(),2),maxloss=mx,totalR=round(r.sum(),1))

print('\n== state x form ==')
for (st,f),g in sig.groupby(['state','form']): print(st,f,stats(g))
print('\n== each form all / 2017+ ==')
for f,g in sig.groupby('form'):
    print(f,stats(g),'2017+',stats(g[g.buy_date>='2017-01-01']))

print('\n== RS filter platform/VCP ==')
for f in ['平台','VCP']:
    g=sig[sig.form==f]
    for thr in [-0.05,-0.10,-0.15,-0.20]:
        h=g[g.rs_dd60>thr]; print(f,'rs_dd60>',thr,stats(h),'2017+',stats(h[h.buy_date>="2017-01-01"]) if len(h) else '')
    for q in [0.5,0.7]:
        thr=g.rs_ret60.quantile(q); h=g[g.rs_ret60>=thr]
        print(f,'rs_ret60 top',1-q,stats(h))

# combo variants
def dedupe(df):
    df=df.sort_values('buy_date'); kept=[]; open_until={}
    for _,s in df.iterrows():
        if s.sym in open_until and s.buy_date<=open_until[s.sym]: continue
        kept.append(s); open_until[s.sym]=s.exit_date
    return pd.DataFrame(kept)
def cap(df,ncap):
    df=df.sort_values('buy_date'); kept=[]; exits=[]
    for _,s in df.iterrows():
        exits=[e for e in exits if e>=s.buy_date]
        if len(exits)>=ncap: continue
        kept.append(s); exits.append(s.exit_date)
    return pd.DataFrame(kept)
def combo_stats(df,label):
    d=dedupe(df)
    for ncap in [None,10,5]:
        h=d if ncap is None else cap(d,ncap)
        h=h.sort_values('exit_date'); cum=h.r.cumsum(); dd=(cum-cum.cummax()).min()
        print(label,'cap',ncap,stats(h),'maxDD_R',round(dd,1),'2017+',stats(h[h.buy_date>="2017-01-01"]))
    return d
print('\n== combos ==')
combo_stats(sig,'三套全做')
switch=sig[((sig.form.isin(['平台','VCP']))&(sig.state!='熊末深跌'))|((sig.form=='trough')&(sig.state=='熊末深跌'))]
combo_stats(switch,'状态切换(平台/VCP非熊末+trough熊末)')
switch2=sig[((sig.form=='平台')&(sig.state=='强势'))|((sig.form=='VCP')&(sig.state.isin(['强势','震荡'])))|((sig.form=='trough')&(sig.state=='熊末深跌'))]
combo_stats(switch2,'状态切换严格')
for f in ['平台','VCP','trough']: combo_stats(sig[sig.form==f],f+'单套')
# yearly
d=cap(dedupe(sig),10); d['year']=d.buy_date.dt.year
print(d.groupby(['year','form']).r.agg(['count','sum']).round(1).to_string())
d.to_csv(f'{BASE}/combo_trades_cap10.csv',index=False)
sig.to_csv(f'{BASE}/combo_signals.csv',index=False)
