from replay import *
from hour_exit import calc
from score import csv,assess
def run():
    df=pd.read_csv(D/'morning_trades.csv',dtype={'sym':str})
    full=df[df.source.eq('archive')].copy()
    rows=[]
    for sym,g in full.groupby('sym'):
        x=load('archive',sym)
        bars,good,dry,matched=aligned(x,readhour(sym,nday('2026-12-11')),Counter())
        for q in g[g['style'].isin(['base','delay','slip20'])].itertuples(index=False):
            b=np.searchsorted(x[0],nday(q.buy))
            end=np.searchsorted(x[0],nday(q.d1))+60
            slip=.002 if q.style=='slip20' else .001
            p=q.pivot
            e=bars[4*b+q.t,0]*(1+slip)
            assert abs(e-q.price)<1e-7
            assert good[4*b:4*b+q.t].all() and bars[4*b:4*b+q.t,2].min()>=p-1e-7
            # Restore exact P from the frozen breakout window, including corporate actions.
            i=np.searchsorted(x[0],nday(q.d0))
            p=x[2,i-60:i].max()
            assert abs(p-q.pivot)<1e-7
            u,y,why,missing,left=calc(x,b,end,q.t,p,e,bars,'H')
            net=(y*(1-slip)-1.002*e)/(e-p)
            rows.append(dict(q._asdict(),price=e,style='H_'+q.style,sell=str(np.datetime64(int(x[0,u]),'D')),hold=u-b+1,
                             net=net,stress=net-.002/q.width,partial=left<1,reason=why,clean=q.clean and matched[b:u+1].all(),proceeds=y*(1-slip)))
    allp=pd.DataFrame(rows)
    pair=allp[allp['style']=='H_base'].merge(full[full['style']=='H'],on=['sym','d0','buy','sell'],validate='1:1')
    assert len(pair)==855 and np.allclose(pair.net_x,pair.net_y)
    stats=[]
    for style,g in allp.groupby('style'):
        m,_=assess(g,2023);stats.append(dict(style=style,**m))
    csv(stats,'morning_delay')
    print(pd.DataFrame(stats)[['style','n','net','win','ex25','avg','cost40','ex25stress','days','streak','lower','upper']].round(4).to_string(index=False))
    main=allp[allp['style']=='H_base'].copy()
    daily=main.groupby('buy').net.agg(['size','sum','mean']).reset_index()
    csv(daily,'morning_batches')
    print(daily.nlargest(4,'sum'))
    print('partial',main.partial.sum(),'wins',(main.net>0).sum(),'avg win/loss',main.loc[main.net>0,'net'].mean(),main.loc[main.net<0,'net'].mean())
    print('day best',main[main.buy=='2024-10-14'].net.gt(0).sum())
    for d in [df,allp]:
        u=d.sort_values(['sym','buy'])
        print('overlaps',sum(u.groupby(['source','sym','style']).sell.shift()>=u.buy))
    sizes=main.groupby('buy').sym.transform('size')
    for key,s in [('1',sizes==1),('2',sizes==2),('3-4',sizes.between(3,4)),('5+',sizes>=5)]:
        g=main[s]
        print(key,len(g),g.buy.nunique(),g.net.sum(),g[~g.buy.str.startswith('2025')].net.sum(),(g.net>0).mean())
    print('complete',main.clean.sum(),main[main.clean&~main.buy.str.startswith('2025')].net.sum())
    a=main.groupby(main.buy.str[:4]).net.sum()
    assert round(a.sum(),2)==98.07
    assert not main.duplicated(['sym','buy']).any()
    # Artificial paths to protect T+1 and intrabar ordering.
    x=np.ones((7,4))*100
    x[2,:]=104;x[3,:]=98
    bars=np.tile([100.,103.,97.,100.,100.],(16,1))
    bars[0,2]=90 # a low before a later entry cannot trigger its stop
    bars[1,1]=110 # a target hit during the purchase session may not be sold
    bars[4,:4]=[100,106,95,99] # stop first on an ambiguous bar
    k,r,why,_,left=calc(x,0,3,1,96,100,bars,'H')
    assert k==1 and left==1 and r==96
    bars[4,2]=98;bars[5,2]=95
    k,r,why,_,left=calc(x,0,3,1,96,100,bars,'H')
    assert k==1 and abs(r-(104*2+96)/3)<1e-10
    bars[1,2]=94;x[1,1]=93
    k,r,why,_,left=calc(x,0,3,1,96,100,bars,'H')
    assert k==1 and why=='entry_break' and r==93
    print('PASS')
if __name__=='__main__':run()
