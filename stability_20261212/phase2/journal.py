"""Read saved decisions and independently settle mature paper events. Never edit a decision."""
from pathlib import Path
import re,json,sys
from functools import lru_cache
import pandas as pd
import numpy as np
from replay import HERE,ROOT,decision,path,dates

A=ROOT.parent
sys.path.insert(0,str(A/'src'))
import d50_fix_price_base as model
COL='主观选择_保留或放弃'
WHEN='事前记录时间'

def intent(choice,when,cut,asof):
    if choice not in ('保留','放弃'):return '未记录'
    if not re.fullmatch(r'\d{4}-\d\d-\d\d[ T]\d\d:\d\d(:\d\d)?',when):return '时间无效'
    t=pd.to_datetime(when,errors='coerce')
    return choice if pd.Timestamp(cut+' 15:00')<=t<pd.Timestamp(asof+' 09:30') else '时间无效'

@lru_cache(128)
def current(sym,cut):
    mkt='SH' if sym.startswith('6') else 'SZ'
    m=model.load_raw(mkt,sym,Path(model.RAW)/mkt/(sym+'.parquet'),verified=True)
    if m is None or not len(m) or m.d.iloc[-1]!=cut:return None
    a,_=model.build_adj(m)
    return np.vstack([m.d.to_numpy(dtype='datetime64[D]').astype(int),a['o'],a['h'],a['l'],a['c'],a['v'],m.close_raw.to_numpy()])

def settle(x,s,cut,asof):
    from types import SimpleNamespace
    days=dates(x[0]).tolist()
    if any(k not in days for k in (s.d0,s.confirm,cut)):return {'status':'缺少历史'}
    i,j,k=map(days.index,[s.d0,s.confirm,cut])
    if i<60 or not (1<=j-i<=25 and 1<=k-j<=5):return {'status':'锚点异常'}
    p=x[2,i-60:i].max()
    f=x[4,k]/float(s.close)
    if abs(p/f-float(s.pivot))>.0001 or decision(x,j,p,x[4,i],True)!=k:
        return {'status':'价格源待复核'}
    if k+1>=len(days):return {'status':'等待开盘'}
    z=SimpleNamespace(pivot=p,close_t0=x[4,i],j=j)
    a,b=[path(x,days,z,k,'slip',r,asof,None) for r in ('base5','combo5')]
    if a['status'] in ('outside','slippage','no_next_bar'):
        return dict(status='未成交',base5=0.,combo5=0.)
    if a['status']=='censored':return {'status':'等待完整窗口'}
    assert a['status']==b['status']=='fill'
    return dict(status='完成',base5=a['net'],combo5=b['net'],width=a['width'],
                sell_base5=a['sell'],sell_combo5=b['sell'])

def evaluate(data,rule):
    if not data:return dict(total=0,settled=0,paired=0)
    q=pd.DataFrame(data)
    done=q[q.status.isin(['未成交','完成'])].copy()
    if done.empty:return dict(total=len(q),settled=0,paired=0)
    known=done[done.choice.isin(['保留','放弃'])]
    skipped=known[known.choice=='放弃']
    return dict(total=len(q),settled=len(done),paired=len(known),fills=(done.status=='完成').sum(),
                all_net=done[rule].sum(),paired_net=known[rule].sum(),
                kept_net=known.loc[known.choice=='保留',rule].sum(),
                delta=-skipped[rule].sum(),missed=(skipped[rule]>=3).sum(),
                avoided_loss=-skipped.loc[skipped[rule]<0,rule].sum())

def run():
    status=json.loads((A/'00_fix/verified_hfq_status.json').read_text(encoding='utf8'))
    last=status['cut']
    rows=[]; isolated=0; problems=[]; count=0
    for snap in sorted((ROOT/'观察').glob('*/观察.csv')):
        cut=snap.parent.name
        report=(snap.parent/'观察.md').read_text(encoding='utf-8-sig')
        asof=re.search(r'^# (\d{4}-\d\d-\d\d)',report).group(1)
        watch=pd.read_csv(snap,dtype=str,keep_default_na=False)
        watch.sym=watch.sym.str.zfill(6)
        count+=1
        isolated+=int(watch.state.eq('风险隔离').sum())
        file=snap.parent/'事前判断.csv'
        journal=pd.read_csv(file,dtype=str,keep_default_na=False) if file.exists() else pd.DataFrame()
        if not journal.empty:journal.sym=journal.sym.str.zfill(6)
        for s in watch[watch.state=='转强观察'].itertuples():
            intent_code='未记录'
            if not journal.empty:
                match=journal[(journal.sym==s.sym)&(journal.d0==s.d0)&(journal.confirm==s.confirm)&(journal['截止日']==cut)]
                if len(match)==1:
                    record=match.iloc[0]
                    intent_code=intent(record[COL].strip(),record[WHEN].strip(),cut,asof)
                elif len(match)>1:intent_code='重复记录'
            result=dict(status='缺少当期行情')
            try:
                if s.sym not in status['excluded']:
                    x=current(s.sym,last)
                    if x is not None:result=settle(x,s,cut,asof)
            except Exception as exc:
                result=dict(status='复核异常')
                problems.append(f"{cut} {s.sym} {type(exc).__name__}")
            rows.append(dict(cut=cut,asof=asof,sym=s.sym,d0=s.d0,confirm=s.confirm,choice=intent_code,**result))
    fields=['cut','asof','sym','d0','confirm','choice','status','base5','combo5','width','sell_base5','sell_combo5']
    df=pd.DataFrame(rows,columns=fields)
    df.to_csv(HERE/'主观复核明细.csv',index=False,encoding='utf-8-sig')
    lines=['# 转强观察的事前判断复核','',f"行情截止 {last}。共读取 {count} 期观察，风险隔离 {isolated} 条，转强观察 {len(rows)} 条。",
           '','仅复核已经保存的观察日，缺失日期不补写。每条观察独立记分，重复持仓不去重，不能与去重后的历史组合直接比较。']
    if len(rows):
        lines+=['',' · '.join(f'{k} {n}' for k,n in df.status.value_counts().items())]
    for code,title in [('base5','保留原退出'),('combo5','分批退出')]:
        m=evaluate(rows,code)
        lines+=['','## '+title,'',f"已结算 {m['settled']} 条，具备有效事前记录 {m['paired']} 条。"]
        if m['settled']:lines.append(f"全部已结算信号合计 {m['all_net']:+.2f}R，其中实际模拟成交 {m['fills']} 条。")
        if m['paired']:
            lines.append(f"仅比较有记录的相同机会，全部参与 {m['paired_net']:+.2f}R，按主观取舍 {m['kept_net']:+.2f}R，差额 {m['delta']:+.2f}R。放弃错过 ≥3R 的机会 {m['missed']} 笔，避开亏损 {m['avoided_loss']:.2f}R。")
        else: lines.append('暂无可比较结果，无法评价主观判断。')
    lines+=['','## 填写与复核','',
            '在观察目录相应日期的事前判断.csv 中填写“事前记录时间”（北京时间 YYYY-MM-DD HH:MM）、“主观选择_保留或放弃”（保留或放弃）和理由。有效时段从收盘当日 15:00 至看盘日 09:30 前。时间由使用者记录，工具无法验证是否事后补填。',
            '','回放自动读取已核验日线，不使用手填成交价或净 R。次日开盘双向各 0.10% 滑点，另扣往返 0.20%。未成交记零。以原确认后的完整 60 根为结算条件。记录缺失、时间不合格或资料异常不算作主观放弃。未成交与已结算样本的覆盖率可能不同。']
    if problems:lines+=['','异常待复核',*problems]
    (HERE/'主观复核.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines[:10]))
    if problems:raise RuntimeError(problems[:5])
if __name__=='__main__':run()
