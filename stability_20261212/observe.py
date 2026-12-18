"""Read-only companion. Run after the official daily watch. No order or synchronization."""
from signals import D,S,load,scan,np,pd,dates
from simulate import inside
from pathlib import Path
import json,sys,argparse,re
from concurrent.futures import ProcessPoolExecutor
A=D.parent
sys.path.insert(0,str(A/'src'))
from watch_rules import price_band
def annotate(x,sym):
    if len(x[0])<90:return None
    d,o,h,l,c,v,raw=x[:,-110:]
    end=len(c)-1
    records=[]
    for i,j,p in scan((d,o,h,l,c,v,raw)):
        if j<end-5:continue
        state='等转强'
        for k in range(j+1,end+1):
            if l[k]<p:
                state='已失效';break
            if c[k]>c[k-1] and inside(c[k],p,c[i]):
                state='转强观察' if k==end else '已过观察日'
                break
        if state in ('已失效','已过观察日') or (state=='等转强' and end-j>=5):continue
        low,high=price_band(round(p,10),round(c[i],10))
        records.append(dict(sym=sym,d0=dates([d[i]])[0],confirm=dates([d[j]])[0],
                            state=state,remaining=5-end+j if state=='等转强' else 0,
                            pivot=round(p,6),close=c[end],floor=low,ceiling=high))
    return records

def latest(task):
    sym,cut,live=task
    if not live:
        x=load('factor',sym)
        assert dates([x[0,-1]])[0]==cut
        return annotate(x,sym)
    import d50_fix_price_base as model
    mkt='SH' if sym[0]=='6' else 'SZ'
    hf=Path(model.VERIFIED)/mkt/(sym+'.parquet')
    if not hf.is_file():return None
    m=model.load_raw(mkt,sym,Path(model.RAW)/mkt/(sym+'.parquet'),verified=True)
    if m is None or len(m)<90 or m.d.iloc[-1]!=cut:return None
    a,_=model.build_adj(m)
    x=np.vstack([m.d.to_numpy(dtype='datetime64[D]').astype(int),a['o'],a['h'],a['l'],a['c'],a['v'],m.close_raw.to_numpy()])
    return annotate(x,sym)
def main(live):
    data=A/'00_fix' if live else S
    status=json.loads((data/'verified_hfq_status.json').read_text(encoding='utf8'))
    cut=status['cut']
    if live:
        path=sorted((data/'每日观察').glob('*/watch_'+cut+'.json'))[-1]
        fs=[p.stem for p in (A/'01_data/verified_hfq').glob('*/*.parquet') if p.stem not in status['excluded']]
    else:
        path=S/'watch_2026-12-11.json'
        fs=[p.stem for p in (D/'factor').glob('*.npy')]
    w=json.loads(path.read_text(encoding='utf8'))
    assert w['cut']==cut and w['coverage']>=.80
    with ProcessPoolExecutor(6) as ex:
        results=list(ex.map(latest,[(s,cut,live) for s in sorted(set(fs))],chunksize=32))
    valid=sum(row is not None for row in results)
    rows=[v for row in results if row for v in row]
    assert valid==w['effective_universe'],(valid,w['effective_universe'])
    today={(r['sym'],r['d0']) for r in rows if r['confirm']==cut}
    assert today=={(r['sym'],r['d0']) for r in w['list'] if r['status']=='当日首次确认'}
    listed=pd.read_csv(A.parents[1]/'pipeline/lists/stocks.csv',dtype=str)
    names=dict(zip(listed.raw.str.zfill(6),listed.name))
    for r in rows:
        name=names.get(r['sym'],'')
        risk='待核名' if not name else ('风险警示' if re.search('ST|退',name.upper()) else '需核公告')
        r.update(name=name,risk=risk)
        if risk!='需核公告' or r['floor']>r['ceiling']:r['state']='风险隔离'
    dest=D/'观察'/cut
    dest.mkdir(parents=True,exist_ok=True)
    fields=['sym','name','d0','confirm','state','remaining','pivot','close','floor','ceiling','risk']
    rows.sort(key=lambda r:(r['state'],r['sym'],r['d0']))
    df=pd.DataFrame(rows,columns=fields)
    summary=df.state.value_counts().to_dict()
    md=[f"# {w['as_of']} 窄止损模拟观察", '',
        f"截至 {cut} 收盘，核对 {valid:,} 只。正式首次确认 {w['confirmed']} 只。另行跟踪近 5 根的确认记录。",'',
        ' · '.join(f'{label} {summary.get(label,0)} 条' for label in ('转强观察','等转强','风险隔离')),'',
        '|股票|首次确认|状态|还可等待（根）|前高|截止收盘|研究价带|风险核验|',
        '|---|---|---|---:|---:|---:|---|---|']
    for r in rows:
        band='隔离' if r['state']=='风险隔离' else f"{r['floor']:.2f}–{r['ceiling']:.2f}"
        md.append(f"|{r['sym']} {r['name']}|{r['confirm']}|{r['state']}|{r['remaining']}|{r['pivot']:.3f}|{r['close']:.2f}|{band}|{r['risk']}|")
    md+=['','转强观察仅指确认后 1 至 5 根内，首次收盘高于前收且在价带，期间最低价未跌破前高。下一根开盘仍在价带才记模拟，越界即放弃。等转强与风险隔离均不计入次日模拟。数值按截止日坐标，发生除权时须重新核对。',
         '','名单仅供记录。简称来自本地股票表，未核实风险公告、停复牌和成交可能性。风险隔离是前瞻附加标记，历史统计未按当日 ST 筛选。没有信号时允许空表。']
    for name,text in [('观察.md','\n'.join(md)+'\n'),('观察.csv',df.to_csv(index=False))]:
        target=dest/name
        if target.exists() and target.read_text(encoding='utf-8-sig').splitlines()!=text.splitlines():
            raise RuntimeError('当日记录已存在且有差异，保留原文件。')
        if not target.exists():target.write_bytes(text.encode('utf-8-sig'))
    # Never replace the discretionary decision journal on a repeated run.
    journal=dest/'事前判断.csv'
    if not journal.exists():
        decisions=df[['sym','name','d0','confirm','state','risk']].copy()
        decisions.insert(0,'截止日',cut)
        for label in ['事前记录时间','主观选择_保留或放弃','理由','是否满足开盘价带','实际模拟成交价','初始失效位','保留原退出净R','分批退出净R','备注']:
            decisions[label]=''
        journal.write_bytes(decisions.to_csv(index=False).encode('utf-8-sig'))
    print('\n'.join(md))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--live',action='store_true',help='Read the latest completed official daily scan and verified cache')
    main(ap.parse_args().live)
