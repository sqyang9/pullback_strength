"""Local research copy, never replace production files. Run once from project root."""
import sys, hashlib, json, shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
A=D.parent
sys.path.insert(0,str(A/'src'))
import d50_fix_price_base as model
F=A/'00_fix'
S=D/'frozen'
CUT='2026-12-11'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def protect():
    B=Path(r'E:\00_programing\A股回踩压缩策略研究_20261107\backups\20261212-1118_窄止损稳定性研究基线')
    manifest=json.loads((B/'manifest.json').read_text(encoding='utf8'))
    for r in manifest['files']:
        assert hashlib.md5((B/'files'/r['rel']).read_bytes()).hexdigest()==r['md5']
        assert hashlib.md5((A/r['rel']).read_bytes()).hexdigest()==r['md5']
    print('Backup verified',len(manifest['files']),flush=True)
    cur=F/(F/'history_current.txt').read_text(encoding='utf8').strip()
    fs=[F/'history_current.txt',F/'verified_hfq_status.json',F/'每日观察/2026-12-14/watch_2026-12-11.json',
        A/'audit_20261212/open_test.csv',A/'01_data/stock_sector.parquet',A/'02_build/sector_strength.parquet',D/'plan.md']
    fs.extend(f for f in cur.iterdir() if f.is_file())
    S.mkdir(exist_ok=True)
    index={}
    for f in fs:
        dest=S/f.name
        if not dest.exists(): shutil.copyfile(f,dest)
        assert digest(dest)==digest(f)
        index[str(f.relative_to(A))]=digest(f)
    (S/'sha256.json').write_text(json.dumps(index,indent=2,ensure_ascii=False),encoding='utf8')
    print('Current research inputs verified',len(index),flush=True)

def build(args):
    mkt,sym,fp,old,new=args
    raw=pd.read_parquet(fp,columns=['datetime','open','high','low','close','volume'])
    raw['date']=pd.to_datetime(raw.pop('datetime')).dt.normalize()
    res=[]
    for tag,stop in [('archive',old),('factor',new)]:
        if not stop: continue
        hf=Path(model.HFQ if tag=='archive' else model.VERIFIED)/mkt/(sym+'.parquet')
        mat=pd.read_parquet(hf,columns=['date','close']+(['factor'] if tag=='factor' else []))
        mat.date=pd.to_datetime(mat.date).dt.normalize()
        m=raw[raw.date<=stop].merge(mat,on='date',suffixes=('_raw','_hfq'))
        m=m[(m.close_raw>0)&(m.close_hfq>0)].drop_duplicates('date').sort_values('date').reset_index(drop=True)
        if len(m)<90: continue
        assert m.date.iloc[-1]==pd.Timestamp(stop),(sym,stop,m.date.iloc[-1])
        a,_=model.build_adj(m)
        vals=np.column_stack([m.date.to_numpy(dtype='datetime64[D]').astype(int),a['o'],a['h'],a['l'],a['c'],a['v'],m.close_raw.to_numpy()])
        res.append((tag,sym,vals))
    return res

if __name__=='__main__':
    protect()
    frozen=pd.read_parquet(S/'universe.parquet').set_index('sym')['last'].to_dict()
    status=json.loads((S/'verified_hfq_status.json').read_text(encoding='utf8'))
    assert status['cut']==CUT
    fs=[]
    for m,s,fp in model.file_list():
        if s in status['excluded']: new=None
        else:
            vf=Path(model.VERIFIED)/m/(s+'.parquet')
            new=CUT if vf.exists() and pd.to_datetime(pd.read_parquet(vf,columns=['date']).date).max()==pd.Timestamp(CUT) else None
        if s in frozen or new: fs.append((m,s,fp,frozen.get(s),new))
    print(len(fs),'inputs',flush=True)
    with ProcessPoolExecutor(6) as pool:
        for tag in ['archive','factor']: (D/tag).mkdir(exist_ok=True)
        counts={'archive':0,'factor':0}
        for i,items in enumerate(pool.map(build,fs,chunksize=12),1):
            for tag,sym,x in items:
                np.save(D/tag/(sym+'.npy'),x,allow_pickle=False)
                counts[tag]+=1
            if i%1000==0: print(i,counts,flush=True)
    print(counts)
    assert counts=={'archive':len(frozen),'factor':5187}
