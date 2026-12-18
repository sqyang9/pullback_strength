from pathlib import Path
import sys,hashlib,json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parent
sys.path.insert(0,str(ROOT))
from signals import load,mean
from simulate import inside
H=ROOT.parents[2]/'kdata/parquet/hour/none'
def hourpath(sym):
    return H/('SH' if sym.startswith('6') else 'SZ')/(sym+'.parquet')
def protected():
    checks=json.loads((ROOT/'frozen'/'sha256.json').read_text(encoding='utf8'))
    for name,a in checks.items():
        assert hashlib.sha256((ROOT/'frozen'/Path(name).name).read_bytes()).hexdigest()==a
    b=Path(r'E:\00_programing\A股回踩压缩策略研究_20261107\backups\20261212-1118_窄止损稳定性研究基线')
    files=json.loads((b/'manifest.json').read_text(encoding='utf8'))['files']
    for r in files:
        for folder in (ROOT.parent,b/'files'):
            assert hashlib.md5((folder/r['rel']).read_bytes()).hexdigest()==r['md5'],r['rel']
    print('verified',len(checks),len(files),flush=True)
if __name__=='__main__':
    for symbol in ['600000','000001','300889','002092']:
        m=pd.read_parquet(hourpath(symbol))
        print(symbol,len(m),m.head(1).to_dict('records'),m.tail(1).to_dict('records'),flush=True)
    protected()
