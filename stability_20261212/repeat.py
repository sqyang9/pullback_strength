"""Recompute offline research from the frozen .npy caches."""
import sys,subprocess
from pathlib import Path
d=Path(__file__).resolve().parent
for script in ('signals','simulate','metrics','extras','robust'):
    print('Running',script,flush=True)
    with open(d/(script+'.log'),'w',encoding='utf-8') as f:
        subprocess.run([sys.executable,'-B','-X','utf8',str(d/(script+'.py'))],check=True,stdout=f)
