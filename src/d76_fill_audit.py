# -*- coding: utf-8 -*-
"""Fill VCP_SL_AUDIT.md placeholders from d76 outputs."""
import json
import os
import re
import sys
import numpy as np
import pandas as pd

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '00_fix')
FIX = os.path.abspath(FIX)
MD = os.path.join(FIX, 'VCP_SL_AUDIT.md')
AUD = os.path.join(FIX, 'vcp_sl_audit.json')
BAS = os.path.join(FIX, 'vcp_sl_a3_baseline.json')
PQ = os.path.join(FIX, 'vcp_sl_audit.parquet')

with open(AUD, encoding='utf-8') as f:
    s = json.load(f)['summary']
with open(BAS, encoding='utf-8') as f:
    b = json.load(f)
d = pd.read_parquet(PQ)
w = (d.entry - d.maxh) / d.entry
base_depth = (d[['h1', 'h2', 'h3']].max(axis=1) -
              d[['dil1', 'dil2', 'dl']].min(axis=1)) / d[['h1', 'h2', 'h3']].max(axis=1)

vals = {
    'DEPTH_MONO': f"{s['depth_monotonic']:.2f}",
    'NON_MONO': f"{100 - s['depth_monotonic']:.2f}",
    'BASE_DEPTH_MED': f"{100 * base_depth.median():.2f}",
    'A3_BASE_HIT20': f"{b['hit20']:.2f}",
    'A3_EPISODE_HIT20': f"{b.get('episode_hit20', float('nan')):.2f}",
    'ORDER_FAIL_PCT': f"{s['order_fail_pct_of_old_struct']:.2f}",
    'WIDTH_PIVOT_MED': f"{100 * w.median():.2f}",
    'ENTRY_BELOW_MAXH': f"{100 * (w <= 0).mean():.2f}",
    'WIDTH_DL_MED': f"{s['width_dl_med']:.2f}",
    'WIDTH_DL_3_5': f"{s['width_dl_3_5']:.2f}",
    'EXACT_STRUCT': f"{s['struct_exact']:,}（{100 * s['struct_exact'] / s['a3']:.2f}%）",
    'EXACT_A1': f"{s['exact_a1']:,}",
    'EXACT_SIG': f"{s['exact_sig']:,}",
    'BOTH': f"{s['both']:,}",
    'ONLY_OLD': f"{s['only_old']:,}",
    'ORDER_FAIL': f"{s['order_fail']:,}",
    'ONLY_EXACT': f"{s['only_exact']:,}",
    'EXACT_WITH_RESULT': f"{s['with_result']:,}",
    'EXACT_HIT20': f"{s['hit20_dl']:.2f}",
    'EXACT_RET20': f"{s['ret20_dl_med']:+.2f}",
    'EXACT_R_TRAIL_DL': f"{s['r_trail_dl']:.4f}",
    'EXACT_R_TRAIL_DIL1': f"{s['r_trail_dil1']:.4f}",
    'EXACT_EPISODES': f"{s['episodes_20d']:,}",
    'EXACT_EPISODE_HIT20': f"{s['episode_hit20']:.2f}",
}
text = open(MD, encoding='utf-8').read()
for k, v in vals.items():
    text = text.replace('{{' + k + '}}', v)
text = text.replace('{{EXACT_HIT20_DL}}', vals['EXACT_HIT20'])
left = sorted(set(re.findall(r'\{\{([A-Z0-9_]+)\}\}', text)))
open(MD, 'w', encoding='utf-8').write(text)
print('base_depth_med', round(100 * base_depth.median(), 2))
print('unresolved', left)
