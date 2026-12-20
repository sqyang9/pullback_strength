import urllib.request, json, os, time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.font_manager as fm

fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc')
plt.rcParams['font.family'] = fm.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc').get_name()
plt.rcParams['axes.unicode_minus'] = False

# code, name, symbol, confirm_label, confirm_price, invalid_price, note
stocks = [
 ('300737','科顺股份','sz300737','确认价',3.80,3.28,'trough 12-08确认'),
 ('301517','陕西华达','sz301517','确认价',28.88,24.00,'trough 12-08确认'),
 ('688676','金盘科技','sh688676','确认价',49.78,44.21,'trough 12-10确认'),
 ('002558','巨人网络','sz002558','确认价',19.29,17.20,'trough 12-10确认'),
 ('301632','广东建科','sz301632','确认价',10.36,9.44,'trough 12-10确认'),
 ('002521','齐峰新材','sz002521','确认价',4.88,4.48,'trough 12-11确认'),
 ('000959','首钢股份','sz000959','确认价',2.79,2.65,'trough 12-14确认'),
 ('300881','盛德鑫泰','sz300881','确认价',23.64,20.08,'trough 12-14确认'),
 ('600063','皖维高新','sh600063','观察价(现价)',4.28,4.00,'trough形成中·差放量站上MA20'),
 ('002718','友邦吊顶','sz002718','pivot',90.16,90.16,'平台形成中·现价94.40'),
]
outdir = os.path.expanduser('~/workspace/pullback-replication/quiz')
os.makedirs(outdir, exist_ok=True)

def fetch(sym):
    url = f'https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData?symbol={sym}&scale=240&ma=no&datalen=260'
    req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0','Referer':'https://finance.sina.com.cn'})
    return json.load(urllib.request.urlopen(req, timeout=20))

for code,name,sym,clabel,cprice,invalid,note in stocks:
    rows = fetch(sym); time.sleep(0.5)
    dates=[r['day'] for r in rows]
    o=[float(r['open']) for r in rows]; h=[float(r['high']) for r in rows]
    l=[float(r['low']) for r in rows]; c=[float(r['close']) for r in rows]
    v=[float(r['volume']) for r in rows]
    def ma(n):
        return [sum(c[i-n+1:i+1])/n if i>=n-1 else None for i in range(len(c))]
    ma20, ma60 = ma(20), ma(60)
    N=120; idx=list(range(len(c)-N, len(c)))
    fig,(ax,axv)=plt.subplots(2,1,figsize=(10,6),sharex=True,
        gridspec_kw={'height_ratios':[3,1],'hspace':0.08})
    for j,i in enumerate(idx):
        up = c[i]>=o[i]; col='#c0392b' if up else '#1e8449'
        ax.plot([j,j],[l[i],h[i]],color=col,lw=0.8)
        ax.add_patch(Rectangle((j-0.35,min(o[i],c[i])),0.7,abs(c[i]-o[i]) or 0.001,
                               facecolor=col,edgecolor=col))
        axv.bar(j,v[i],width=0.7,color=col,alpha=0.7)
    for series,color,label in [(ma20,'#2471a3','MA20'),(ma60,'#b7950b','MA60')]:
        xs=[j for j,i in enumerate(idx) if series[i] is not None]
        ys=[series[idx[j]] for j in xs]
        ax.plot(xs,ys,color=color,lw=1.2,label=label)
    if code!='002718':
        ax.axhline(cprice,color='#7d3c98',ls='--',lw=1.2,label=f'{clabel} {cprice:.2f}')
    ax.axhline(invalid,color='#000000',ls=':',lw=1.4,
               label=(f'pivot/失效位 {invalid:.2f}' if code=='002718' else f'失效位 {invalid:.2f}'))
    ax.set_title(f'{code} {name} · {note} · 现价 {c[-1]:.2f}（{dates[-1]}）',fontsize=13)
    ax.legend(loc='upper left',fontsize=9,ncol=4,framealpha=0.9)
    ax.grid(alpha=0.25); axv.grid(alpha=0.25)
    axv.set_ylabel('成交量',fontsize=9)
    ticks=list(range(0,N,20))
    axv.set_xticks(ticks); axv.set_xticklabels([dates[idx[t]] for t in ticks],fontsize=8)
    fig.tight_layout()
    path=os.path.join(outdir,f'kline_{code}.png')
    fig.savefig(path,dpi=130); plt.close(fig)
    print(path, dates[idx[0]], dates[-1], 'close', c[-1])
