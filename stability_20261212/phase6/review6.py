from audit6 import *
import json
a=read('final_trades').query("label=='patient'")
b=read('final_decisions').query("label=='patient'")
l=read('final_sales').query("label=='patient'")
f=plans('archive').query("kind=='base'").set_index(['buy','sym'])
data={}
for dt,g in b.groupby('buy'):
    pos=a[(a.buy<dt)&((a.sold>=dt)|(a.sold==''))]
    assert len(pos)==g.held.iloc[0]
    scores={p.split('=')[0]:float(p.split('=')[1]) for p in g.holdings.iloc[0].split(',') if p}
    old=[];new=[];result=[];orders=[]
    for r in pos.itertuples():
        sales=l[(l.buy==r.buy)&(l.sym==r.sym)]
        before=sales[sales.day<dt]
        qty=int(r.qty-before.qty.sum())
        assert qty>0
        old.append([r.sym,r.buy,qty,('底仓' if qty==100 and qty<r.qty else '已减仓' if qty<r.qty else '未减仓'),scores.get(r.sym)])
        result.append([r.sym,'已有',r.sold,round(r.pnl)])
    for r in g.itertuples():
        z=f.loc[(dt,r.sym)]
        new.append([r.sym,round(z.hour_ret*100,2),float(r.score),'低于或等于' if not r.stronger else '高于'])
        if not scores:new[-1][-1]='无可比持仓'
        buys=a[(a.buy==dt)&(a.sym==r.sym)]
        text={'price':'报价未通过','full':'已满，老仓继续持有或按独立规则退出','lot':'预算不足以整手买入','rank':'当日名额已用完','reserve':'普通日留位','buy':'成交'}[r.status]
        if len(buys):
            trade=buys.iloc[0]
            text+=f' {int(trade.qty)} 股，初始风险 {trade.initial_risk:,.0f} 元'
            result.append([r.sym,'新增',trade.sold,round(trade.pnl)])
        orders.append([r.sym,text])
    data[dt]=dict(old=old,new=new,result=result,orders=orders,market=round(z.morning*100,1))
assert sum(len(x['new']) for x in data.values())==len(b) and sum(len(x['orders']) for x in data.values())==len(b)
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>持仓与候选 · 历史复盘</title>
<style>
*{box-sizing:border-box}body{background:#f3f6f8;color:#173447;font:15px/1.65 "Microsoft YaHei",sans-serif;margin:0}main{max-width:1020px;margin:auto;padding:30px 22px}h1{font-size:27px;margin:4px 0 8px}h2{font-size:18px;margin:0 0 9px}small,p{color:#54697b}p{margin:5px 0 14px}section,nav{background:white;padding:18px 20px;margin:15px 0;border:1px solid #e0e7ed;border-radius:12px;overflow:auto}nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}button,select{font:inherit;border:1px solid #cad9e2;background:white;color:#12384d;cursor:pointer;padding:6px 12px;border-radius:7px}button:hover{border-color:#147669}button:disabled{opacity:.45;cursor:default}.main{background:#066b63;color:white;border-color:#066b63}table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}th{background:#f0f6f8;font-size:13px;color:#466075}th,td{padding:8px;border-bottom:1px solid #e6edf1}td:first-child,th:first-child{text-align:left}td:first-child{font-weight:bold;color:#046b64}#meta{margin-left:auto;color:#066b63;font-weight:bold}#rule{border-left:4px solid #d1a044;padding-left:12px}summary{cursor:pointer}#answers{border-top:3px solid #08796d}
</style>
<main><small>第六阶段　/　离线模拟　/　30 万元 · 最多 4 只 · 含底仓</small>
<h1>新候选比手里的股票强吗？</h1><p>先看 10:30 的强弱，再揭示模拟成交。只列归档期有合格早盘候选的日期。</p>
<nav><button id="prev">上一日</button><select id="day" aria-label="候选日期"></select><button id="next">下一日</button><span id="meta"></span></nav>
<section><h2>今日预占名额的持仓</h2><p>按昨收后数量列示，当天即使卖出仍占一个位置。弱于新候选也不触发卖出。</p><div id="held"></div></section>
<section><h2>新候选 · 按均衡版顺序</h2><p>涨幅越接近 1.25% 越靠前。强弱分为首小时收盘相对 5 日前、20 日前收盘涨幅的平均值。</p><div id="ideas"></div></section>
<p id="rule">新候选不超过最弱持仓的分数时，模拟风险预算减半。满仓跳过。老仓二次兑现只看自身趋势和时间条件。</p>
<button class="main" id="reveal">揭示模拟决策和最终结果</button>
<section id="answers" hidden><h2>当日执行</h2><div id="orders"></div><h2 style="margin-top:20px">整笔交易结果</h2><p>已有仓位从原买入日计算，包含减仓及费用，不代表从今天开始的收益。</p><div id="pnl"></div></section>
<p>历史探索，未接交易接口。因复权、整手、费用和模拟撮合假设，图示结果与实际可成交情况可能不同。</p></main>
<script>
const data=PAYLOAD, days=Object.keys(data), $=id=>document.getElementById(id), d=$('day');
days.forEach(x=>d.add(new Option(x,x)));d.value='2023-02-09'
function table(id,title,rows){
 let root=$(id);root.replaceChildren();if(!rows.length){root.textContent='无';return}
 let t=document.createElement('table');root.append(t)
 ;[title,...rows].forEach((row,i)=>{let tr=t.insertRow();row.forEach(v=>{let td=document.createElement(i?'td':'th');td.textContent=v;tr.append(td)})})
}
const pct=s=>s==null?'缺行情':(s*100).toFixed(2)+'%'
function paint(){
 let x=data[d.value];$('answers').hidden=true;$('reveal').textContent='揭示模拟决策和最终结果'
 $('prev').disabled=!d.selectedIndex;$('next').disabled=d.selectedIndex===days.length-1
 $('meta').textContent='上涨家数占比 '+x.market+'%　预占 '+x.old.length+' / 4'
 table('held',['代码','买入日','股数','阶段','强弱分'],x.old.map(([s,b,q,k,v])=>[s,b,q,k,pct(v)]))
 table('ideas',['代码','首小时涨幅','强弱分','与最弱持仓对比'],x.new.map(([s,h,v,c])=>[s,h.toFixed(2)+'%',pct(v),c]))
}
d.onchange=paint;$('prev').onclick=()=>{d.selectedIndex--;paint()};$('next').onclick=()=>{d.selectedIndex++;paint()}
$('reveal').onclick=()=>{let x=data[d.value];table('orders',['代码','模拟执行'],x.orders);table('pnl',['代码','仓位','最后卖出日','净盈亏（元）'],x.result)
 $('answers').hidden=!$('answers').hidden;$('reveal').textContent=$('answers').hidden?'揭示模拟决策和最终结果':'收起结果'}
paint()
</script></html>"""
(D/'强弱复盘.html').write_text(page.replace('PAYLOAD',json.dumps(data,ensure_ascii=False,allow_nan=False)),encoding='utf8')
print(len(data),len(b),data['2023-02-09'])
