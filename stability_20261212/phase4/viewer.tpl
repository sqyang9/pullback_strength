<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>10:30 复盘 · 同批选股</title>
<style>
:root{--paper:#f3f6f8;--bg:white;--ink:#143347;--mut:#50697b;--line:#dae3e9;--accent:#006d65;--rise:#b43d23;--tint:#e1f2ee;--blue:#4057ae}
@media(prefers-color-scheme:dark){:root{--paper:#091823;--bg:#122836;--ink:#e7f2fa;--mut:#b0c6d6;--line:#37505f;--accent:#5ce1cb;--rise:#ff997c;--tint:#173e40;--blue:#abc4ff}}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.6 'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1180px,100%);margin:auto;padding:24px}h1,h2,p{margin:0}h1{font-size:25px}h2{font-size:18px}header,nav,.between,.group{display:flex;gap:10px;flex-wrap:wrap;align-items:center}header,.between{justify-content:space-between}small,.muted{color:var(--mut);font-size:13px}nav{margin:16px 0 10px}
input,button,select{background:var(--bg);color:var(--ink);padding:8px 10px;font:inherit;border-radius:6px;border:1px solid var(--line);max-width:100%;min-width:0}input{width:158px}button,select{cursor:pointer}button:hover,button.on{border-color:var(--accent);color:var(--accent)}button:disabled{cursor:default;opacity:.6}button.primary{background:var(--accent);color:var(--bg);border-color:var(--accent)}
section{background:var(--bg);border-radius:12px;padding:18px 20px;margin-top:12px}strong,.accent{color:var(--accent)}.neg{color:var(--rise)}.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;padding:12px 0}.kpis span{display:block;color:var(--mut);font-size:13px}.kpis b{font-size:23px}
#why{padding:12px 14px;border-radius:7px;background:var(--tint);margin:6px 0 10px}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:11px 7px;text-align:right;border-bottom:1px solid var(--line)}th{color:var(--mut);font-weight:400;font-size:13px}td:first-child,th:first-child,th:nth-child(2),td:nth-child(2){text-align:left}td small{display:block}tr.chosen{background:var(--tint)}.pick{color:var(--blue);padding:5px 10px}details{margin-top:14px}summary{cursor:pointer;color:var(--blue)}.gap{margin-top:12px}#dates{flex:1;min-width:180px}footer{margin-top:12px}#no{padding:14px}#self{font-weight:600}
@media(max-width:820px){main{padding:12px}section{padding:12px}.kpis{grid-template-columns:repeat(2,1fr)}thead{display:none}table,tbody{display:block}tr{display:grid;grid-template-columns:1fr 1fr;padding:8px;margin:6px 0;border-bottom:1px solid var(--line)}td{display:block;text-align:left;border:0;padding:4px 3px}td:before{display:block;color:var(--mut);font-size:12px;content:attr(data-field)}h1{font-size:21px}.kpis b{font-size:20px}#dates{flex-basis:100%}input{flex-grow:1}button{min-height:40px}}
</style></head><body><main>
<header><h1>10:30　同批选股复盘</h1><p class="muted">2023.01 — 2026.07　·　历史模拟　·　未接入正式策略</p></header>
<nav><select id="mode" aria-label="方案"><option value="joint">联合环境 · 预设</option><option value="reserve">预留仓位 · 探索</option></select>
<select id="filter" aria-label="条件"><option value="">全部信号日</option><option value="multi">多只候选</option><option value="attempt">有尝试</option><option value="rest">不参与</option></select>
<input id="search" type="search" aria-label="筛选年份、日期、代码或简称" placeholder="日期、代码或简称">
<button id="clear">清空筛选</button><small id="count"></small></nav>
<div class="group"><select id="dates" aria-label="入场日"></select><button id="prev">上一日</button><button id="next">下一日</button></div>
<p id="no" hidden>没有匹配的记录。请清空筛选。</p>
<div id="main">
<section><div class="between"><h2 id="heading"></h2><small id="pool"></small></div>
<div class="kpis" id="kpis"></div><div id="why"></div><small id="holding"></small></section>
<section><div class="between"><h2>同一时刻的候选</h2><div class="group"><button id="skip">我会放弃</button><button class="primary" id="reveal">查看模拟结果</button></div></div>
<p class="muted gap">风险距离越小、前收相对强度和首小时涨幅越高，分项名次越靠前。三项等权，名次之和越小越优。未买成不递补。</p>
<div id="self" class="gap" aria-live="polite"></div>
<table class="gap"><thead id="head"></thead><tbody id="body"></tbody></table>
<p class="muted gap" id="note"></p></section></div>
<details><summary>查看规则与计算口径</summary>
<p class="gap">联合环境要求可选股票至少 2 只且首小时上涨家数超过一半，按 1R 尝试首名。预留仓位版本另允许在普通日使用 0.5R，前提是此前持仓不足两只。每天最多尝试一只，最多同时持有四只。当天拟卖出的股票也占仓。</p>
<p class="gap">日线突破后 25 个交易日内，首次合规的小时突破须在 10:30 出现，收盘高于昨日最后一小时最高价。价格需低于突破日收盘，至前高的距离至少 3% 且不足 5%。下一小时开盘和加滑点后都要合规。价带显示四舍五入值，含下限不含上限。价格为入场日坐标。</p>
<p class="gap">前收相对强度为个股截至昨日的 60 日涨幅减市场中位数。首小时涨幅以昨日收盘为基准。持仓以方案本身过去的模拟记录计算。选择“我选它”只记录这一天的假设，不改变后面的模拟持仓。切换日期后清空选择。</p>
<p class="gap">次日起触及 1R 卖三分之二，余仓按日线收盘高点回撤 15% 和前高中的较高者保护。模拟买卖各 0.10% 滑点，另扣 0.20% 费用。分批合成一笔，R 是每笔初始风险。未计排队和人工下单延迟。</p></details>
<footer class="muted">仅用于历史研究。结果在本机展开，页面不发送交易指令。入场日期只列有原始候选的日子。</footer>
</main>
<script type="application/json" id="raw">__DATA__</script>
<script>
const $=id=>document.getElementById(id),db=JSON.parse($('raw').textContent);
let subset=[],index=0,revealed=false,mine=null;
const mode=()=>$('mode').value, pct=n=>(n*100).toFixed(2)+'%',px=n=>n==null?'—':n.toFixed(3),rv=n=>(n>0?'+':'')+n.toFixed(2)+'R';
const esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const labels={attempt:'首选尝试',rank:'顺位靠后',gate:'环境未通过',full:'仓位已满',held:'已持有'};
const status={outside:'开盘越界',slippage:'滑点后越界',missing:'报价缺失'};
function filter(preferred){
 const q=$('search').value.trim().toLowerCase(),k=$('filter').value;
 subset=db.filter(d=>{
  const rows=d[mode()].priority,act=rows.some(v=>v[2]==='attempt');
  return (!k||(k==='multi'&&rows.filter(v=>v[1]).length>1)||(k==='attempt'&&act)||(k==='rest'&&!act))&&
  (d.date.includes(q)||Object.entries(d.stocks).some(([s,v])=>(s+v.name).toLowerCase().includes(q)));
 });
 $('dates').replaceChildren(...subset.map((d,i)=>new Option(d.date+'　'+Object.keys(d.stocks).length+' 只候选',i)));
 $('main').hidden=!subset.length;$('no').hidden=!!subset.length;
 for(let id of ['dates','next','prev'])$(id).disabled=!subset.length;
 if(!subset.length){$('count').textContent='0 个信号日';return}
 show(Math.max(0,subset.findIndex(d=>d.date===preferred)))
}
function show(i){index=(i+subset.length)%subset.length;mine=null;revealed=false;$('dates').value=index;paint()}
function paint(){
 let d=subset[index],m=d[mode()],rows=m.priority,num=rows.filter(v=>v[1]>0).length,chosen=rows.find(v=>v[2]==='attempt'),strong=num>=2&&d.up>.5;
 $('count').textContent=(index+1)+' / '+subset.length+' 个信号日';
 $('heading').textContent=d.date+'　首小时收盘';$('pool').textContent='可比股票 '+d.n.toLocaleString()+' 只　昨日站上 20 日线 '+pct(d.prev);
 $('kpis').innerHTML=[['首小时上涨占比',pct(d.up)],['可选 / 原始候选',num+' / '+rows.length],['剩余仓位',(4-m.held.length)+' / 4'],['计划初始风险',chosen?chosen[3]+'R':'0R']].map(([k,v])=>'<div><span>'+k+'</span><b>'+v+'</b></div>').join('');
 let msg=strong?'至少两只可选且首小时上涨过半':'普通日 · '+[num<2?'可选少于两只':'',d.up<=.5?'上涨占比未过半':''].filter(Boolean).join('，');
 if(chosen)msg+='。'+(strong?'':'现有持仓少于两只，允许半份风险。')+'模拟仅尝试 '+chosen[0]+' '+d.stocks[chosen[0]].name+'，下一根开盘复核价带。';
 else msg+='。'+(!num?'无可选股票。':m.held.length===4?'仓位已满。':mode()==='reserve'?'需为联合环境预留两个仓位。':'未达到参与条件。');
 $('why').textContent=msg;$('holding').textContent='已持有 '+(m.held.join('、')||'无')+'　·　当日卖出仍占仓';
 $('reveal').textContent=revealed?'隐藏模拟结果':'查看模拟结果';
 $('self').textContent=mine===null?'':mine==='skip'?'我的判断　放弃':'我的判断　'+mine+' '+d.stocks[mine].name;
 let titles=['顺位','股票 / 突破日','确认价 / 允许价带','止损距离','前收相对强度','首小时涨幅','分项名次','模型判断',revealed?'单笔模拟结果':'我的判断'];
 $('head').innerHTML='<tr>'+titles.map(t=>'<th>'+t+'</th>').join('')+'</tr>';
 $('body').innerHTML=rows.map(([s,pos,state,risk,sub])=>{
 let v=d.stocks[s],result=v.status==='fill'?'<b class="'+(v.result>0?'accent':'neg')+'">'+rv(v.result)+'</b><small>买 '+px(v.buy)+'<br>'+v.sell+' 退出</small>':status[v.status]+'<small>开 '+px(v.quote)+'</small>';
 let fields=[pos||'—','<b>'+s+' '+esc(v.name)+'</b><small>'+v.d0+'</small>',px(v.close)+'<small>['+px(v.p/.97)+', '+px(v.top)+')</small>',pct(v.w),pct(v.rs),pct(v.h),sub.join(' / ')||'—',labels[state],revealed?result:'<button class="pick '+(mine===s?'on':'')+'" data-code="'+s+'" '+(!pos?'disabled':'')+'>我选它</button>'];
 return '<tr class="'+(risk?'chosen':'')+'">'+fields.map((v,j)=>'<td data-field="'+titles[j]+'">'+v+'</td>').join('')+'</tr>'}).join('');
 $('skip').disabled=revealed;
 $('note').textContent=revealed?('账户本批次模拟净收益 '+rv(chosen?d.stocks[chosen[0]].result*chosen[3]:0)+'。每行展示独立使用 1R 的假设结果，包括未入选股票。'):'分项名次按表中三个指标顺序列出。结果默认隐藏，可先记录自己的选择。';
}
$('body').onclick=e=>{if(e.target.dataset.code){mine=e.target.dataset.code;paint()}};
$('reveal').onclick=()=>{revealed=!revealed;paint()};$('skip').onclick=()=>{mine='skip';paint()};
$('dates').onchange=e=>show(+e.target.value);$('next').onclick=()=>show(index+1);$('prev').onclick=()=>show(index-1);
for(const id of ['mode','filter','search'])$(id).oninput=()=>filter(subset[index]?.date);
$('clear').onclick=()=>{$('search').value=$('filter').value='';filter('2023-02-09')};
filter('2023-02-09')
</script></body></html>
