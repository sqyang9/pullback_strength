<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>突破回踩 · 双策略逐笔复盘</title>
<style>
:root{--fg:#122f44;--mut:#526b7c;--bg:#fff;--paper:#f3f6fa;--line:#dbe4ec;--a:#4956b0;--b:#007267;--p:#ab5d00;--up:#d45749;--down:#298d73;--band:#e5f2ff}
@media(prefers-color-scheme:dark){:root{--fg:#eff6f9;--mut:#afc6d2;--bg:#11212b;--paper:#08161f;--line:#304958;--a:#aabaff;--b:#60dfd4;--p:#f6b765;--up:#ff8070;--down:#48c79f;--band:#20394d}}
*{box-sizing:border-box}body{background:var(--paper);color:var(--fg);font:15px/1.55 "Microsoft YaHei",sans-serif;margin:0;font-variant-numeric:tabular-nums}
main{max-width:1240px;margin:0 auto;padding:20px}h1,h2,p{margin:0}h1{font-size:24px}h2{font-size:20px}small,.note{color:var(--mut);font-size:13px}
header,.flex,nav,.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}header,.row{justify-content:space-between}nav{margin:16px 0 10px}select,input,button{font:inherit;border-radius:6px;border:1px solid var(--line);padding:7px 10px;background:var(--bg);min-width:0;max-width:100%;color:var(--fg)}button,select{cursor:pointer}button:hover,button.sel{color:var(--b);border-color:var(--b)}input{width:176px}#pick{flex:1 1 320px}section{background:var(--bg);padding:18px 20px;border-radius:12px;margin-top:12px}
.tags{gap:6px}.tags button{font-size:13px;padding:5px 10px}#chart{height:clamp(310px,43vh,480px);width:100%;touch-action:pan-y}svg text{fill:var(--mut);font:12px "Microsoft YaHei",sans-serif}
.a,.b{font-weight:600}.a{color:var(--a)}.b{color:var(--b)}
#tip{min-height:24px;text-align:center;font-size:14px;color:var(--mut)}
.terms{margin:10px 0}.trade{display:grid;grid-template-columns:1.05fr 1.45fr 1.45fr 1.5fr .85fr;gap:10px;border-top:1px solid var(--line);align-items:center;padding:12px 0 6px}
.trade b{display:block}.trade strong{font-size:18px;text-align:right}.skip{grid-column:2/5;color:var(--mut)}.spaced{margin-top:12px}.pill{font-size:13px;color:var(--mut)}
@media(max-width:690px){main{padding:10px}section{padding:12px}h1{font-size:20px}#pick{flex-basis:100%}.trade{grid-template-columns:1fr 1fr;font-size:14px}.trade strong{grid-row:1;grid-column:2}.skip{grid-column:1/3}input{flex-grow:1}.reason{grid-column:1/3}.trade small{font-size:12px}#tip{min-height:42px}button,select{min-height:40px}}
</style>
<main>
<header><h1>突破回踩　/　买卖点复盘</h1><p class="note">1,702 条历史信号　·　2017.01 — 2026.07　·　模拟成交</p></header>
<nav><select id="year" aria-label="首次确认年"><option value="">全部确认年</option></select>
<select id="group" aria-label="成交情况"><option value="">全部情况</option><option>两者成交</option><option>仅原策略成交</option><option>仅转强成交</option><option>均未成交</option><optgroup label="仅原策略成交的原因"><option value="above">收涨触及上限</option><option value="broken">等待中破位</option><option value="other">其他未入场原因</option></optgroup></select>
<input id="query" type="search" aria-label="代码或简称" placeholder="输入代码或简称">
<button id="reset">清空</button><span id="count"></span></nav>
<p id="sample" class="note" style="margin-bottom:10px" aria-live="polite"></p>
<div class="flex"><select id="pick" aria-label="突破案例"></select><button id="prev">上一个</button><button id="next">下一个</button></div>
<div class="flex tags spaced" id="examples"></div>
<section id="detail"><div class="row"><h2 id="title"></h2><div class="flex"><button id="zoom">放大买点</button><label><input type="checkbox" checked id="guard" style="width:auto"> 保护线</label></div></div>
<p id="facts" class="note"></p>
<div class="flex terms"><span class="a">原策略</span><span class="b">等待转强</span><span class="pill">▲ 买入　▼ 卖出　◆ 共同卖点</span><span style="color:var(--p)">前高虚线</span><span class="pill">浅色带为合规区间　/　红涨绿跌</span></div>
<svg id="chart" role="img" aria-label="历史日线及两种模拟买卖点"></svg>
<div id="tip"></div><div id="trades" aria-live="polite"></div></section>
<p class="note spaced">图中均为首次确认日价格坐标（元），标记含 0.10% 单边滑点，净 R 另扣 0.20% 往返费用。股票简称取自本地快照。收益以各自成交价到前高的初始风险计，不等于账户收益。三角位置用模拟成交价，可能略超出当日 K 线。</p>
<p class="note spaced">原策略在首次确认后次日开盘模拟。等待转强最多等 5 根，期间不能跌破前高，首次收涨且收盘在价带后次日开盘模拟。两种策略开盘及滑点后都须符合 3% ≤ 风险 &lt; 5%，且低于突破收盘。保护线从入场价初始化，取前高与持有期最高收盘的 85% 中较高值，次日生效。最迟到首次确认后第 60 根收盘。图中价带上端不含，显示数值已四舍五入。</p>
</main>
<script type="application/json" id="db">__DATA__</script>
<script>
const $=s=>document.getElementById(s), data=JSON.parse($('db').textContent),dt=(r,i)=>r.bars[i][0],num=x=>x.toFixed(3),net=t=>t.b==null?'未成交':(t.r>=0?'+':'')+t.r.toFixed(2)+'R';
let list=[],cur=0,zoom=false,track=null;
const demos=[['300889','2025-07-04','晚买少赚'],['600410','2026-03-19','避开破位'],['301018','2024-11-04','强势踏空'],['301123','2025-07-18','新增机会'],['300654','2023-02-24','最大赢家'],['300378','2025-02-25','两次止损'],['300203','2025-05-16','浮盈回吐'],['300050','2024-09-13','开盘越界']];
for(let year=2026;year>=2017;year--)$('year').add(new Option(year+' 年',String(year)));
for(const [s,d,label] of demos){let btn=document.createElement('button');btn.textContent=label;btn.onclick=()=>reset(s,d);btn.dataset.id=s+d;$('examples').append(btn)}
function reset(s,d){$('year').value=$('group').value=$('query').value='';filter(s,d)}
function filter(s,d){
 const q=$('query').value.trim().toLowerCase(),g=$('group').value,y=$('year').value;
 const kind=r=>!r.reason?'':r.reason==='等待中跌破前高'?'broken':r.reason==='有收涨日触及或超过上限'?'above':'other';
 list=data.filter(r=>(!g||r.g===g||kind(r)===g)&&dt(r,r.j).startsWith(y)&&(r.s+r.n).toLowerCase().includes(q));
 const stats=k=>{const filled=list.filter(r=>r[k].b!=null),sum=filled.reduce((v,r)=>v+r[k].r,0);return filled.length+' 笔 '+(sum>0?'+':'')+sum.toFixed(2)+'R'};
 $('sample').textContent=list.length?'本组按首次确认日筛选，跨年归属与买入年表可能不同　·　原策略 '+stats('a')+'　·　等待转强 '+stats('b'):'';
 const pick=$('pick');pick.replaceChildren();const frag=document.createDocumentFragment();
 list.forEach((r,i)=>frag.append(new Option(dt(r,r.j)+'　'+r.s+' '+r.n+'　原 '+net(r.a)+'　等 '+net(r.b),i)));pick.append(frag);
 $('detail').hidden=!list.length;pick.disabled=$('prev').disabled=$('next').disabled=!list.length;
 if(!list.length){$('count').textContent='没有匹配的信号';track=null;return}
 show(Math.max(0,list.findIndex(r=>r.s===s&&dt(r,r.j)===d)));
}
function show(i){
 cur=(i+list.length)%list.length;$('pick').value=String(cur);const r=list[cur];
 $('count').textContent=(cur+1)+' / '+list.length;
 $('title').textContent=r.s+' '+r.n+'　·　'+r.g;
 $('facts').textContent='突破 '+dt(r,r.i)+'　确认 '+dt(r,r.j)+'　转强 '+(r.t==null?'未触发':dt(r,r.t))+'　前高 '+num(r.p)+'　价带 ['+num(r.p/.97)+', '+num(Math.min(r.c0,r.p/.95))+')'+(r.reason&&r.b.why==='五根内未转强'?'　·　'+r.reason:'');
 [...$('examples').children].forEach(b=>b.classList.toggle('sel',b.dataset.id===r.s+dt(r,r.j)));
 $('trades').innerHTML=['a','b'].map(k=>{let t=r[k],name=k==='a'?'原策略':'等待转强';
 return '<div class="trade"><span class="'+k+'">'+name+'</span>'+(t.b==null?'<div class="skip">'+t.why+(t.at==null?'':'　'+dt(r,t.at)+' 开盘 '+num(t.op))+'</div>':
 '<div><small>'+dt(r,t.b)+'</small><b>买入 '+num(t.bp)+'</b></div><div><small>'+dt(r,t.e)+'</small><b>卖出 '+num(t.ep)+'</b></div><div class="reason">'+t.why+'<br><small>初始风险 '+(100*t.w).toFixed(2)+'%</small></div>')+'<strong class="'+k+'">'+net(t)+'</strong></div>'}).join('');
 draw();
}
function draw(){
 if(!list.length)return;
 let r=list[cur],s=$('chart'),W=s.clientWidth,H=s.clientHeight,B=r.bars,lo=zoom?r.j-6:0,hi=zoom?r.j+10:B.length-1;
 const arr=B.slice(lo,hi+1),values=arr.flatMap(x=>[x[2],x[3]]);values.push(r.p,r.p/.95);
 let min=Math.min(...values),max=Math.max(...values),pad=(max-min)*.1;
 max+=pad;min-=pad;
 const right=W-12, left=55,top=41,bottom=H-32,dx=(right-left)/(hi-lo+1),X=i=>left+(i-lo+.5)*dx,Y=v=>top+(max-v)/(max-min)*(bottom-top);
 const line=(x,y,x2,y2,c,more='')=>'<line x1="'+x+'" y1="'+y+'" x2="'+x2+'" y2="'+y2+'" stroke="var(--'+c+')" '+more+'/>',
 label=(x,y,t,a='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+a+'">'+t+'</text>';
 const band=Math.min(r.c0,r.p/.95),begin=Math.max(X(r.i),left);
 let parts=['<rect x="'+begin+'" y="'+Y(band)+'" width="'+(right-begin)+'" height="'+Math.max(0,Y(r.p/.97)-Y(band))+'" fill="var(--band)"/>'];
 for(let j=0;j<=5;j++){let v=min+(max-min)*j/5,y=Y(v);parts.push(line(left,y,right,y,'line'),label(left-6,y+4,v.toFixed(2),'end'))}
 for(let i=lo;i<=hi;i+=Math.max(1,Math.ceil((hi-lo+1)*84/(right-left))))parts.push(label(Math.min(right-18,X(i)),H-9,B[i][0].slice(5)));
 parts.push(line(begin,Y(r.p),right,Y(r.p),'p','stroke-width="1.6" stroke-dasharray="6 3"'));
 let last=-100;
 for(let [i,l] of [[r.i,'突破'],[r.j,'确认'],[r.t,'转强']]){if(i==null||i<lo)continue;const x=X(i),yy=x-last<40?32:14;last=yy==32?-100:x;parts.push(line(x,yy+4,x,bottom,'mut','opacity=".55" stroke-dasharray="3 3"'),label(x,yy,l))}
 for(let i=lo;i<=hi;i++){let [d,o,h,l,c]=B[i],col=c>=o?'up':'down';parts.push(line(X(i),Y(h),X(i),Y(l),col),line(X(i),Y(o),X(i),Y(c)+.05,col,'stroke-width="'+Math.max(1,dx*.62)+'" stroke-linecap="square"').replace('square','butt'));if(Math.abs(Y(o)-Y(c))<1)parts.push(line(X(i)-dx*.31,Y(o),X(i)+dx*.31,Y(o),col))}
 const marker=(i,p,d,k)=>{if(i>hi)return;let x=X(i),y=Y(p);let pts=d==0?'0,-8 7,0 0,8 -7,0':'0,'+(-8*d)+' 7,'+6*d+' -7,'+6*d;
 parts.push('<polygon transform="translate('+x+' '+y+')" points="'+pts+'" stroke="var(--bg)" stroke-width="1.5" fill="var(--'+k+')"/>')};
 const common=r.a.e!=null&&r.a.e===r.b.e&&r.a.ep===r.b.ep;
 for(const k of ['a','b']){let t=r[k];if(t.b==null)continue;
 if($('guard').checked){let peak=t.bp,pts=[];for(let i=t.b;i<=Math.min(hi,t.e);i++){let y=Y(Math.max(r.p,peak*.85));pts.push((X(i)-dx/2)+','+y,(X(i)+dx/2)+','+y);peak=Math.max(peak,B[i][4])}
 parts.push('<polyline points="'+pts.join(' ')+'" fill="none" stroke="var(--'+k+')" stroke-width="1.6" stroke-dasharray="4 2"/>')}
 marker(t.b,t.bp,1,k);if(!common)marker(t.e,t.ep,-1,k)}
 if(common)marker(r.a.e,r.a.ep,0,'fg');
 parts.push('<g id="cross"></g>');s.innerHTML=parts.join('');
 track=i=>{i=Math.min(hi,Math.max(lo,i));let [d,o,h,l,c]=B[i];$('tip').textContent=d+'　开 '+num(o)+'　高 '+num(h)+'　低 '+num(l)+'　收 '+num(c);
 $('cross').innerHTML=line(X(i),top,X(i),bottom,'mut','opacity=".35"')};
 s.onpointermove=e=>track(lo+Math.floor((e.clientX-s.getBoundingClientRect().left-left)/dx));
 track(r.j)
}
$('pick').onchange=e=>show(+e.target.value);$('prev').onclick=()=>show(cur-1);$('next').onclick=()=>show(cur+1);
for(let id of ['year','group','query'])$(id).oninput=()=>filter();
$('reset').onclick=()=>reset();$('guard').onchange=draw;$('zoom').onclick=()=>{zoom=!zoom;$('zoom').textContent=zoom?'完整窗口':'放大买点';draw()};
window.addEventListener('resize',draw);reset('300889','2025-07-04');
</script></html>
