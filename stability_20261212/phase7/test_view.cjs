const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert')
const page=fs.readFileSync(__dirname+'/趋势复盘.html','utf8')
const els={}
class El{
 constructor(){this.children=[];this.selectedIndex=0;this.innerHTML=''}
 add(e){this.children.push(e)}
 get value(){return this.children[this.selectedIndex]?.value||this.input||''}
 set value(v){this.input=v}
 replaceChildren(){this.children=[];this.selectedIndex=0}
}
const context={document:{getElementById:x=>els[x]??=new El()},Option:class{constructor(s,v){this.value=v}}}
vm.runInNewContext(page.split('<script>')[1].split('</script>')[0],context)
assert(els.head.textContent.includes('300889')&&els.group.value==='frozen'&&els.ledger.innerHTML.includes('跟踪减仓'))
let n=0
for(let i=0;i<els.group.children.length;i++){
 els.group.selectedIndex=i;els.group.onchange()
 for(let j=0;j<els.choice.children.length;j++){
  els.choice.selectedIndex=j;els.choice.onchange();n++
  assert(els.plot.innerHTML.includes('circle')&&!/NaN|undefined/.test(els.plot.innerHTML))
  assert(els.ledger.innerHTML.includes('买入'))
 }
}
els.query.value='invalid';els.query.oninput();assert(!els.choice.children.length)
console.log(n,'charts pass')
