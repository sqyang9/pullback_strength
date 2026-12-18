const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert')
const page=fs.readFileSync(__dirname+'/强弱复盘.html','utf8')
const els={}
class El{
 constructor(){this.children=[];this.selectedIndex=0}
 add(e){this.children.push(e)}
 get value(){return this.children[this.selectedIndex].value}
 set value(v){this.selectedIndex=this.children.findIndex(x=>x.value===v)}
 append(c){this.children.push(c)}
 replaceChildren(){this.children=[]}
 insertRow(){let r=new El();this.append(r);return r}
}
const context={document:{getElementById:x=>els[x]??=new El(),createElement:()=>new El()},Option:class{constructor(s,v){this.value=v}}}
vm.runInNewContext(page.split('<script>')[1].split('</script>')[0],context)
assert.equal(els.day.value,'2023-02-09')
els.day.selectedIndex=0;els.day.onchange()
let n=0
for(let i=0;i<277;i++){
 assert.equal(els.day.selectedIndex,i);assert.ok(els.answers.hidden)
 els.reveal.onclick();assert.ok(!els.answers.hidden)
 let k=els.ideas.children[0].children.length-1
 assert.equal(els.orders.children[0].children.length-1,k);n+=k
 if(i<276)els.next.onclick()
}
assert.ok(els.next.disabled);assert.equal(n,690)
els.prev.onclick();assert.equal(els.day.selectedIndex,275);assert.ok(els.answers.hidden)
console.log('277 days, 690 order rows, reveal and navigation OK')
