const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert')
const page=fs.readFileSync(__dirname+'/回踩观察.html','utf8')
const els={}
class El{
 constructor(){this.children=[];this.selectedIndex=0;this.innerHTML='';this.value=''}
 add(e){this.children.push(e)}
 replaceChildren(){this.children=[];this.selectedIndex=0}
}
const context={document:{getElementById:x=>els[x]??=new El()},Option:class{constructor(s,v){this.value=v}}}
vm.runInNewContext(page.split('<script>')[1].split('</script>')[0],context)
assert(els.title.textContent.includes('300444'))
els.compare.onclick();assert(els.title.textContent.includes('601966'))
const n=els.pick.children.length
for(let j=0;j<n;j++){
 els.pick.selectedIndex=j;els.pick.onchange()
 assert(!els.out.textContent&&!/NaN|undefined/.test(els.plot.innerHTML))
 els.show.onclick();assert(els.out.textContent&&!/NaN|undefined/.test(els.plot.innerHTML))
}
for(let q of ['三项共振','持续收缩','趋势初期','绿市','红市']){
 els.screen.value=q;els.screen.onchange();assert(!els.body.hidden)
}
els.q.value='invalid';els.q.oninput();assert(els.body.hidden)
console.log(n,'signals checked, hidden and visible')
