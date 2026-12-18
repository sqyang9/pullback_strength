const fs=require('node:fs'),path=require('node:path'),url=require('node:url'),assert=require('node:assert/strict');
const {chromium}=require(path.join(process.env.USERPROFILE,'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));
(async()=>{
const browser=await chromium.launch({channel:'chrome',headless:true,args:['--disable-gpu','--disable-background-networking']});
try{
const p=await browser.newPage({viewport:{width:1180,height:850}});
const errors=[];p.on('pageerror',e=>errors.push(e.message));
await p.goto(url.pathToFileURL(path.join(__dirname,'同批选股复盘.html')).href);
let count=async()=>await p.locator('#dates option').count();
assert.equal(await count(),430);
assert(!await p.locator('#body').innerText().then(t=>t.includes('30.14R')));
await p.click('.pick[data-code="603083"]');assert.match(await p.locator('#self').innerText(),/603083/);
await p.click('#reveal');assert.match(await p.locator('#body').innerText(),/30.14R/);
await p.screenshot({path:path.join(__dirname,'preview.png'),fullPage:true});
await p.click('#next');assert.equal(await p.locator('#self').innerText(),'');
await p.selectOption('#filter','attempt');assert.equal(await count(),110);
await p.selectOption('#mode','reserve');assert.equal(await count(),165);
await p.fill('#search','ZZZZZZ');assert.equal(await count(),0);assert(await p.locator('#main').isHidden());
await p.click('#clear');await p.fill('#search','2024-10-14');assert.equal(await count(),1);
await p.click('#skip');assert.match(await p.locator('#self').innerText(),/放弃/);
await p.emulateMedia({colorScheme:'dark'});await p.setViewportSize({width:375,height:800});
assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
await p.screenshot({path:path.join(__dirname,'preview-mobile.png')});
await p.click('#reveal');assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
assert.deepEqual(errors,[]);console.log('PASS 430 days, 110/165 attempts, choice, abstention, reveal, filters and phone.')
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
