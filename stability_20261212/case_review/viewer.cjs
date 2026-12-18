const fs=require('node:fs'),path=require('node:path'),url=require('node:url');
const load=f=>fs.readFileSync(path.join(__dirname,f),'utf8');
const dest=path.join(__dirname,'买卖点复盘.html');
const data=JSON.parse(load('data.json')), reasons=JSON.parse(load('skip_reasons.json'));
for(const r of data) if(reasons[r.id])r.reason=reasons[r.id];
const json=JSON.stringify(data).replaceAll('<','\\u003c');
fs.writeFileSync(dest,load('viewer.tpl').replace('__DATA__',()=>json));
if (!process.argv.includes('--test'))process.exit(0);
const home=process.env.USERPROFILE;
const {chromium}=require(path.join(home,'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));
(async()=>{
const browser=await chromium.launch({channel:'chrome',headless:true,args:['--disable-gpu','--disable-background-networking']});
try{
let page=await browser.newPage({viewport:{width:1130,height:850}});
const errors=[];page.on('pageerror',err=>errors.push(err.message));
await page.goto(url.pathToFileURL(dest).href);
const assert=require('node:assert/strict');
let count=async()=>await page.locator('#pick option').count();
assert.equal(await count(),1702);
await page.screenshot({path:path.join(__dirname,'preview.png'),fullPage:true});
await page.selectOption('#group','above');assert.equal(await count(),329);
await page.selectOption('#year','2024');assert.equal(await count(),65);
assert.match(await page.textContent('#sample'),/105\.59R/);
await page.selectOption('#group','broken');assert.equal(await count(),52);
await page.click('#reset');
await page.selectOption('#group','两者成交');assert.equal(await count(),287);
await page.selectOption('#year','2025');assert.equal(await count(),83);
await page.fill('#query','zzzzzz');assert.equal(await count(),0);assert(await page.isHidden('#detail'));
await page.fill('#query','300889');assert.equal(await count(),1);
await page.click('#zoom');await page.uncheck('#guard');
await page.click('#reset');await page.click('#next');await page.click('#prev');
for(let i=0;i<8;i++){await page.locator('#examples button').nth(i).click();assert(await page.locator('#chart polygon').count()>=1)}
await page.setViewportSize({width:375,height:840});await page.emulateMedia({colorScheme:'dark'});await page.click('#zoom');
assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
await page.screenshot({path:path.join(__dirname,'preview-mobile.png'),fullPage:true});
assert.deepEqual(errors,[]);console.log('PASS',fs.statSync(dest).size, 'bytes. 1702 signals, annual and outcome filters, empty results, 8 cases, zoom, stop, mobile.');
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
