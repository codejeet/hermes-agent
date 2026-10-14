'use strict';
const {chromium}=require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH || '/usr/bin/google-chrome-stable',args:['--no-sandbox']});
 try{
  const page=await browser.newPage({viewport:{width:1500,height:950}}), errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(process.env.VOICE_OBSERVER_URL || 'http://127.0.0.1:18192/');
  await page.waitForSelector('#timeline .event');
  const data=await page.evaluate(()=>fetch('/api/threads').then(r=>r.json()));
  const job=data.jobs.find(j=>j.source==='live'&&j.events.some(e=>e.tool==='skill_view'&&/hermes-agent/.test(e.text)));
  assert(job,'real live job includes skill name, not just generic callback');
  await page.locator('.thread').filter({hasText:job.request.slice(0,28)}).first().click();
  const target=page.locator('#timeline .event').filter({hasText:'hermes-agent'}).filter({hasText:'skill_view'}).first();
  await target.scrollIntoViewIfNeeded();
  await page.screenshot({path:'/tmp/voice-enriched-desktop.png'});
  await page.setViewportSize({width:390,height:844});await target.scrollIntoViewIfNeeded();
  await page.screenshot({path:'/tmp/voice-enriched-mobile.png'});
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  // Test delayed enrichment in an isolated browser response, never the actual feed.
  let fixture={mode:'live',jobs:[{id:'job',status:'running',request:'Enrichment fixture',events:[{id:'stable-call',at:1,kind:'tool_started',tool:'read_file',text:'Running read_file.'}]}]};
  await page.route('**/api/threads',r=>r.fulfill({json:fixture}));await page.reload();
  await page.waitForFunction(()=>document.querySelectorAll('#timeline .event').length===1);
  fixture.jobs[0].events[0].text='Called read_file.\npath: src/widget.py';
  await page.waitForFunction(()=>document.querySelector('#timeline').textContent.includes('src/widget.py'));
  assert.equal(await page.locator('#timeline .event').count(),1,'enrichment replaces in place');
  assert(!(await page.locator('#timeline').innerText()).includes('Running read_file.'));
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({passed:true,checks:['actual live named skill visible','desktop/mobile screenshots','no page overflow','delayed detail replaces generic event','no JS errors']}));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});
