'use strict';
const {chromium}=require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH || '/usr/bin/google-chrome-stable',args:['--no-sandbox']});
 try{
  const url=process.env.VOICE_OBSERVER_URL || 'http://127.0.0.1:18192/',results=[];
  for(const viewport of [{width:1600,height:1000},{width:390,height:844}]){
   const page=await browser.newPage({viewport}),errors=[];page.on('pageerror',e=>errors.push(e.message));
   await page.goto(url);await page.waitForFunction(()=>document.querySelector('#connection-label').textContent!=='Connecting');
   const live=await page.evaluate(async()=>{const data=await(await fetch('/api/threads')).json();return {mode:data.mode,total:data.jobs.length,visible:document.querySelectorAll('.thread').length,fadeCode:typeof ThreadCore.cardOpacity==='function'};});
   assert(live.fadeCode,'updated code served by live endpoint');
   await page.screenshot({path:`/tmp/voice-fade-live-${viewport.width}.png`});
   // Isolated response fixtures and client clock; nothing writes to the actual feed.
   const base=Date.now()/1000;
   const mk=(id,parent_id='',status='running')=>({id,parent_id,status,request:id,created_at:base-30,updated_at:base,events:[{at:base,kind:'commentary',text:id+' activity'}]});
   const fixture={mode:'live',jobs:[mk('task'),mk('worker','task'),mk('leaf','worker'),mk('solo'),mk('failed','','failed')]};
   await page.addInitScript(()=>{const realNow=Date.now;window.testOffset=0;Date.now=()=>realNow()+window.testOffset;});
   await page.route('**/api/threads',r=>r.fulfill({json:fixture}));await page.reload();
   const thread=id=>page.locator('.thread[data-job-id="'+id+'"]'),toggle=page.getByRole('switch',{name:'Show completed'});
   await thread('leaf').waitFor();await thread('leaf').click();await page.mouse.move(0,0);
   assert.equal(await toggle.getAttribute('aria-checked'),'false');
   fixture.jobs[0].status='completed';
   await page.waitForFunction(()=>document.querySelector('.thread[data-job-id="task"]').dataset.status==='completed');
   assert(await thread('leaf').isVisible(),'active workers keep parent context');
   fixture.jobs[1].status='completed';fixture.jobs[2].status='completed';fixture.jobs[3].status='completed';
   await page.waitForFunction(()=>document.querySelector('.thread[data-job-id="solo"]').dataset.status==='completed');
   assert(await thread('leaf').isVisible(),'completed descendants stay expanded');
   assert((await thread('solo').boundingBox()).height>=100,'completed card remains full-size');
   const opacity=()=>thread('solo').evaluate(el=>Number(getComputedStyle(el.parentElement).opacity));
   assert(await opacity()>.95);
   await page.evaluate(()=>window.testOffset=120000);await page.waitForTimeout(1200);
   const midpoint=await opacity();assert(midpoint>.5&&midpoint<.7,'gradual midpoint fade');
   assert(await thread('task').isVisible());
   await page.screenshot({path:`/tmp/voice-fade-midpoint-${viewport.width}.png`});
   await toggle.click();assert.equal(await opacity(),1,'switch restores full brightness during fade');await toggle.click();
   await page.evaluate(()=>window.testOffset=238000);await page.waitForTimeout(1100);
   // Use 245 seconds to clear the four-minute deadline plus asynchronous polling jitter.
   await page.evaluate(()=>window.testOffset=245000);
   await page.waitForFunction(()=>!document.querySelector('.thread[data-job-id="task"]')&&!document.querySelector('.thread[data-job-id="solo"]'));
   assert.equal(await thread('worker').count(),0,'whole completed subtree removed');
   assert.equal(await page.locator('#request').innerText(),'leaf','selected log preserved');assert(await thread('failed').isVisible());
   await page.screenshot({path:`/tmp/voice-fade-hidden-${viewport.width}.png`});
   await toggle.click();assert(await thread('task').isVisible());assert(await thread('leaf').isVisible());assert.equal(await opacity(),1);
   await page.waitForTimeout(1200);assert(await thread('task').isVisible(),'restoration survives polling');
   await toggle.click();assert.equal(await thread('task').count(),0);
   fixture.jobs[2].status='running';await thread('leaf').waitFor();assert(await thread('task').isVisible(),'resumed work restores ancestors');
   fixture.jobs[2].status='completed';await page.waitForFunction(()=>document.querySelector('.thread[data-job-id="leaf"]').dataset.status==='completed');
   assert(await thread('task').isVisible(),'re-completion starts a fresh grace period');
   await page.evaluate(()=>window.testOffset=490000);await page.waitForFunction(()=>!document.querySelector('.thread[data-job-id="task"]'));
   fixture.jobs.forEach(j=>j.updated_at=base-600);
   await page.reload();await thread('failed').waitFor();assert.equal(await thread('solo').count(),0,'old completions hidden on reload');
   await page.locator('[data-filter="finished"]').click();assert(await thread('solo').isVisible(),'Finished reveals history');assert.equal(await toggle.getAttribute('aria-checked'),'true');assert.equal(await opacity(),1);
   await page.screenshot({path:`/tmp/voice-fade-restored-${viewport.width}.png`});
   assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));assert.deepEqual(errors,[]);
   results.push({viewport,live,midpointOpacity:midpoint,passed:true});await page.close();
  }
  console.log(JSON.stringify({passed:true,results,checks:['four-minute clock-advanced fade','full-size cards','nested completion','whole-card disappearance','Show completed restoration','Finished history restoration','selected terminal retained','resumed work resets timer','old history hidden on reload','desktop/mobile','no JS errors']}));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});
