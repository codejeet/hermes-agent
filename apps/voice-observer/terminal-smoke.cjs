const {chromium}=require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH || '/usr/bin/google-chrome-stable',args:['--no-sandbox']});
 const page=await browser.newPage({viewport:{width:1440,height:960}});const errors=[];page.on('pageerror',e=>errors.push(e.message));
 const url=process.env.VOICE_OBSERVER_URL || 'http://127.0.0.1:18192/';
 await page.goto(url);await page.waitForFunction(()=>document.querySelectorAll('#timeline .event').length>0);
 await page.locator('#pause').click();
 const tail=()=>page.locator('#terminal-screen').evaluate(e=>({top:e.scrollTop,bottom:e.scrollHeight-e.scrollTop-e.clientHeight,client:e.clientHeight,height:e.scrollHeight}));
 assert((await tail()).client>200);assert((await tail()).bottom<48);
 await page.locator('#terminal-screen').evaluate(e=>e.scrollTop=0);await page.waitForTimeout(100);
 assert.equal(await page.locator('#follow').innerText(),'Scrollback');
 await page.locator('#latest').click();await page.waitForTimeout(100);assert((await tail()).bottom<48);
 const count=await page.locator('#timeline .event').count();assert(count>0);
 await page.screenshot({path:'/tmp/voice-observer-terminal-desktop.png'});
 await page.setViewportSize({width:390,height:844});await page.screenshot({path:'/tmp/voice-observer-terminal-mobile.png'});
 assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));assert((await tail()).client>150);
 await page.setViewportSize({width:1440,height:960});
 // Isolated response fixture exercises rollover + fresh arrivals without polluting real data.
 const events=Array.from({length:80},(_,i)=>({kind:'commentary',at:100+i,text:`Worker line ${i}: reading test output\nSecond line ${i}`}));
 let fixture={mode:'live',jobs:[{id:'worker',parent_id:'parent',request:'Test worker',status:'running',created_at:100,events}]};
 await page.route('**/api/threads',r=>r.fulfill({json:fixture}));await page.reload();await page.waitForFunction(()=>document.querySelectorAll('#timeline .event').length===80);
 assert((await tail()).bottom<48);assert.equal(await page.locator('.thread[data-worker="true"]').count(),1);
 await page.locator('#terminal-screen').evaluate(e=>e.scrollTop=200);await page.waitForTimeout(150);const before=await tail();
 fixture={...fixture,jobs:[{...fixture.jobs[0],events:[...events.slice(60),{kind:'commentary',at:181,text:'Fresh appended output'}]}]};
 await page.waitForFunction(()=>document.querySelectorAll('#timeline .event').length===81);
 assert(Math.abs((await tail()).top-before.top)<2,'scrollback preserved on append');
 assert(await page.locator('#timeline').innerText().then(t=>t.includes('Worker line 0')),'rollover retained');
 await page.locator('#latest').click();await page.waitForTimeout(100);assert((await tail()).bottom<48);
 fixture.jobs[0].events.push({kind:'tool_completed',at:182,text:'terminal returned.',output_excerpt:'12 passed in 0.8s'});await page.waitForFunction(()=>document.querySelectorAll('#timeline .event').length===82);assert((await tail()).bottom<48,'auto follows append');assert.equal(await page.locator('.event-output').innerText(),'12 passed in 0.8s');
 assert.deepEqual(errors,[]);console.log(JSON.stringify({passed:true,liveEvents:count,checks:['real tailnet render','desktop/mobile','terminal sizing','follow latest','scrollback retention','rolling history','worker label','no JS errors']}));await browser.close();
})().catch(e=>{console.error(e);process.exit(1)});

