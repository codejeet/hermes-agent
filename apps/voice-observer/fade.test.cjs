'use strict';
const {test}=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const ctx={Date,Intl};vm.createContext(ctx);vm.runInContext(fs.readFileSync(__dirname+'/index.html','utf8').match(/<script id="thread-core">([\s\S]*?)<\/script>/)[1],ctx);const C=ctx.ThreadCore;
const job=(id,status='completed',parent_id='',updated_at=1000)=>({id,status,parent_id,updated_at});
const ids=jobs=>Array.from(jobs,j=>j.id);
test('completed card persists and gradually fades for four minutes, then entirely disappears',()=>{
 const jobs=[job('done')],times=new Map([['done',1000]]);
 assert.deepEqual(ids(C.cardJobs(jobs,false,times,1000)),['done']);
 assert.equal(C.cardOpacity(jobs,jobs[0],false,times,1000),1);
 const middle=C.cardOpacity(jobs,jobs[0],false,times,1120);assert(middle<1&&middle>.2);
 assert.deepEqual(ids(C.cardJobs(jobs,false,times,1239)),['done']);
 assert.deepEqual(ids(C.cardJobs(jobs,false,times,1240)),[]);
 assert.deepEqual(ids(C.cardJobs(jobs,true,times,1300)),['done']);
 assert.equal(C.cardOpacity(jobs,jobs[0],true,times,1300),1);
});
test('completion clock survives polling, is cleared on resume, and restarts on next completion',()=>{
 const running=[job('task','running')],done=[job('task')];
 let times=C.syncCompletionTimes(done,running,new Map(),1000);assert.equal(times.get('task'),1000);
 times=C.syncCompletionTimes([job('task','completed','',1100)],done,times,1100);assert.equal(times.get('task'),1000);
 times=C.syncCompletionTimes(running,done,times,1200);assert.equal(times.has('task'),false);
 times=C.syncCompletionTimes(done,running,times,1300);assert.equal(times.get('task'),1300);
 assert.equal(C.syncCompletionTimes(done,[],new Map(),1100).get('task'),1000);
 assert.equal(C.syncCompletionTimes([{id:'no-time',status:'completed'}],[],new Map(),1100).get('no-time'),1100);
});
test('recent worker completion keeps an older completed parent visible without fading live or failed branches',()=>{
 const jobs=[job('parent'),job('child','completed','parent',1200)],times=new Map([['parent',1000],['child',1200]]);
 assert.deepEqual(ids(C.cardJobs(jobs,false,times,1300)),['parent','child']);
 assert.deepEqual(ids(C.cardJobs(jobs,false,times,1440)),[]);
 for(const status of ['running','queued','failed']){
  const live=[jobs[0],job('child',status,'parent')];assert.deepEqual(ids(C.cardJobs(live,false,times,1500)),['parent','child']);
  assert.equal(C.cardOpacity(live,live[0],false,times,1500),1);
 }
});
test('completion preserves full card size and manual expansion rather than replacing it with a plus row',()=>{
 const before=[job('parent','running'),job('child','running','parent')],done=before.map(j=>({...j,status:'completed'}));
 const expanded=C.syncExpanded(done,before,new Map([['parent',true],['child',true]]));
 assert.equal(expanded.get('parent'),true);assert.equal(expanded.get('child'),true);
});
