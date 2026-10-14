'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const context={Intl,Date};vm.createContext(context);
vm.runInContext(fs.readFileSync(__dirname+'/index.html','utf8').match(/<script id="thread-core">([\s\S]*?)<\/script>/)[1],context);
const C=context.ThreadCore;
const job=(id,parent_id='',status='running')=>({id,parent_id,status,request:id,created_at:1});
const ids=nodes=>nodes.map(n=>[n.job.id,ids(n.children)]);
const plain=v=>JSON.parse(JSON.stringify(v));
test('tree nests delegated workers beneath exact parents regardless of feed order',()=>{
 const jobs=[job('leaf','worker'),job('other'),job('worker','task'),job('task')];
 assert.deepEqual(plain(ids(C.buildTree(jobs))),[['other',[]],['task',[['worker',[['leaf',[]]]]]]]);
 assert.equal(jobs[0].children,undefined);
});
test('filtered workers retain ancestry as context, not unrelated siblings',()=>{
 const jobs=[job('task','','completed'),job('worker','task'),job('sibling','task','completed')];
 const tree=C.buildTree(jobs,'active','worker');
 assert.deepEqual(plain(ids(tree)),[['task',[['worker',[]]]]]);
 assert.equal(tree[0].context,true);assert.equal(tree[0].children[0].context,false);
});
test('missing parents remain visible and explicitly unattached; cycles terminate without losing jobs',()=>{
 const orphan=C.buildTree([job('orphan','absent')])[0];
 assert.equal(orphan.orphan,true);
 const tree=C.buildTree([job('a','b'),job('b','a'),job('self','self')]);
 const seen=[];const walk=nodes=>nodes.forEach(n=>{seen.push(n.job.id);walk(n.children)});walk(tree);
 assert.deepEqual(seen.sort(),['a','b','self']);
});
test('subtree activity includes nested workers, not unrelated work',()=>{
 const jobs=[job('root'),job('child','root'),job('grandchild','child'),job('other')];
 assert.deepEqual(plain(C.branchJobs(jobs,'root').map(j=>j.id)),['root','child','grandchild']);
});
test('new delegated worker never steals selection from its parent',()=>{
 const before=[job('parent')];const child={...job('child','parent'),created_at:2};
 assert.equal(C.selectId([...before,child],'parent',before),'parent');
});
test('completed branches remain full-size; live and unknown work stay open',()=>{
 const jobs=[job('done','','completed'),job('worker','done','observed'),job('leaf','worker','completed'),job('live'),job('unknown','','unknown')];
 const expanded=C.syncExpanded(jobs,[],new Map());
 for(const id of ['done','worker','leaf'])assert.equal(expanded.get(id),true,id);
 for(const id of ['live','unknown'])assert.equal(expanded.get(id),true,id);
});
test('completion preserves open branches and manual choices on later polls',()=>{
 const before=[job('task'),job('worker','task')];
 const done=before.map(j=>({...j,status:'completed'}));
 let expanded=C.syncExpanded(before,[],new Map());
 expanded=C.syncExpanded(done,before,expanded);
 assert.equal(expanded.get('task'),true);assert.equal(expanded.get('worker'),true);
 expanded.set('task',true);expanded.set('worker',true);
 expanded=C.syncExpanded(done,done,expanded);
 assert.equal(expanded.get('task'),true);assert.equal(expanded.get('worker'),true);
});
test('running descendants and completed branches stay open',()=>{
 const jobs=[job('task','','completed'),job('worker','task'),job('leaf','worker','queued')];
 let expanded=C.syncExpanded(jobs,[],new Map());assert.equal(expanded.get('task'),true);
 const done=jobs.map(j=>({...j,status:'completed'}));
 expanded=C.syncExpanded(done,jobs,expanded);assert.equal(expanded.get('task'),true);
 const resumed=done.map(j=>j.id==='leaf'?{...j,status:'running'}:j);
 expanded=C.syncExpanded(resumed,done,expanded);
 assert.equal(expanded.get('task'),true);assert.equal(expanded.get('worker'),true);
});
test('manual running folds persist, stale IDs are pruned and failed tasks remain full-size',()=>{
 const jobs=[job('task'),job('failed','','failed'),job('cancelled','','cancelled')];
 const expanded=C.syncExpanded(jobs,jobs,new Map([['task',false],['gone',true]]));
 assert.equal(expanded.get('task'),false);assert.equal(expanded.has('gone'),false);
 assert.equal(expanded.get('failed'),true);assert.equal(expanded.get('cancelled'),true);
});
test('completed cards and their finished subtrees disappear unless Show completed is enabled',()=>{
 const jobs=[job('done','','completed'),job('saved-worker','done','observed'),job('solo','','completed'),job('live'),job('failed','','failed')];
 assert.deepEqual(plain(C.cardJobs(jobs,false).map(j=>j.id)),['live','failed']);
 assert.deepEqual(plain(C.cardJobs(jobs,true)),jobs);
 assert.equal(jobs.length,5,'hiding does not delete history');
});
test('unfinished descendants keep their completed parent visible until they finish',()=>{
 const jobs=[job('task','','completed'),job('worker','task'),job('done-child','task','completed')];
 assert.deepEqual(plain(C.cardJobs(jobs,false).map(j=>j.id)),['task','worker']);
 assert.deepEqual(plain(C.cardJobs(jobs.map(j=>({...j,status:'completed'})),false)),[]);
});
test('branch labels use only public request text and normalize voice whitespace',()=>{
 assert.equal(C.branchTitle({request:'  Build\n  a tree   view  '}),'Build a tree view');
 assert.equal(C.branchTitle({request:'',id:'secret-like-id'}),'Untitled task');
 assert(C.branchTitle({request:'x'.repeat(150)}).length<=90);
});
