'use strict';
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const file = path.join(__dirname, 'index.html');
let html = fs.existsSync(file) ? fs.readFileSync(file, 'utf8') : '';
const context = { Intl, Date };
vm.createContext(context);
const source = html.match(/<script id="thread-core">([\s\S]*?)<\/script>/);
if (source) vm.runInContext(source[1], context);
const core = context.ThreadCore;
const plain = x => JSON.parse(JSON.stringify(x));

test('frontend exposes tested core without dependencies', () => assert.ok(core));
test('rejects broken responses rather than discarding last good data', () => {
  assert.throws(() => core.normalize({}), /Invalid/);
  assert.throws(() => core.normalize({jobs: [], mode: 'invented'}), /Invalid/);
});
test('normalizes public fields only, ignores invalid jobs and duplicate ids', () => {
  const value = core.normalize({mode:'live', updated_at:12, jobs:[null, {id:'a',request:'<img onerror=alert(1)>',status:'running',reasoning:'private',events:[{kind:'feedback',at:1,text:'done',raw_log:'private'}]}, {id:'a'}, {request:'missing id'}]});
  assert.equal(value.jobs.length, 1);
  assert.equal(value.jobs[0].request, '<img onerror=alert(1)>');
  assert.equal(value.jobs[0].reasoning, undefined);
  assert.equal(value.jobs[0].events[0].raw_log, undefined);
});
test('saved observed work never counts as active or completed', () => {
  const jobs = [{id:'a',status:'running',request:'Alpha'}, {id:'b',status:'observed',request:'Beta'}, {id:'c',status:'failed',request:'Gamma'}, {id:'d',status:'queued',request:'Delta'}];
  assert.deepEqual(plain(core.filterJobs(jobs, 'active', '').map(j => j.id)), ['a','d']);
  assert.deepEqual(plain(core.filterJobs(jobs, 'finished', '').map(j => j.id)), ['c']);
  assert.deepEqual(plain(core.filterJobs(jobs, 'all', '  BETA ').map(j => j.id)), ['b']);
});
test('selection persists across arrivals and falls back only when removed', () => {
  const jobs = [{id:'new'}, {id:'selected'}];
  assert.equal(core.selectId(jobs,'selected'), 'selected');
  assert.equal(core.selectId(jobs,'all-activity'), 'all-activity');
  assert.equal(core.selectId(jobs,'gone'), 'new');
  assert.equal(core.selectId([], 'gone'), null);
});
test('initial selection favors current work over completed workers', () => {
  const jobs=[{id:'done',status:'completed'}, {id:'saved',status:'observed'}, {id:'working',status:'running'}];
  assert.equal(core.selectId(jobs,null),'working');
  assert.equal(core.selectId(jobs.slice(0,2),null),'saved');
  assert.equal(core.selectId(jobs,'done'),'done');
});
test('events are chronological with stable equal-time order and no input mutation', () => {
  const jobs = [{id:'a',request:'A',events:[{at:3,text:'last'},{at:1,text:'first'},{at:3,text:'tie'}]}];
  assert.deepEqual(plain(core.eventsFor(jobs).map(e => e.text)), ['first','last','tie']);
  assert.equal(jobs[0].events[0].text, 'last');
});
test('source messaging separates saved activity from a full live feed', () => {
  assert.match(core.feedState('saved_activity').message, /saved activity/i);
  assert.match(core.feedState('saved_activity').message, /restart/i);
  assert.match(core.feedState('awaiting_activation').message, /restart/i);
  assert.equal(core.feedState('live').label, 'Live');
  assert.equal(core.feedState('offline').label, 'Offline');
});
test('missing timestamps never become epoch dates or invented now', () => {
  assert.equal(core.time(null), 'Time unavailable');
  assert.equal(core.time(undefined), 'Time unavailable');
  assert.equal(core.time('bad'), 'Time unavailable');
  assert.notEqual(core.time(0), 'Time unavailable');
});
test('only an actually visible timeline event anchors the reading position', () => {
  assert.equal(core.inViewport({top:600,bottom:700}, {top:100,bottom:500}), false);
  assert.equal(core.inViewport({top:0,bottom:90}, {top:100,bottom:500}), false);
  assert.equal(core.inViewport({top:90,bottom:130}, {top:100,bottom:500}), true);
});
test('missing optional source follows saved feed mode, never invents live source', () => {
  const data=core.normalize({mode:'saved_activity',jobs:[{id:'saved'}]});
  assert.equal(data.jobs[0].source,'saved');
});
test('default activity emphasizes public updates while tool activity stays available', () => {
  const events=[{kind:'commentary'},{kind:'tool_started'},{kind:'tool_completed'},{kind:'completed'},{kind:'tool_failed'}];
  assert.deepEqual(plain(core.visibleEvents(events,false).map(e=>e.kind)),['commentary','completed','tool_failed']);
  assert.equal(core.visibleEvents(events,true).length,5);
});

test('UI uses text nodes, same-origin polling, accessible controls and no external dependencies', () => {
  assert.doesNotMatch(html, /\.innerHTML\s*=|insertAdjacentHTML|document\.write|<script[^>]+src=|<link[^>]+href=/);
  assert.match(html, /textContent/);
  assert.match(html, /fetch\('\/api\/threads'/);
  assert.match(html, /setInterval\(poll, 1000\)/);
  assert.match(html, /aria-live="polite"/);
  assert.match(html, /id="search"/);
  for (const script of html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)) assert.doesNotThrow(() => new vm.Script(script[1]));
});
