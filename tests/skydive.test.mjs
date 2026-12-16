import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync,
  renameSync, rmSync, symlinkSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import test from 'node:test';
import {fileURLToPath} from 'node:url';
import {compile, SkydiveSession} from '../integrations/skydive/session.mjs';

const dir = fileURLToPath(new URL('../integrations/skydive/', import.meta.url));
const example = name => JSON.parse(readFileSync(join(dir, name), 'utf8'));
const review = example('review.json');
const brief = example('brief.json');

function setup(t, plan = review) {
  const base = mkdtempSync(join(tmpdir(), 'skydive-test-'));
  t.after(() => rmSync(base, {recursive: true, force: true}));
  const root = join(base, 'session');
  mkdirSync(root);
  const events = [];
  const session = new SkydiveSession(plan, root, {record: e => events.push(e)});
  const check = app => session.check(session.view.ticket, app);
  return {session, events, check, root, path: (...args) => join(root, ...args)};
}

test('Finder handoff waits for both original files and consumes each ticket once', t => {
  const {session, events, check, path, root} = setup(t);
  const first = session.view.ticket;
  assert.match(check().retry, /Check failed/);
  assert.deepEqual(readdirSync(root), []);
  mkdirSync(path('Review'));
  assert.throws(() => session.check(first), /Stale/);
  const second = session.view.ticket;
  assert.equal(check().step, 4);
  assert.throws(() => session.check(second), /Stale/);
  assert.equal(readFileSync(path('Agenda.txt'), 'utf8'), review.steps[1].text);
  renameSync(path('Agenda.txt'), path('Review', 'Agenda.txt'));
  assert.match(check().retry, /Check failed/);
  renameSync(path('Notes.txt'), path('Review', 'Notes.txt'));
  assert.equal(check().status, 'done');
  assert.throws(() => check(), /inactive/);
  assert.deepEqual(events.filter(e => e.passed).map(e => e.tool), ['ask', 'write', 'write', 'ask']);
});

test('the reading packet requires the right application and a nonempty file', t => {
  const {check, path} = setup(t, brief);
  assert.match(check().retry, /Check failed/);
  assert.match(check('com.apple.finder').retry, /Check failed/);
  assert.equal(check('com.apple.TextEdit').step, 2);
  writeFileSync(path('Reading.txt'), '');
  assert.match(check().retry, /Check failed/);
  assert.equal(existsSync(path('Questions.md')), false);
  writeFileSync(path('Reading.txt'), 'Book one');
  assert.equal(check().step, 5);
  for (const name of ['Reading.txt', 'Questions.md']) renameSync(path(name), path('Packet', name));
  assert.equal(check().status, 'done');
});

test('a copied replacement with the same name cannot prove a move', t => {
  const {check, path} = setup(t);
  mkdirSync(path('Review'));
  check();
  renameSync(path('Agenda.txt'), path('Review', 'Agenda.txt'));
  copyFileSync(path('Notes.txt'), path('Review', 'Notes.txt'));
  renameSync(path('Notes.txt'), path('original.txt'));
  assert.match(check().retry, /Check failed/);
});

test('symlinks cannot satisfy folder or file checks or redirect writes', t => {
  const {check, path, session} = setup(t);
  mkdirSync(path('elsewhere'));
  symlinkSync(path('elsewhere'), path('Review'), 'dir');
  assert.match(check().retry, /Check failed/);
  rmSync(path('Review'));
  mkdirSync(path('Review'));
  symlinkSync(path('elsewhere', 'x'), path('Agenda.txt'));
  assert.throws(() => check(), {code: 'EEXIST'});
  assert.equal(session.view.status, 'stopped');
  assert.equal(existsSync(path('elsewhere', 'x')), false);
  const another = setup(t, brief);
  another.check('com.apple.TextEdit');
  writeFileSync(another.path('other'), 'test');
  symlinkSync(another.path('other'), another.path('Reading.txt'));
  assert.match(another.check().retry, /Check failed/);
});

test('a file conflict stops the chain and leaves prior work intact', t => {
  const {check, path, session} = setup(t);
  mkdirSync(path('Review'));
  writeFileSync(path('Notes.txt'), 'keep');
  assert.throws(() => check(), {code: 'EEXIST'});
  assert.equal(readFileSync(path('Notes.txt'), 'utf8'), 'keep');
  assert.equal(readFileSync(path('Agenda.txt'), 'utf8'), review.steps[1].text);
  assert.equal(session.view.status, 'stopped');
  assert.throws(() => check(), /inactive/);
});

test('replacing the workspace stops the run before writing', t => {
  const {check, root, path} = setup(t);
  renameSync(root, root + '-old');
  mkdirSync(root);
  mkdirSync(path('Review'));
  assert.throws(() => check(), /Workspace changed/);
  assert.equal(existsSync(path('Agenda.txt')), false);
});

test('stop cancels a pending check even with valid evidence', t => {
  const {session, path} = setup(t);
  const {ticket} = session.view;
  mkdirSync(path('Review'));
  session.stop();
  assert.throws(() => session.check(ticket), /inactive/);
  assert.equal(existsSync(path('Agenda.txt')), false);
});

test('plan changes after registration cannot change stored arguments', t => {
  const plan = structuredClone(review);
  const {path, check} = setup(t, plan);
  plan.steps[1].write = 'other.txt';
  mkdirSync(path('Review'));
  check();
  assert.equal(existsSync(path('other.txt')), false);
  assert.equal(existsSync(path('Agenda.txt')), true);
});

test('validate the entire plan before creating anything', () => {
  const first = review.steps[0];
  for (const bad of [
    {write: '../escape.txt', text: 'no'}, {write: 'test.command', text: 'no'},
    {mkdir: '/tmp'}, {mkdir: '..'}, {mkdir: 'a:b'}, {mkdir: 'a\\b'}, {mkdir: 'a\nb'},
    {ask: 'move', expect: {moved: ['unknown.txt'], into: 'Review'}},
    {ask: 'blind', expect: {}}, {ask: 'mix', expect: {app: 'com.apple.finder', file: 'x'}},
    {...first, command: 'echo'}, {shell: 'echo'}, null,
  ]) assert.throws(() => compile({title: 'Bad', steps: [first, bad]}), /Invalid/);
  for (const steps of [[], [{mkdir: 'Early'}], Array(33).fill(first)])
    assert.throws(() => compile({title: 'Bad', steps}), /Start/);
});

test('preview and custom instructions work from outside the checkout without a GUI', t => {
  const {root} = setup(t);
  const run = (...args) => execFileSync(process.execPath, [join(dir, 'run.mjs'), ...args],
    {cwd: root, encoding: 'utf8'});
  assert.deepEqual(JSON.parse(run('--preview')), review);
  assert.deepEqual(JSON.parse(run('--preview', join(dir, 'brief.json'))), brief);
  assert.match(run('--instructions'), /Click Check once/);
  assert.deepEqual(readdirSync(root), []);
});
