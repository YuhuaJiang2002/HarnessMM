// The Mac panel supplies an explicit Check event. Only local observations
// can unlock a stored action. Skydive's internal calls are not observable.
import {randomUUID} from 'node:crypto';
import {lstatSync, mkdirSync, writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {localGuard, receiptForPredecessor} from '../deepseek_harness/sar_v2.mjs';

const fields = (obj, ...names) => obj && typeof obj === 'object' && !Array.isArray(obj)
  && Object.keys(obj).length === names.length && names.every(k => Object.hasOwn(obj, k));
const label = (s, max) => typeof s === 'string' && s.trim() && s.length <= max
  && !/[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/u.test(s);
const filename = s => label(s, 80) && s === s.trim() && !s.startsWith('.')
  && !/[:/\\]/.test(s) && Buffer.byteLength(s) <= 240;

function validCheck(check, files) {
  if (fields(check, 'folder')) return filename(check.folder);
  if (fields(check, 'file')) return filename(check.file);
  if (fields(check, 'app')) return label(check.app, 128) && /^[\w-]+(?:\.[\w-]+)+$/.test(check.app);
  return fields(check, 'moved', 'into') && filename(check.into) && Array.isArray(check.moved)
    && check.moved.length > 0 && new Set(check.moved).size === check.moved.length
    && check.moved.every(name => files.has(name));
}

// Compile a linear EDG. Each edge requires its own predecessor's exact result.
// The first node always waits for the user or Skydive to act on the Mac.
export function compile(plan) {
  if (!fields(plan, 'title', 'steps') || !label(plan.title, 60)
      || !Array.isArray(plan.steps) || !plan.steps.length || plan.steps.length > 32
      || !fields(plan.steps[0], 'ask', 'expect')) throw Error('Start with an ask step in a named plan (1–32 steps).');
  const files = new Set();
  let previous = null;
  return structuredClone(plan.steps).map((step, i) => {
    const ask = fields(step, 'ask', 'expect') && label(step.ask, 280) && validCheck(step.expect, files);
    const write = fields(step, 'write', 'text') && filename(step.write) && /\.(txt|md)$/i.test(step.write)
      && typeof step.text === 'string' && step.text.length > 0 && step.text.length <= 65536
      && !files.has(step.write);
    const mkdir = fields(step, 'mkdir') && filename(step.mkdir);
    if (!ask && !write && !mkdir) throw Error(`Invalid Skydive plan step ${i + 1}`);
    if (write) files.add(step.write);
    if (ask && step.expect.file) files.add(step.expect.file);
    const output = ask ? step.expect : write ? {file: step.write} : {folder: step.mkdir};
    // Canonicalize the two-field move predicate regardless of JSON key order.
    const expected = output.moved ? {moved: output.moved, into: output.into} : output;
    const node = {
      candidate_id: String(i + 1), predecessor_id: String(i),
      arguments: step, tool: ask ? 'ask' : write ? 'write' : 'mkdir',
      guard: previous,
      resultGuard: {return_code: 0, stdout_equals: JSON.stringify(expected)},
      required_receipt_fields: ['return_code', 'stdout'],
    };
    previous = node.resultGuard;
    return node;
  });
}

function mismatch(check) {
  if (check.app) return `Check failed. Waiting for ${check.app} to launch.`;
  if (check.file) return `Check failed. Expected a nonempty file named ${check.file}.`;
  if (check.folder) return `Check failed. Expected a folder named ${check.folder}.`;
  return `Check failed. Move all original files into ${check.into}.`;
}

function stat(path) {
  return lstatSync(path, {bigint: true, throwIfNoEntry: false});
}
function sameFile(a, b) {
  return a && b && a.dev === b.dev && a.ino === b.ino;
}

export class SkydiveSession {
  #nodes;
  #root;
  #identity;
  #location;
  #files = new Map();
  #receipts = [];
  #ticket;
  #record;

  constructor(plan, root, {record = () => {}, location = root} = {}) {
    this.#nodes = compile(plan);
    this.#identity = stat(root);
    if (!this.#identity?.isDirectory()) throw Error('Expected a real workspace directory.');
    this.#root = root;
    this.#location = location;
    this.#record = record;
    this.#ticket = randomUUID();
  }

  get view() {
    const i = this.#receipts.length;
    const node = this.#nodes[i];
    if (!node) return {status: 'done', message: 'All checks passed. Stop here.'};
    if (!this.#ticket) return {status: 'stopped', message: 'Stopped. Inspect the workspace before continuing.'};
    return {status: 'waiting', ticket: this.#ticket, message: node.arguments.ask,
      step: i + 1, total: this.#nodes.length, checkApp: node.arguments.expect.app};
  }

  stop() {
    this.#ticket = null;
  }

  #observe(expected, app) {
    const at = name => stat(join(this.#root, name));
    if (expected.app) return {app};
    if (expected.folder) return at(expected.folder)?.isDirectory() ? {folder: expected.folder} : null;
    if (expected.file) {
      const file = at(expected.file);
      if (!file?.isFile() || file.size === 0n) return null;
      this.#files.set(expected.file, file);
      return {file: expected.file};
    }
    if (!at(expected.into)?.isDirectory()) return null;
    const moved = expected.moved.filter(name => {
      const dest = stat(join(this.#root, expected.into, name));
      return !at(name) && dest?.isFile() && sameFile(this.#files.get(name), dest);
    });
    return {moved, into: expected.into};
  }

  #execute(node, app) {
    if (!sameFile(this.#identity, stat(this.#location))) throw Error('Workspace changed.');
    const step = node.arguments;
    if (node.tool === 'ask') return this.#observe(step.expect, app);
    // Only exclusive, top-level creation in the private session directory.
    if (node.tool === 'write') {
      const path = join(this.#root, step.write);
      writeFileSync(path, step.text, {flag: 'wx', mode: 0o600});
      return this.#observe({file: step.write});
    }
    mkdirSync(join(this.#root, step.mkdir), {mode: 0o700});
    return this.#observe({folder: step.mkdir});
  }

  check(ticket, app) {
    if (!this.#ticket || ticket !== this.#ticket) throw Error('Stale or inactive panel.');
    this.#ticket = null; // Consume before any effect. Errors leave the session stopped.
    while (this.#receipts.length < this.#nodes.length) {
      const node = this.#nodes[this.#receipts.length];
      if (node.guard && !localGuard(node, receiptForPredecessor(node, this.#receipts)).eligible)
        throw Error('Missing or mismatched predecessor receipt.');
      const result = this.#execute(node, app);
      const receipt = {call_id: node.candidate_id,
        value: {return_code: result ? 0 : 1, stdout: JSON.stringify(result)}};
      const passed = localGuard({...node, guard: node.resultGuard}, receipt).eligible;
      this.#record({step: node.candidate_id, tool: node.tool, passed});
      if (!passed) {
        if (node.tool !== 'ask') throw Error('Local operation could not be verified.');
        this.#ticket = randomUUID();
        return {...this.view, retry: mismatch(node.arguments.expect)};
      }
      this.#receipts.push(receipt);
      if (this.#nodes[this.#receipts.length]?.tool === 'ask') {
        this.#ticket = randomUUID();
        break;
      }
    }
    return this.view;
  }
}
