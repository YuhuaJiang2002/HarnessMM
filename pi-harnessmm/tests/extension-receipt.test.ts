// Regression: a host result that cannot be decoded must remain UNKNOWN and
// must never be synthesized into a successful exit code.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { stripTypeScriptTypes } from "node:module";

const source = readFileSync(new URL("../extensions/harnessmm.ts", import.meta.url), "utf8");
const start = source.indexOf("async function callNative(");
const end = source.indexOf("/** The id of the tool call", start);
assert.ok(start >= 0 && end > start, "callNative must remain source-extractable");
const callNative = new Function(
  `return (${stripTypeScriptTypes(source.slice(start, end).trim())})`,
)() as (ctx: unknown, args: unknown, signal?: AbortSignal) => Promise<{
  return_code: number;
  stdout: string;
  stderr: string | null;
  status?: string;
  reason?: string;
}>;

test("an unreadable native receipt is UNKNOWN, never exit 0", async () => {
  const receipt = await callNative({
    executeTool: async () => ({
      isError: false,
      result: { content: [{ type: "text", text: "{broken receipt" }] },
    }),
  }, { command: "audit-no-execution" });
  assert.equal(receipt.status, "UNKNOWN");
  assert.notEqual(receipt.return_code, 0);
  assert.equal(receipt.stdout, "{broken receipt");
  assert.match(receipt.reason ?? "", /not a readable receipt/);
});

test("a complete native receipt still passes through", async () => {
  const exact = '{"return_code":0,"stdout":"ok","stderr":null}';
  const receipt = await callNative({
    executeTool: async () => ({
      isError: false,
      result: { content: [{ type: "text", text: exact }] },
    }),
  }, { command: "audit-no-execution" });
  assert.equal(receipt.status, undefined);
  assert.equal(receipt.return_code, 0);
  assert.equal(receipt.stdout, "ok");
});
