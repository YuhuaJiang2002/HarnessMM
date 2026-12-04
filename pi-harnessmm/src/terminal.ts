/**
 * Native terminal adapter: the single tool the authored bank may call.
 *
 * The paper's guards read `{return_code, stdout, stderr}`, so this adapter keeps
 * stdout and stderr in separate pipes instead of merging them, and always returns
 * that receipt as JSON text. Arguments and receipt shape match the frozen
 * `terminal` contract (`command`, `cwd`, `timeout_sec`).
 */
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";

/** Maximum bytes of each stream kept in the receipt; the rest is dropped with a marker. */
const MAX_STREAM_BYTES = 96 * 1024;
/** Bytes of output the model sees; the full receipt still goes to the guards. */
export const MODEL_OUTPUT_BYTES = 8 * 1024;
/** Default wall clock before a command is killed, so a hung command cannot hold the turn. */
export const DEFAULT_TIMEOUT_SEC = 120;

/**
 * Environment variables a bank command must not see. The reference setup strips
 * names containing KEY, PASSWORD, SECRET or TOKEN for the same reason: a command
 * can otherwise echo a credential into the transcript.
 */
const SECRET_NAME = /(?:key|password|secret|token|credential|passwd)/i;

/** What a native terminal call produced. This is the only evidence guards read. */
export interface TerminalReceipt {
  return_code: number | null;
  stdout: string;
  stderr: string | null;
  status:
    | "SUCCESS"
    | "FAILURE"
    | "UNKNOWN"
    | "TIMEOUT"
    | "CANCELLED"
    | "INVALID_RECEIPT";
  stdout_truncated: boolean;
  stderr_truncated: boolean;
}

export interface TerminalRequest {
  command: string;
  cwd?: string;
  timeout_sec?: number;
}

/** Run one command and return its closed receipt. Never throws for a failing command. */
export async function runTerminal(request: TerminalRequest, options: { cwd: string; signal?: AbortSignal; shell?: string }): Promise<TerminalReceipt> {
  const cwd = request.cwd ?? options.cwd;
  if (!existsSync(cwd)) {
    return {
      return_code: 1,
      stdout: "",
      stderr: `working directory does not exist: ${cwd}`,
      status: "FAILURE",
      stdout_truncated: false,
      stderr_truncated: false,
    };
  }
  const shell = options.shell ?? process.env.HARNESSMM_TEST_SHELL ?? defaultShell();
  const child = spawn(shell, shellArguments(shell, request.command), {
    cwd,
    env: scrubbedEnvironment(),
    stdio: ["ignore", "pipe", "pipe"],
    detached: process.platform !== "win32",
  });

  const out: Capture = { chunks: [], bytes: 0, truncated: false };
  const err: Capture = { chunks: [], bytes: 0, truncated: false };
  child.stdout?.on("data", (chunk: Buffer) => {
    collect(out, chunk);
  });
  child.stderr?.on("data", (chunk: Buffer) => {
    collect(err, chunk);
  });

  let timedOut = false;
  let cancelled = false;
  const timeoutMs = (request.timeout_sec ?? DEFAULT_TIMEOUT_SEC) * 1000;
  const timer = timeoutMs > 0
    ? setTimeout(() => {
        timedOut = true;
        if (child.pid) killTree(child.pid);
      }, timeoutMs)
    : null;
  const onAbort = () => {
    cancelled = true;
    if (child.pid) killTree(child.pid);
  };
  options.signal?.addEventListener("abort", onAbort, { once: true });

  const exitCode = await new Promise<number>(resolve => {
    child.on("error", error => {
      collect(err, Buffer.from(String(error)));
      resolve(127);
    });
    child.on("close", code => resolve(code ?? (timedOut ? 124 : 1)));
  });
  if (timer) clearTimeout(timer);
  options.signal?.removeEventListener("abort", onAbort);

  const stdout = captureText(out);
  const stderrText = captureText(err);
  const status = timedOut
    ? "TIMEOUT"
    : cancelled
      ? "CANCELLED"
      : exitCode === 0
        ? "SUCCESS"
        : "FAILURE";
  return {
    return_code: timedOut ? 124 : cancelled ? 130 : exitCode,
    stdout,
    stderr: stderrText.length > 0 ? stderrText : null,
    status,
    stdout_truncated: out.truncated,
    stderr_truncated: err.truncated,
  };
}

interface Capture {
  chunks: Buffer[];
  bytes: number;
  truncated: boolean;
}

function collect(capture: Capture, chunk: Buffer): void {
  capture.chunks.push(chunk);
  capture.bytes += chunk.length;
  let excess = capture.bytes - MAX_STREAM_BYTES;
  while (excess > 0 && capture.chunks.length) {
    capture.truncated = true;
    const first = capture.chunks[0];
    if (first.length <= excess) {
      capture.chunks.shift();
      capture.bytes -= first.length;
      excess -= first.length;
    } else {
      capture.chunks[0] = first.subarray(excess);
      capture.bytes -= excess;
      excess = 0;
    }
  }
}

function captureText(capture: Capture): string {
  const text = Buffer.concat(capture.chunks).toString("utf8");
  return capture.truncated ? text.replace(/^\uFFFD/, "") : text;
}

function shellArguments(shell: string, command: string): string[] {
  const name = shell.replace(/\\/g, "/").split("/").at(-1)?.toLowerCase() ?? "";
  if (name === "powershell" || name === "powershell.exe" || name === "pwsh" || name === "pwsh.exe") {
    return ["-NoProfile", "-Command", command];
  }
  if (name === "cmd" || name === "cmd.exe") return ["/d", "/s", "/c", command];
  return ["-c", command];
}

function killTree(pid: number): void {
  if (process.platform === "win32") {
    const killer = spawn("taskkill", ["/pid", String(pid), "/T", "/F"], {
      stdio: "ignore",
      windowsHide: true,
    });
    killer.unref();
    return;
  }
  try {
    process.kill(-pid, "SIGKILL");
  } catch {
    try {
      process.kill(pid, "SIGKILL");
    } catch {
      /* already gone */
    }
  }
}

function defaultShell(): string {
  if (process.platform !== "win32") return "/bin/bash";
  const gitBash = "C:\\Program Files\\Git\\usr\\bin\\bash.exe";
  if (existsSync(gitBash)) return gitBash;
  return process.env.ComSpec || "cmd.exe";
}

/** The exact receipt, unchanged: guards evaluate this, never a preview. */
export function receiptText(receipt: TerminalReceipt): string {
  return JSON.stringify(receipt);
}

export function decodeNativeReceipt(outcome: {
  isError?: boolean | null;
  result?: { content?: Array<{ type?: string; text?: string }> };
}): TerminalReceipt {
  const text = (outcome.result?.content ?? [])
    .filter((part): part is { type: "text"; text: string } => part.type === "text" && typeof part.text === "string")
    .map(part => part.text)
    .join("\n");
  try {
    const parsed = JSON.parse(text) as Partial<TerminalReceipt>;
    if (outcome.isError === true) {
      return {
        return_code: null,
        stdout: typeof parsed.stdout === "string" ? parsed.stdout : text,
        stderr: typeof parsed.stderr === "string" ? parsed.stderr : text,
        status: "FAILURE",
        stdout_truncated: parsed.stdout_truncated === true,
        stderr_truncated: parsed.stderr_truncated === true,
      };
    }
    if (
      typeof parsed.return_code === "number"
      && Number.isSafeInteger(parsed.return_code)
      && typeof parsed.stdout === "string"
    ) {
      return {
        return_code: parsed.return_code,
        stdout: parsed.stdout,
        stderr: typeof parsed.stderr === "string" ? parsed.stderr : null,
        status: parsed.return_code === 0 ? "SUCCESS" : "FAILURE",
        stdout_truncated: parsed.stdout_truncated === true,
        stderr_truncated: parsed.stderr_truncated === true,
      };
    }
  } catch {
    /* preserve an unreadable receipt below */
  }
  return {
    return_code: null,
    stdout: text,
    stderr: outcome.isError === true ? text : null,
    status: "INVALID_RECEIPT",
    stdout_truncated: false,
    stderr_truncated: false,
  };
}

/** The same receipt, shortened for the model so one dump cannot flood the context. */
export function modelReceiptText(receipt: TerminalReceipt): string {
  const budget = MODEL_OUTPUT_BYTES;
  const clip = (text: string): string =>
    text.length <= budget ? text : `[${text.length - budget} bytes omitted]\n${text.slice(-budget)}`;
  const shortened = { ...receipt, stdout: clip(receipt.stdout), stderr: receipt.stderr === null ? null : clip(receipt.stderr) };
  return JSON.stringify(shortened);
}

/** Copy of the environment without anything that looks like a credential. */
export function scrubbedEnvironment(source: NodeJS.ProcessEnv = process.env): Record<string, string> {
  const clean: Record<string, string> = {};
  for (const [name, value] of Object.entries(source)) {
    if (value === undefined || SECRET_NAME.test(name)) continue;
    clean[name] = value;
  }
  return clean;
}
