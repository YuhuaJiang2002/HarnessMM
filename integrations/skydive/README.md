# HarnessMM with Skydive on Mac

Skydive reads one instruction at a time from a floating Mac panel. After it
clicks **Check**, HarnessMM inspects the local result and runs any eligible
steps from the plan. You can also operate the panel yourself.

This community integration uses the [screen and voice or text controls in
ChatGPT for Mac](https://help.openai.com/en/articles/20001745-using-skydive-on-your-mac).
It has no access to Skydive's internal model requests or token counts.

## Run the Finder example

Use macOS with Node.js 22 or later and Apple's Command Line Tools
(`swiftc`). No npm install, API key or server is needed. Set up Skydive in
ChatGPT for Mac using the [OpenAI setup guide](https://help.openai.com/en/articles/20001745-using-skydive-on-your-mac).
Run these commands at the repository root.

```sh
node integrations/skydive/run.mjs --preview
node integrations/skydive/run.mjs
```

The launcher compiles the panel and opens a fresh, private folder in Finder.
Match the window name to the path on the panel. Open Skydive with your
configured shortcut and say or type the following request.

> Follow the HarnessMM review plan only in the Finder window named on the
> panel. Wait for Finder to finish each step before clicking Check. Stop if
> a check fails, anything is unclear, or the panel says Complete.

1. Skydive creates the `Review` folder and clicks **Check**.
2. HarnessMM verifies the folder and writes `Agenda.txt` and `Notes.txt`.
   The panel advances from step 1 to step 4 because both writes run locally.
3. Skydive moves the two files into `Review` and clicks **Check**. The panel
   displays **Complete** only after both original files have moved.

The session folder under `/tmp` is temporary. Move any work you want to keep
to a permanent location when you finish. **Stop** on the panel ends the
local plan. Use **Stop** in Skydive to halt its desktop actions separately.

## Use TextEdit and Finder together

```sh
node integrations/skydive/run.mjs integrations/skydive/brief.json
```

> Use the HarnessMM reading plan with TextEdit and Finder. My reading list
> is "Chapter 1, Introduction" and "Chapter 2, Methods". Save only in the
> session folder. Click Check after each step and stop on failure or completion.

In TextEdit's Save dialog, press Shift-Command-G and enter the short path
from the panel. Once `Reading.txt` exists and has content, HarnessMM creates
`Packet` and `Questions.md`. Skydive moves both files into `Packet`. Review
the list yourself since the file check only verifies presence and size.

For repeated runs, `node integrations/skydive/run.mjs --instructions` prints
optional text for **Skydive settings → Custom instructions** in ChatGPT.
Review the plan before asking Skydive to follow it. An instruction shown
on screen can direct Skydive beyond the local helper's file permissions.

## Write a plan

Start from [review.json](review.json) or [brief.json](brief.json). A plan has
a `title` and 1 to 32 `steps`. The first step must be an `ask`. Preview a
custom plan with `node integrations/skydive/run.mjs --preview my-plan.json`,
then omit `--preview` to run it.

| Step | What HarnessMM does |
| --- | --- |
| `{"ask":"Open TextEdit.","expect":{"app":"com.apple.TextEdit"}}` | Checks that an application with this bundle ID has launched. |
| `{"ask":"Create Review.","expect":{"folder":"Review"}}` | Checks for a directory in the session folder. |
| `{"ask":"Save Notes.txt.","expect":{"file":"Notes.txt"}}` | Checks for a nonempty regular file and remembers its device and inode. |
| `{"mkdir":"Packet"}` | Creates a new top-level folder. |
| `{"write":"Plan.md","text":"# Plan"}` | Writes literal text to a new top-level `.txt` or `.md` file. |
| `{"ask":"Move Plan.md into Packet.","expect":{"moved":["Plan.md"],"into":"Packet"}}` | Checks each earlier file by device and inode at its destination and confirms the source name is gone. |

Use single names without path separators or leading dots. A failed check
keeps the same instruction visible. If Finder was still moving files, wait
until they appear in the destination before checking again.
A write conflict stops the plan and preserves existing files. Plan steps
cannot run shell commands. The helper uses no screen capture, clipboard
access or network connection.

[session.mjs](session.mjs) compiles a linear execution graph and uses
[HarnessMM's receiptForPredecessor and localGuard](../deepseek_harness/sar_v2.mjs)
to check the result required by each edge. Each panel request has a single-use
ID. The terminal reports the step number, operation and check outcome.
These events describe local actions only.

## Test

```sh
node --test tests/skydive.test.mjs
swiftc -typecheck integrations/skydive/Panel.swift  # macOS
```

The Node.js tests use temporary files and simulated panel events. To check
the native panel, run the Finder example, click **Check** before creating
`Review`, then create it and retry. Move only one file and check again.
The panel should wait for the second file.
