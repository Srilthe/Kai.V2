# KAI Operator Manual — for humans

This manual is for the human running KAI, or thinking about running it.
The README carries the measured state; this document carries the
operating doctrine — how the pieces fit, what the operator decides,
and what the machine is never allowed to decide for itself.

## 1. What KAI is

KAI is a small specialist model trained to **point**, not to generate
solutions. Given a task record, it emits exactly one class line
(`TASK_CLASS: <family>`) selecting a banked, hard-coded routine. The
routine — exact bytes, stored and hashed, never regenerated — does the
work. A verification loop then checks the result against the primary
record: apply, test, read the verdict. Failed verification escalates
to a human or a stronger model; it never triggers blind regeneration.

The reason for this shape: a small model is unreliable as an author
but can be trained to be a decent classifier, and a hard-coded routine
either works or visibly fails. Pointing plus verifying puts the
workload centre on the part that can be checked.

KAI's memory is a **Memory Matrix**: a store of records the pointer
selects from. A desk machine holds *a* Memory Matrix (a copy or a
slotted-in instance); *the* Memory Matrix is the canonical store. Task
specialisation lives in **overlays** — small LoRA adapters, one per
task family, swapped over a sealed base. The expectation is that
improvement mostly means more overlays for more tasks.

## 2. What the operator decides

Reserved to the human, always:

- **Training authorisation.** No training run starts without the
  operator's explicit go. A prepared, verified setup waiting on that
  word is a normal state, not a stall.
- **Publication.** Nothing goes public — a post, a repo, a dataset —
  without the operator's check of the exact content first.
- **Submission.** Entering anything into a competition or registry is
  the operator's call, made on measured numbers, not momentum.

Everything else, once a direction is decided, flows without re-asking.
The ask was the authorisation. An operator who must re-approve every
step becomes the bottleneck the system was built to remove. Asks are
justified only by missing information, an unsettled consequential
choice, authority not yet granted, or a state change that voids the
original grant.

## 3. The gate: prefix, not postfix

Every job packet passes a hard-coded preflight gate
(`tools/preflight_check.py`) before it uploads. A packet carrying a
known failure shape does not upload at all:

- exit codes masked by pipes (`cmd | grep | tail` without pipefail),
- downloads with no payload assertion,
- installs that skip dependency checks with no import smoke test,
- training pushes that would auto-run,
- unguarded parsing of structured data,
- informational commands that exit non-zero on "nothing found" and
  kill the script under `set -e`.

Run the gate's selftest before trusting it:

```
python3 tools/preflight_check.py --selftest
```

It must print `SELFTEST PASS (49/49 correct)`. Understand what that
number means: each case is a failure shape with its expected verdict
written in by hand, most of them named after the real job that failed
that way. 49/49 proves the gate still catches every shape already
paid for, and still passes the corrected forms. It proves nothing
about shapes not in the list. The discipline that makes the gate
worth anything: **every new error gets a hard-coded check the day it
is found** — a gate rule plus a selftest case proving the rule can
fail. A written lesson explains; a mechanical check prevents.

## 4. Running a training overlay

The trainers in `trainer/` are records of real runs, not a turnkey
package. Placeholders (`your-kaggle-username`, `worker-a/b/c`) must be
mapped to your own accounts and machines first. The shape of a run:

1. **Prepare and verify the base.** The dequantised base is banked as
   a dataset with a manifest hash. The trainer validates the manifest
   fail-closed before loading — a checkpoint that is not really there
   stops the run, it does not silently train on something else.
2. **One session per epoch, with save points.** Each epoch ends by
   banking a checkpoint dataset with full training state. Never
   publish over an existing epoch dataset; a new epoch is a new
   version, so a bad epoch cannot destroy a good one.
3. **Start by hand, never queue.** Upload with no auto-run, verify the
   session settings (GPU, internet, attached datasets) on the page,
   then start and run all yourself. A start that lands in a GPU queue
   is cancelled, not left pending — a queued session is state nobody
   is watching.
4. **A dataset attach counts only after a save and a reload** showing
   it still listed. A panel listing alone has silently lost attaches
   before.
5. **One writer per draft.** Two editor sessions on one training
   notebook corrupt each other's revisions. Whoever owns the run
   owns the draft; everyone else reads records and dataset pages.

## 5. Measuring: the overlay index rule

**No overlay enters the index without a measured record.** Every
number quoted for KAI names where it lives: the run log or result
file it came from, the date, and the conditions. A score measured in
the training environment and a score measured on the target fleet are
different numbers and are never blended — the gap between them is
itself a finding (see the README's Stage 7 entry).

Measurement discipline for the operator:

- Verify from the primary record, never from a summary of it. A
  "SUCCEEDED" line is not a verdict; the payload and the exit code
  together are.
- Check both the results and the rejected records. A rejected job
  that nobody reads is a failure that looks like silence.
- A silent job in a serial queue is waiting behind its predecessors
  until proven otherwise. Check queue position before declaring
  anything wedged.
- State the pass mark before the measurement, not after seeing the
  number. No forecasts dressed as facts.
- When a measurement contradicts the record, believe the measurement
  and fix the record the same day. Stale state quoted as current is
  the most expensive error class in this project.

## 6. When something breaks

Report breakage plainly: the thing named in plain words, where it is,
and the fix step held ready — or an honest "no fix yet, here is what
is being done to get one." Then:

1. Find the exact failing step from the primary record. Name it.
2. Fix the cause, not the symptom. If the fix is a one-line correction
   proven from primary evidence, apply it directly and re-run the
   verification battery; the battery must prove it can still fail.
3. Add the failure shape to the preflight gate with a selftest case,
   the same day, before the next upload.
4. Clean up test scaffolding in the same flow that created it.
   Verify-then-delete is one job, not two.

## 7. Contributing back

Improvements return to this repo by norm, not licence compulsion
(Apache-2.0). The most valuable contributions, in order:

1. A measured improvement to the fleet-path score, with its primary
   record.
2. An evidence-backed explanation of a known failure (the README
   lists the open ones).
3. A new overlay for a new task family, with its measured record —
   that is how this system is expected to grow.
4. A new gate rule for a failure shape you paid for, with its
   selftest case.

Contribute measured results, not claims. If your number has no record
beside it, it does not go in the index — that rule is what makes the
numbers here worth trusting.
