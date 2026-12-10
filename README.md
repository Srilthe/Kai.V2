# KAI — a pointer specialist with a swappable memory

Work in progress, prepared as a handover: the measured state below is the
point. This is not a working product yet — it is a small, honest record of
what was built, what it scored, and where it fails, so people with more
compute can refine it. Improvements are welcome back in this repo; by
norm, not by licence compulsion (Apache-2.0, see `LICENSE`).

## Measured state (2026-12-10)

KAI is a LoRA specialist trained to *point*: given a task record, emit
exactly one class line (`TASK_CLASS: <family>`) selecting a banked,
hard-coded routine — point and verify, rather than generating a solution.

- **Stage 7 (closed): 4/18 held-out** on the small edge fleet where it is
  meant to run, against a base model at 0/18. A number, not a pass. The
  same adapter scored **10/18** in the environment where it was trained —
  behaviour does not transfer intact to the fleet path. That gap is the
  main open problem.
- **Merge-before-convert (closed 2026-12-10):** merging the adapter into
  the base before quantised conversion scored 1/18 (instruction-wrapped);
  doubling the adapter scale in the merge scored 0/18 raw and 0/18
  instructed. Scale and output form are ruled out as the explanation;
  the classification dies in the merged weights or the conversion. The
  LoRA-at-runtime path (4/18) remains the best fleet form.
- **Stage 8 (open):** an environment specialist trained from the fleet's
  own job-packet record (759 records: 670 train, 89 held out). The first
  training session banked nothing; the prepared base is banked and
  verified, and the epoch-1 re-run awaits a maintainer decision. No
  Stage 8 score exists yet — do not quote one.

## What is in this tree

- `trainer/` — the Stage 6 pointer trainer, its resumable successor, and
  the kernel builder. Account and fleet identifiers are replaced with
  placeholders (`your-kaggle-username`, `worker-a/b/c`); map them to your
  own accounts and machines before use. The trainers assume a
  dequantised Gemma-4 E4B-class base, NF4 QLoRA (r16/alpha32), and a
  Kaggle-style GPU session; they are records of the runs that produced
  the numbers above, not a turnkey package.
- `tools/preflight_check.py` — the hard-coded packet gate: a job packet
  carrying a known failure shape (pipe-masked exit codes, hollow
  fetches, unguarded installs, and similar) does not upload. Run
  `python3 tools/preflight_check.py --selftest` — it must print
  `SELFTEST PASS (49/49 correct)`; a gate that has never failed is not
  a gate, so the selftest proves each rule can fail.

Not yet staged: the 120-record classification corpus (102 train /
18 held out) and the banked adapters. They join this tree only after
the maintainer's publication check. The overlay index rule stands: no
adapter is listed without a measured record beside it.

## Corpus attribution

The classification corpus is built from public open-source patch records
(fastapi, rich, requests, httpx). Those projects are MIT/Apache-2.0
licensed; their licence terms govern their material wherever it appears
in the corpus. This project's own code and documentation are Apache-2.0.

## Contributing

Contribute measured results, not claims: every number needs its primary
record (the run log or result file it came from) beside it. A change
that improves the fleet-path score, or explains the merged-weights
failure with evidence, is the most valuable thing anyone can add.
