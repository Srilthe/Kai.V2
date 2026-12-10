# Demo — feel the gate bite (five minutes)

People can't be told something has value; they have to experience it.
So don't take the README's word for the preflight gate. Run it.

You need Python 3 and this repo cloned. Nothing here touches a
network or a real machine — the demo packets are never sent anywhere;
the gate only reads them.

## 1. Prove the gate can fail

```
python3 tools/preflight_check.py --selftest
```

Expect `SELFTEST PASS (49/49 correct)`. Each case is a failure shape
with its expected verdict written in by hand — most named after the
real job that failed that way. A gate that has never failed is not a
gate.

## 2. One good packet

```
python3 tools/preflight_check.py demo/demo-1-good-packet.json
```

Expect `PASS`. This is the shape of a packet allowed to upload:
`set -e`, `set -o pipefail`, an output assertion at the end.

## 3. Five packets that must not upload

Run the gate on each. Every one must print `FAIL` with the reason —
each reason names the real incident that bought the rule.

```
python3 tools/preflight_check.py demo/demo-2-pipe-masking.json
python3 tools/preflight_check.py demo/demo-3-hollow-fetch.json
python3 tools/preflight_check.py demo/demo-4-bare-grep.json
python3 tools/preflight_check.py demo/demo-5-swallowed-failure.json
python3 tools/preflight_check.py demo/demo-6-timeout-string.json
```

- **demo-2, pipe-masking:** the probe crashes, `grep` and `tail`
  succeed, the job records SUCCEEDED. The failure is invisible.
- **demo-3, hollow fetch:** the download exits 0 with nothing
  downloaded, and nothing asserts the payload exists.
- **demo-4, bare grep:** a diagnostic `grep -c` matches nothing,
  exits 1, and `set -e` kills the script before the real work runs.
  This one is from 2026-12-10 — the day this repo was created. The
  rule was added the same day, which is the whole discipline.
- **demo-5, swallowed failure:** the import fails, the script prints
  `IMPORTS_FAIL`, exits 0, and the record says SUCCEEDED.
- **demo-6, timeout string:** a field the worker does not read is
  silently ignored, and the real timeout silently defaults. Nothing
  errors; the job just runs with limits nobody chose.

## 4. Fix one yourself

Take demo-4. Guard the grep so "no match" is information, not death:

```
grep -c "considering log /var/log/syslog" /tmp/logrotate-debug.txt || true
```

Run the gate again. It should pass. That edit — prefix, not postfix:
the failure shape never uploads in the first place — is the operating
idea of this whole project, in miniature.

## 5. What this does not prove

The gate only knows yesterday's mistakes. 49/49 means it still
catches every shape already paid for; it says nothing about the shape
nobody has hit yet. When you hit one — and you will — the rule is:
hard-coded check plus a selftest case, the same day, before the next
upload. Then contribute it back.
