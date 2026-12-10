#!/usr/bin/env python3
# Staged open-source copy (2026-12-10): account/fleet identifiers replaced
# with placeholders (your-kaggle-username, worker-a/b/c); originals untouched.
"""Build the Stage 6 RESUME kernel, Version 5 of
your-kaggle-username/kai-stage6-pointer-v1 (the agent, 2026-12-05).
Version 5 = Version 4 with the resume point moved to the
banked e4 checkpoint (epoch 4, global step 52, adapter
01100210...): the V4 run banked e2/e3/e4 (gates 5/18, 6/18,
10/18) then died abruptly mid-epoch-5 with no error and no
exported records, so the run resumes from e4 to finish
epochs 5-6. Every other cell is byte-identical to V4.

Same kernel, same cells as build_stage6_kernel.py (V1), except:
- the staged stage6_train.py IS the resume trainer
  (stage6_train_resume.py, GPT-modified sha 9505e3a2... plus
  the agent's 2026-12-05 mount-root patch, sha f5440ba1...), staged
  under the same filename so the RUN cell path is unchanged;
- the RUN cell passes the resume flags (e1 dataset, epoch 1,
  global step 13, e1 adapter sha pinned explicitly);
- the EXPORT cell VERSIONS the run-records dataset when it already
  exists (api.dataset_create_version -- verified in kaggle 2.2.5
  source) instead of skipping the publish: V1's export left the
  records in the session dir whenever the dataset pre-existed, and
  sessions 4/5 proved that loses work on idle timeout.

Gates: G1 staged-file pins; G2 every cell compiles; G3 kernel id ==
title slug; G4 corpus hygiene (102 train + 18 heldout == the frozen
120, prompts byte-identical, class lines only, weights recompute)
+ resume-blob checks; G5 manifest pins (code + corpus) match the
actual files, and the manifest file itself matches the sha the
banked e1 checkpoint pins; G6 kernel
notebook under Kaggle's 1 MB source cap with embedded blobs
round-tripping to the pinned bytes.
"""
import argparse
import base64
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_stage6_kernel as b1  # noqa: E402  (V1 templates + pins)

RESUME_TRAINER = os.path.join(HERE, "stage6_train_resume.py")
RESUME_SHA = ("f5440ba16c7463e80fa98dff9ec4e8bf350643104a0e99ec12f4"
              "ce1033f643a3")
E1_DATASET = "your-kaggle-username/kai-stage6-pointer-e1"
E1_ADAPTER_SHA = ("56edc57ca4f3bccc2cab256b24336e47ee180fc81679c3c97"
                  "26ed4e54984a787")
# V5 resume point — the banked e4 checkpoint, verified from its
# dataset epoch_checkpoint.json (read-only browser check,
# 2026-12-05 07:11 EST): epoch 4, global_step 52, gate 10/18.
RESUME_DATASET = "your-kaggle-username/kai-stage6-pointer-e4"
RESUME_EPOCH = 4
RESUME_STEP = 52
RESUME_ADAPTER_SHA = ("01100210ebabb4e118eb5a2bb6f3484b8d7bb8145313b"
                      "24092e3dc549e972464")
MANIFEST = b1.MANIFEST
TRAIN_CORPUS = b1.TRAIN_CORPUS
HELDOUT_CORPUS = b1.HELDOUT_CORPUS
FROZEN_CORPUS = b1.FROZEN_CORPUS
PINS = b1.PINS
KERNEL_ID = b1.KERNEL_ID
KERNEL_TITLE = b1.KERNEL_TITLE
RUN_RECORDS_DATASET_ID = b1.RUN_RECORDS_DATASET_ID
MODEL_SOURCE = b1.MODEL_SOURCE
KERNEL_SOURCE_CAP = b1.KERNEL_SOURCE_CAP

RUN_RESUME = '''import json, os, subprocess, sys
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
W = "/kaggle/working"
paths = json.load(open(os.path.join(W, "full_paths.json")))
argv = [sys.executable, os.path.join(W, "stage6_train.py"),
        "--manifest", paths["manifest"],
        "--corpus_train", paths["corpus_train"],
        "--corpus_heldout", paths["corpus_heldout"],
        "--base_model", paths["base_model"],
        "--output_dir", paths["out_dir"],
        "--dequant_dir", paths["dequant_dir"],
        "--resume_from_dataset", "__RESUME_DATASET__",
        "--resume_from_epoch", "__RESUME_EPOCH__",
        "--resume_from_global_step", "__RESUME_STEP__",
        "--resume_adapter_sha256",
        "__RESUME_ADAPTER_SHA__"]
print("RUNNING:", " ".join(argv), flush=True)
r = subprocess.run(argv)
print("trainer exit code:", r.returncode, flush=True)
out = paths["out_dir"]
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "trainer_exit_code.json"), "w") as f:
    json.dump({"trainer_exit_code": r.returncode}, f, indent=2)
for name in ("token_lengths_kernel.json", "run_manifest.json",
             "completion_report.json", "gate_records.json",
             "status.json", "train_log.jsonl"):
    p = os.path.join(out, name)
    print(name, "present" if os.path.isfile(p) else "MISSING", flush=True)
comp = os.path.join(out, "completion_report.json")
if os.path.isfile(comp):
    c = json.load(open(comp))
    print("COMPLETION pass=%s steps_reconciled=%s steps_this_session=%s "
          "epochs=%s best_epoch=%s best_class_match=%s/18 "
          "base_epoch0_match=%s/18 resume=%s"
          % (c.get("pass"), c.get("steps_reconciled"),
             c.get("optimizer_steps_this_session"),
             c.get("epochs_completed"),
             (c.get("gate_best_epoch") or {}).get("epoch"),
             (c.get("gate_best_epoch") or {}).get("class_match"),
             (c.get("gate_base_epoch0") or {}).get("class_match"),
             (c.get("resume") or {}).get("mode")), flush=True)
    print("EPOCH_DATASETS", c.get("epoch_checkpoint_datasets"), flush=True)
print("RUN_CELL_DONE", flush=True)
'''

EXPORT_RESUME = '''import json, os, shutil, time
W = "/kaggle/working"
paths = json.load(open(os.path.join(W, "full_paths.json")))
out = paths["out_dir"]
stage = os.path.join(W, "stage6_export")
os.makedirs(stage, exist_ok=True)
for name in ("token_lengths_kernel.json", "run_manifest.json",
             "completion_report.json", "gate_records.json",
             "status.json", "train_log.jsonl",
             "trainer_exit_code.json"):
    src = os.path.join(out, name)
    if os.path.isfile(src):
        shutil.copy(src, os.path.join(stage, name))
for name in sorted(os.listdir(out)):
    if name.startswith("gate_epoch_") and name.endswith(".json"):
        shutil.copy(os.path.join(out, name),
                    os.path.join(stage, name))
manifest = {"kernel": "__KERNEL_ID__",
            "run_identity": "kai-stage6-pointer-20261203",
            "probe": "Stage 6 pointer specialist RESUME: classification-only "
                     "targets, weighted loss, per-epoch format gate, "
                     "weights-only resume from banked e4",
            "epochs": 6,
            "train_records": 102,
            "heldout_records": 18,
            "resume_from_dataset":
                "__RESUME_DATASET__",
            "resume_from_epoch": __RESUME_EPOCH__,
            "resume_from_global_step": __RESUME_STEP__,
            "files": sorted(os.listdir(stage))}
with open(os.path.join(stage, "run_records_manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)
meta = {"title": "Kai Stage6 Pointer Run Records 20261203",
        "id": "__DATASET_ID__",
        "licenses": [{"name": "other"}],
        "isPrivate": True}
with open(os.path.join(stage, "dataset-metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)
print("EXPORT_STAGED", sorted(os.listdir(stage)), flush=True)

from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()

def ds_files():
    try:
        r = api.dataset_list_files("__DATASET_ID__")
        return [f.name for f in r.dataset_files]
    except Exception as e:
        print("dataset_list_files:", repr(e), flush=True)
        return None

ok = False
existing = ds_files()
print("pre-publish dataset state:", existing, flush=True)
if existing:
    # V1 gap fixed: an existing run-records dataset used to be left
    # unpublished, stranding the records in the session dir. Version it.
    for attempt in (1, 2):
        try:
            api.dataset_create_version(
                folder=stage,
                version_notes="Stage 6 resume run records "
                              "(resume from e1)",
                quiet=False, convert_to_csv=False, dir_mode="skip")
        except Exception as e:
            print("version attempt", attempt, "raised", repr(e),
                  flush=True)
        time.sleep(20)
        got = ds_files()
        print("post-version dataset files:", got, flush=True)
        if got:
            ok = True
            break
else:
    for attempt in (1, 2):
        try:
            api.dataset_create_new(folder=stage, public=False,
                                   quiet=False, convert_to_csv=False,
                                   dir_mode="skip")
        except Exception as e:
            print("publish attempt", attempt, "raised", repr(e),
                  flush=True)
        time.sleep(20)
        got = ds_files()
        print("post-publish dataset files:", got, flush=True)
        if got:
            ok = True
            break
print("EXPORT_DATASET_OK" if ok else
      "EXPORT_DATASET_FAILED -- outputs remain in the session "
      "working dir", flush=True)
print("EXPORT_DONE", flush=True)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = {
        "train_kai_lora.py": b1.V1_TRAINER,
        "train_kai_lora_phase2_v9_overlay_resume.py": b1.V9_TRAINER,
        "pathb_transform.py": b1.TRANSFORM,
        "pathb-e4b-yarn2-v2-config-2026-11-19.json": b1.ADOPTED,
        "stage6_train.py": RESUME_TRAINER,
        "training-manifest-stage6-pointer-20261203.json": MANIFEST,
        "classification_corpus_train_102.jsonl": TRAIN_CORPUS,
        "classification_corpus_heldout_18.jsonl": HELDOUT_CORPUS,
    }
    # G1: pins (precedent files unchanged)
    for name, path in files.items():
        assert os.path.isfile(path), path
        if name in PINS:
            got = b1.sha256_file(path)
            assert got == PINS[name], (name, got, PINS[name])
    print("G1 PASS (staged-file pins)")
    assert b1.sha256_file(RESUME_TRAINER) == RESUME_SHA, \
        "resume trainer sha != pinned patched file"
    print("resume trainer sha256:", RESUME_SHA)
    for name in ("stage6_train.py",
                 "training-manifest-stage6-pointer-20261203.json",
                 "classification_corpus_train_102.jsonl",
                 "classification_corpus_heldout_18.jsonl"):
        print(name, "sha256:", b1.sha256_file(files[name]))

    # G5: manifest pins match the actual files, incl. resume entry
    man = json.load(open(MANIFEST, encoding="utf-8"))
    code = man["code"]
    assert code["precedent_trainer"]["sha256"] == PINS["train_kai_lora.py"]
    assert code["resume_trainer"]["sha256"] == \
        PINS["train_kai_lora_phase2_v9_overlay_resume.py"]
    assert code["transform_module"]["sha256"] == \
        PINS["pathb_transform.py"]
    assert code["adopted_base_config_sha256"] == \
        PINS["pathb-e4b-yarn2-v2-config-2026-11-19.json"]
    assert code["stage6_trainer"]["sha256"] == \
        b1.sha256_file(b1.STAGE6_TRAINER), "manifest fresh trainer pin"
    # The manifest is part of the run identity: the banked e1
    # checkpoint pins config_manifest_sha256 = sha256 of this file,
    # and the resume resolver fails closed on any drift (proven
    # live 2026-12-05 02:50 EST). The resume-trainer entry that
    # used to live here broke that pin; provenance for the resume
    # trainer lives in this builder (RESUME_SHA) and the contract
    # tests, never in the manifest.
    assert b1.sha256_file(MANIFEST) == (
        "67e23cd28e5d1b222cb979d7b4857c418e22bb2cea312ab3c"
        "907211302ea9bf7"), "manifest drifted from the e1 checkpoint pin"
    ins = man["inputs"]
    assert ins["train_corpus_sha256"] == b1.sha256_file(TRAIN_CORPUS)
    assert ins["heldout_corpus_sha256"] == b1.sha256_file(HELDOUT_CORPUS)
    assert ins["source_freeze_sha256"] == b1.sha256_file(FROZEN_CORPUS)
    assert man["run_identity"] == "kai-stage6-pointer-20261203"
    assert man["kernel_id"] == KERNEL_ID
    assert man["kernel"]["epoch_checkpoint_dataset_slugs"] == \
        ["kai-stage6-pointer-e%d" % e for e in range(1, 7)]
    assert man["kernel"]["run_records_dataset"] == RUN_RECORDS_DATASET_ID
    assert man["kernel"]["model_sources"] == [MODEL_SOURCE]
    print("G5 PASS (manifest pins, incl. resume trainer)")

    # G4: corpus hygiene (same as V1) + resume-blob checks
    train = b1.load_jsonl(TRAIN_CORPUS)
    heldout = b1.load_jsonl(HELDOUT_CORPUS)
    frozen = b1.load_jsonl(FROZEN_CORPUS)
    assert len(train) == 102, len(train)
    assert len(heldout) == 18, len(heldout)
    assert len(frozen) == 120, len(frozen)
    frozen_by_id = {r["instance_id"]: r for r in frozen}
    assert len(frozen_by_id) == 120
    seen = set()
    line_re = re.compile(
        r"^TASK_CLASS: (FA-APP|FA-COMPAT|FA-DEPEND|FA-DOCS|FA-EXCEPT|"
        r"FA-OPENAPI|FA-RESPONSE|FA-ROUTING|FA-SCRIPTS|FA-SECURITY|"
        r"HX-NET|R-CONSOLE|R-INPUT|R-RENDER|R-TEXT|RQ-MISC|RQ-MODELS|"
        r"RQ-REST|RQ-TYPES|RQ-UTILS)$")
    counts = {}
    for r in train + heldout:
        iid = r["instance_id"]
        assert iid not in seen, "duplicate " + iid
        seen.add(iid)
        assert iid in frozen_by_id, "not in frozen corpus: " + iid
        fr = frozen_by_id[iid]
        assert r["messages"][0] == fr["messages"][0], iid + " system"
        assert r["messages"][1] == fr["messages"][1], iid + " user"
        assert [m["role"] for m in r["messages"]] == [
            "system", "user", "assistant"], iid
        content = r["messages"][2]["content"]
        assert line_re.match(content), (iid, content)
        assert content == r["stage6_training_target"], iid
        assert "KAI_PATCH" not in content and "run_command" not in content
        assert r["family"] == content.split(": ", 1)[1], iid
        if r in train:
            counts[r["family"]] = counts.get(r["family"], 0) + 1
    assert seen == set(frozen_by_id), "train+heldout != frozen 120"
    table = {c: round(102.0 / (19 * n), 4)
             for c, n in sorted(counts.items())}
    table["RQ-MISC"] = None
    assert ins["weight_table"] == table, (
        "manifest weight table != recomputed", ins["weight_table"], table)
    for r in train:
        assert r["stage6_weight"] == table[r["family"]], r["instance_id"]
    for r in heldout:
        assert r["stage6_weight"] is None or \
            r["stage6_weight"] == table[r["family"]], r["instance_id"]
    blob = open(RESUME_TRAINER, encoding="utf-8").read()
    assert "tasks_unseen9" not in blob
    assert "probe_eval.py" not in blob
    assert "parent_dataset" not in blob
    assert "weights_only" in blob, "resume mode missing"
    assert "skip_special_tokens=True" in blob, "gate fix missing"
    assert E1_ADAPTER_SHA in blob, "e1 adapter sha pin missing"
    assert "refusing to publish over existing dataset" in blob, \
        "no-overwrite guard missing"
    assert "--resume_from_dataset" in blob
    run = (RUN_RESUME.replace("__RESUME_DATASET__", RESUME_DATASET)
           .replace("__RESUME_EPOCH__", str(RESUME_EPOCH))
           .replace("__RESUME_STEP__", str(RESUME_STEP))
           .replace("__RESUME_ADAPTER_SHA__", RESUME_ADAPTER_SHA))
    assert '"%s"' % RESUME_DATASET in run, "run argv resume dataset"
    assert '"%d"' % RESUME_EPOCH in run, "run argv resume epoch"
    assert '"%d"' % RESUME_STEP in run, "run argv resume step"
    assert RESUME_ADAPTER_SHA in run, "run argv resume adapter sha"
    print("G4 PASS (corpus hygiene + resume-blob checks)")

    files_b64 = {name: b1.b64(path) for name, path in files.items()}
    stage = (b1.STAGE_TMPL
             .replace("__FILES__", json.dumps(files_b64, indent=1))
             .replace("__PINS__", json.dumps(PINS, indent=1)))
    export = (EXPORT_RESUME.replace("__KERNEL_ID__", KERNEL_ID)
              .replace("__DATASET_ID__", RUN_RECORDS_DATASET_ID)
              .replace("__RESUME_DATASET__", RESUME_DATASET)
              .replace("__RESUME_EPOCH__", str(RESUME_EPOCH))
              .replace("__RESUME_STEP__", str(RESUME_STEP)))
    cells = [b1.SETUP, stage, b1.PREP, run, export]
    # G2: every cell compiles
    for i, src in enumerate(cells):
        compile(src, "cell%d" % i, "exec")
    print("G2 PASS (all cells compile)")
    # G3: kernel id == title slug
    slug = KERNEL_TITLE.lower().replace(" ", "-")
    assert KERNEL_ID.endswith(slug), (KERNEL_ID, slug)
    print("G3 PASS (kernel id/title)")

    nb = {"nbformat": 4, "nbformat_minor": 4,
          "metadata": {"kernelspec": {"display_name": "Python 3",
                                      "language": "python",
                                      "name": "python3"},
                       "language_info": {"name": "python",
                                         "version": "3.11"}},
          "cells": [b1.cell(s) for s in cells]}
    os.makedirs(args.out, exist_ok=True)
    nb_path = os.path.join(args.out, "kernel.ipynb")
    with open(nb_path, "w") as f:
        json.dump(nb, f, indent=1)
    meta = {"id": KERNEL_ID, "title": KERNEL_TITLE,
            "code_file": "kernel.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True,
            "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [RESUME_DATASET],
            "competition_sources": [], "kernel_sources": [],
            "model_sources": [MODEL_SOURCE]}
    assert meta["dataset_sources"] == [RESUME_DATASET], (
        "metadata dataset_sources != resume dataset — the declared "
        "dependency must be the checkpoint the trainer resumes from")
    with open(os.path.join(args.out, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    # G6: Kaggle 1 MB kernel-source cap + blob round-trip
    nb_size = os.path.getsize(nb_path)
    assert nb_size < KERNEL_SOURCE_CAP, (
        "kernel.ipynb %d bytes >= 1 MB cap" % nb_size)
    for name, path in files.items():
        raw = open(path, "rb").read()
        import gzip as _gz
        rt = _gz.decompress(base64.b64decode(files_b64[name]))
        assert rt == raw, "blob round-trip mismatch: " + name
        if name in PINS:
            assert hashlib.sha256(rt).hexdigest() == PINS[name], name
    assert hashlib.sha256(
        __import__("gzip").decompress(
            base64.b64decode(files_b64["stage6_train.py"]))
    ).hexdigest() == RESUME_SHA, "staged trainer != resume sha"
    print("G6 PASS (kernel.ipynb %d bytes < 1 MB cap; %d blobs "
          "round-trip to pinned bytes)" % (nb_size, len(files)))
    print("built", args.out)


if __name__ == "__main__":
    main()
