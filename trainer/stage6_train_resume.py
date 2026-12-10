#!/usr/bin/env python3
# Staged open-source copy (2026-12-10): account/fleet identifiers replaced
# with placeholders (your-kaggle-username, worker-a/b/c); originals untouched.
"""Stage 6 pointer-specialist trainer (the agent, 2026-12-03).

Question (KAI-CONSTRUCTION-PLAN Stage 6): can the base be taught to
POINT -- emit exactly ``TASK_CLASS: <family>`` for a task -- by
training on classification-only targets, instead of pointing as a
by-product of full-generation training (Stage 4: e6 15/120, all rich;
base 0/120)? Pass: held-out selection accuracy beats the Stage 4
base number (0).

Run shape:
* Fresh runs start from the dequantised base. A weights-only resume
  may instead load a banked Stage 6 epoch adapter; optimizer and
  scheduler state are deliberately not restored. Proven load path
  from the phase-2 v9 trainer, imported, not copied: QAT dequantise
  -> BF16 -> NF4 QLoRA, CPU per-layer embedding gather, chunked
  softcap CE (tail_loss, micro batch 1).
* 6 epochs, 102 train records, micro batch 1, grad_accum 8,
  effective batch 8, lr 1e-4 cosine, warmup 2, LoRA r16/alpha32,
  dropout 0.05, seed 42 -- the phase-2 hyper-parameters verbatim,
  except records/steps (102 records -> 13 steps/epoch -> 78 total).
* WEIGHTED loss: each record's token-mean CE is scaled by its
  inverse-frequency class weight (stage6_weight, mean 1.0 over
  train). An optimizer step's gradient is the WEIGHTED mean over its
  accumulation group: sum(w_i * loss_i) / sum(w_i). The final partial
  group (102 micros -> 12 full groups of 8 + 1 group of 6) divides by
  its own weight sum, never by grad_accum.
* PER-EPOCH FORMAT GATE: after every epoch (and once before training
  as epoch 0, the base baseline), greedy-generate the class line for
  each of the 18 held-out records and record format_ok (first line
  exactly ``TASK_CLASS: <family>`` for a known family) and
  class_match (== gold line). The gate record is written into that
  epoch's epoch_checkpoint.json before the checkpoint is published,
  so every published dataset carries its own verdict.
* One full adapter checkpoint per completed epoch is immediately
  published as its own explicitly PRIVATE Kaggle dataset. Fresh runs
  publish e1..e6; a resume from e1 publishes only e2..e6. Privacy is
  API-verified, and the local copy is removed after publish.

Completion contract (reconcile): 78 optimizer steps, 6 epochs, 6
privacy-verified epoch datasets, AND the best epoch's held-out
class_match >= 1 (beats the Stage 4 base number 0). Return 0 when
reconciled, 4 otherwise -- the number is the verdict either way.
No truncation, ever; the MEASURE gate fails closed on any record
over the sequence cap before any model load.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Same allocator setting as the v9 trainer, set BEFORE importing
# train_kai_lora (which imports torch). This script must run in a
# fresh Python process.
_ALLOCATOR_CONF = "expandable_segments:True"
os.environ["PYTORCH_ALLOC_CONF"] = _ALLOCATOR_CONF
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = _ALLOCATOR_CONF

# Proven trainers, imported -- not copied, not re-typed.
import train_kai_lora as v1  # noqa: E402
import train_kai_lora_phase2_v9_overlay_resume as tr  # noqa: E402

RUN_IDENTITY = "kai-stage6-pointer-20261203"
KERNEL_ID = "your-kaggle-username/kai-stage6-pointer-v1"
EPOCH_SLUGS = ["kai-stage6-pointer-e%d" % e for e in range(1, 7)]
RUN_RECORDS_DATASET = "your-kaggle-username/kai-stage6-pointer-20261203"

# The 20 task classes of the frozen 120-record corpus, in the
# manifest's order (19 appear in train; RQ-MISC is heldout-only).
# The gate accepts exactly these families.
CLASSES = [
    "FA-APP", "FA-COMPAT", "FA-DEPEND", "FA-DOCS", "FA-EXCEPT",
    "FA-OPENAPI", "FA-RESPONSE", "FA-ROUTING", "FA-SCRIPTS",
    "FA-SECURITY", "HX-NET", "R-CONSOLE", "R-INPUT", "R-RENDER",
    "R-TEXT", "RQ-MISC", "RQ-MODELS", "RQ-REST", "RQ-TYPES",
    "RQ-UTILS",
]
CLASS_LINE_RE = re.compile(
    r"^TASK_CLASS: (%s)$" % "|".join(CLASSES))

# Fixed configuration. The manifest's training section must equal
# this dict exactly (same shape as the v9 trainer's load_manifest).
STAGE6_FIXED = {
    "base_model_id": "google/gemma-4-e4b-it-qat-w4a16-ct",
    "base_model_source":
        "google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2",
    "quantization": "qlora_nf4_after_dequantize",
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_modules_regex":
        ".*language_model.*\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
    "epochs": 6,
    "max_seq_len": 262144,
    "micro_batch_size": 1,
    "grad_accum": 8,
    "effective_batch_size": 8,
    "gradient_checkpointing": True,
    "learning_rate": 0.0001,
    "optimizer": "adamw",
    "lr_scheduler": "cosine",
    "warmup_steps": 2,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "seed": 42,
    "packing": False,
    "truncation": "forbidden",
    "expected_records": 102,
    "expected_heldout_records": 18,
    "expected_optimizer_steps": 78,
    "objective": "classification-only",
    "loss": "weighted token-mean CE (per-record inverse-frequency "
            "class weight)",
    "gate": "per-epoch format gate on heldout 18",
}


def fail(msg, code=2):
    print("PRERUN_GATE_FAIL:", msg, flush=True)
    raise SystemExit(code)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path):
    man = json.load(open(path, encoding="utf-8"))
    if man.get("run_identity") != RUN_IDENTITY:
        fail("manifest run_identity %r != %r"
             % (man.get("run_identity"), RUN_IDENTITY))
    cfg = man.get("training", {})
    bad = []
    for key, want in STAGE6_FIXED.items():
        got = cfg.get(key)
        if got != want:
            bad.append("%s: manifest=%r fixed=%r" % (key, got, want))
    if bad:
        fail("manifest/STAGE6_FIXED drift -- " + "; ".join(bad))
    if man.get("kernel", {}).get("checkpoint_dataset_owner") != \
            "your-kaggle-username":
        fail("manifest checkpoint dataset owner is not your-kaggle-username")
    slugs = man.get("kernel", {}).get("epoch_checkpoint_dataset_slugs")
    if slugs != EPOCH_SLUGS:
        fail("manifest epoch checkpoint slugs %r != %r"
             % (slugs, EPOCH_SLUGS))
    if man.get("inputs", {}).get("class_set") != CLASSES:
        fail("manifest class_set != trainer CLASSES")
    return man


def load_records(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")
            if line.strip()]


def validate_corpus_records(train, heldout):
    """Pure structural + weight validation of the classification
    corpus (no tokenizer, no model -- the contract test runs this).

    Asserts: 102 train / 18 heldout, unique instance ids, exactly
    system/user/assistant messages, assistant turn exactly one
    ``TASK_CLASS: <family>`` line (no patch content, no second line),
    every train record carries a numeric weight that equals the
    inverse-frequency weight recomputed from the train split
    (102 / (19 * count_class)) within 4-decimal rounding, weights
    mean 1.0, heldout weights null-or-numeric (heldout is gate-only;
    RQ-MISC is heldout-only so its weight is null).
    Returns {"class_counts": ..., "weight_table": ...}.
    """
    if len(train) != 102:
        fail("train corpus: expected 102 records, got %d" % len(train))
    if len(heldout) != 18:
        fail("heldout corpus: expected 18 records, got %d" % len(heldout))
    ids = [r["instance_id"] for r in train + heldout]
    if len(set(ids)) != len(ids):
        fail("duplicate instance ids in train+heldout")
    if len(set(ids)) != 120:
        fail("train+heldout is not the 120 frozen records")
    counts = {}
    for r in train:
        if [m["role"] for m in r["messages"]] != ["system", "user",
                                                  "assistant"]:
            fail("%s: message structure is not system/user/assistant"
                 % r["instance_id"])
        target = r.get("stage6_training_target")
        content = r["messages"][2]["content"]
        if content != target:
            fail("%s: assistant turn != stage6_training_target"
                 % r["instance_id"])
        m = CLASS_LINE_RE.match(content)
        if not m:
            fail("%s: assistant turn is not a class line: %r"
                 % (r["instance_id"], content))
        if r.get("family") != m.group(1):
            fail("%s: family %r != class line %r"
                 % (r["instance_id"], r.get("family"), m.group(1)))
        if "KAI_PATCH" in content or "run_command" in content:
            fail("%s: patch content in a classification target"
                 % r["instance_id"])
        counts[m.group(1)] = counts.get(m.group(1), 0) + 1
    table = {}
    for cls, n in sorted(counts.items()):
        table[cls] = round(102.0 / (19 * n), 4)
    weights = []
    for r in train:
        w = r.get("stage6_weight")
        if not isinstance(w, (int, float)) or isinstance(w, bool) \
                or w <= 0:
            fail("%s: stage6_weight is not a positive number: %r"
                 % (r["instance_id"], w))
        want = table[r["family"]]
        if abs(w - want) > 0.00005:
            fail("%s: stage6_weight %r != recomputed %r"
                 % (r["instance_id"], w, want))
        weights.append(w)
    mean_w = sum(weights) / len(weights)
    if abs(mean_w - 1.0) > 0.001:
        fail("train weights mean %r != 1.0" % mean_w)
    for r in heldout:
        if [m["role"] for m in r["messages"]] != ["system", "user",
                                                  "assistant"]:
            fail("%s: message structure is not system/user/assistant"
                 % r["instance_id"])
        content = r["messages"][2]["content"]
        if content != r.get("stage6_training_target"):
            fail("%s: assistant turn != stage6_training_target"
                 % r["instance_id"])
        if not CLASS_LINE_RE.match(content):
            fail("%s: heldout assistant turn is not a class line: %r"
                 % (r["instance_id"], content))
        w = r.get("stage6_weight")
        if w is not None and (not isinstance(w, (int, float))
                              or isinstance(w, bool) or w <= 0):
            fail("%s: heldout stage6_weight is not null-or-positive: %r"
                 % (r["instance_id"], w))
    return {"class_counts": counts, "weight_table": table,
            "weight_mean": mean_w}


def compute_group_weight_sums(micro_order, weights, grad_accum):
    """Weight sum of each accumulation group, in group order.

    micro_order is the epoch's shuffled micro list (each entry a
    1-element index list, as epoch_micro_batches returns); weights
    is the per-dataset-index weight list. Groups are the consecutive
    chunks of grad_accum micros; the final partial group keeps its
    own (smaller) sum -- the training loop divides by the sum of the
    group the micro belongs to, never by grad_accum.
    """
    flat = [idx[0] for idx in micro_order]
    sums = []
    for start in range(0, len(flat), grad_accum):
        group = flat[start:start + grad_accum]
        sums.append(sum(weights[i] for i in group))
    return sums


def parse_class_line(text):
    """Family named by the first line of generated text, or None
    when the first line is not exactly a class line."""
    first = (text.split("\n")[0] if text else "").strip()
    m = CLASS_LINE_RE.match(first)
    return m.group(1) if m else None


def score_gate_generation(completion, gold_family):
    """(format_ok, class_match, gen_first_line) for one held-out
    generation. format_ok: first line is exactly a class line.
    class_match: that line names the gold family."""
    first = (completion.split("\n")[0] if completion else "").strip()
    fam = parse_class_line(completion)
    return (fam is not None, fam == gold_family, first)


def select_best_epoch(gate_records):
    """The pointer candidate: highest class_match, tie-break highest
    format_rate, then latest epoch. Returns the gate record or None
    when no epoch gate ran."""
    if not gate_records:
        return None
    return sorted(gate_records,
                  key=lambda g: (g["class_match"], g["format_rate"],
                                 g["epoch"]))[-1]


def build_epoch_checkpoint_meta(run_identity, epoch, global_step,
                                corpus_sha, heldout_sha,
                                manifest_sha, adapter_files, gate,
                                resume_info=None):
    return {
        "run_identity": run_identity,
        "epoch": epoch,
        "global_step": global_step,
        "corpus_sha256": corpus_sha,
        "heldout_sha256": heldout_sha,
        "config_manifest_sha256": manifest_sha,
        "init_adapter_source": None,
        "init_adapter_sha256": None,
        "parent_run_identity": None,
        "parent_checkpoint_dataset": None,
        "resume_from_dataset": None,
        "resume_from_global_step": 0,
        "adapter_files": adapter_files,
        "gate": gate,
    } | (resume_info or {})


def reconcile(global_step, local_optimizer_steps,
               epoch_checkpoint_records, gate_records,
               expected_optimizer_steps, resume_global_step=0,
               resume_epoch=0):
    """Exact completion contract for fresh and weights-only runs.

    A resumed run counts global steps from the banked checkpoint,
    while local_optimizer_steps counts only work done in this session.
    Only newly published epoch datasets are required here."""
    best = select_best_epoch(gate_records)
    return (
        global_step == expected_optimizer_steps
        and local_optimizer_steps == expected_optimizer_steps
            - resume_global_step
        and len(epoch_checkpoint_records) == 6 - resume_epoch
        and [r["epoch"] for r in epoch_checkpoint_records]
            == list(range(resume_epoch + 1, 7))
        and all(x.get("privacy_api_verified") is True
                for x in epoch_checkpoint_records)
        and best is not None and best["class_match"] >= 1
    )


def resolve_resume_adapter(dataset_id, resume_epoch, resume_global_step,
                           expected_sha256, train_sha, heldout_sha,
                           manifest_sha):
    """Resolve and validate a banked Stage 6 adapter mounted as a
    Kaggle dataset. Only adapter weights are loaded; optimizer state
    is intentionally not part of the checkpoint contract."""
    if not isinstance(dataset_id, str) or "/" not in dataset_id:
        fail("--resume_from_dataset must be owner/slug")
    owner, slug = dataset_id.split("/", 1)
    if owner != "your-kaggle-username" or slug not in EPOCH_SLUGS:
        fail("resume dataset must be a Stage 6 epoch dataset owned by "
             "your-kaggle-username: %r" % dataset_id)
    if not (1 <= resume_epoch <= 5):
        fail("resume epoch must be in [1, 5], got %r" % resume_epoch)
    if slug != EPOCH_SLUGS[resume_epoch - 1]:
        fail("resume dataset %s does not match completed epoch %d"
             % (dataset_id, resume_epoch))
    # Kaggle mounts datasets at /kaggle/input/<slug> in some
    # session types and at /kaggle/input/datasets/<owner>/<slug>
    # in others (the nested form is what a live draft session
    # showed on 2026-12-05, verified by ls in the session
    # console). Accept either root; every check below keys off
    # adapter_dir, so validation is identical for both.
    candidates = [
        os.path.join("/kaggle/input", slug),
        os.path.join("/kaggle/input", "datasets", owner, slug),
    ]
    adapter_dir = None
    for cand in candidates:
        if os.path.isdir(cand):
            adapter_dir = cand
            break
    if adapter_dir is None:
        fail("resume dataset mount not found: %s"
             % " or ".join(candidates))
    adapter_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    config_path = os.path.join(adapter_dir, "adapter_config.json")
    meta_path = os.path.join(adapter_dir, "epoch_checkpoint.json")
    for path in (adapter_path, config_path, meta_path):
        if not os.path.isfile(path):
            fail("resume dataset missing required file: %s" % path)
    got_sha = sha256_file(adapter_path)
    if expected_sha256 and got_sha != expected_sha256:
        fail("resume adapter sha256 %s != expected %s"
             % (got_sha, expected_sha256))
    meta = json.load(open(meta_path, encoding="utf-8"))
    expected = {
        "run_identity": RUN_IDENTITY,
        "epoch": resume_epoch,
        "global_step": resume_global_step,
        "corpus_sha256": train_sha,
        "heldout_sha256": heldout_sha,
        "config_manifest_sha256": manifest_sha,
    }
    for key, want in expected.items():
        if meta.get(key) != want:
            fail("resume checkpoint metadata %s=%r != expected %r"
                 % (key, meta.get(key), want))
    pinned_file = meta.get("adapter_files", {}).get(
        "adapter_model.safetensors", {})
    if pinned_file.get("sha256") != got_sha:
        fail("resume checkpoint metadata adapter sha256 %r != file %s"
             % (pinned_file.get("sha256"), got_sha))
    if pinned_file.get("bytes") != os.path.getsize(adapter_path):
        fail("resume checkpoint metadata adapter byte size mismatch")
    return adapter_dir, got_sha, meta


def validate_resume_adapter_config(adapter_dir, cfg):
    """Fail closed if the banked adapter's LoRA shape differs."""
    path = os.path.join(adapter_dir, "adapter_config.json")
    adapter_cfg = json.load(open(path, encoding="utf-8"))
    checks = {
        "r": cfg["lora_r"],
        "lora_alpha": cfg["lora_alpha"],
        "lora_dropout": cfg["lora_dropout"],
    }
    for key, want in checks.items():
        if adapter_cfg.get(key) != want:
            fail("resume adapter config %s=%r != fixed %r"
                 % (key, adapter_cfg.get(key), want))
    if adapter_cfg.get("peft_type") != "LORA":
        fail("resume adapter peft_type is not LORA")


def publish_epoch_checkpoint(epoch, checkpoint_dir, cfg, man,
                             checkpoint_files, gate):
    """Create one distinct private Kaggle dataset for this epoch's
    adapter and verify privacy via API -- the v9 publish shape with
    a Stage 6 guard (no parent, no resume: refuse when the target
    dataset already exists, so a banked checkpoint is never
    overwritten). Returns the checkpoint record."""
    owner = man["kernel"]["checkpoint_dataset_owner"]
    slugs = man["kernel"]["epoch_checkpoint_dataset_slugs"]
    if len(slugs) != cfg["epochs"]:
        fail("manifest must name exactly %d epoch checkpoint datasets"
             % cfg["epochs"])
    slug = slugs[epoch - 1]
    if not re.fullmatch(r"[a-z0-9-]+", slug):
        fail("unsafe Kaggle checkpoint dataset slug: %r" % slug)
    dataset_id = "%s/%s" % (owner, slug)
    if tr._dataset_exists(owner, slug):
        fail("refusing to publish over existing dataset: %s"
             % dataset_id)
    title = "KAI-" + slug
    metadata = tr._kaggle_dataset_metadata(owner, slug, title)
    with open(os.path.join(checkpoint_dir, "dataset-metadata.json"),
              "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)
    privacy = None
    api_error = None
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        from kagglesdk.datasets.types.dataset_api_service import ApiUpdateDatasetMetadataRequest
        from kagglesdk.datasets.types.dataset_types import DatasetSettings, SettingsLicense
        api = KaggleApi()
        api.authenticate()
        print("KAGGLE_DATASET_CREATE_REQUEST epoch=%d slug=%s title=%r"
              % (epoch, slug, title), flush=True)
        create_response = api.dataset_create_new(
            checkpoint_dir, public=False, quiet=False,
            convert_to_csv=False)
        if create_response is None:
            raise RuntimeError(
                "Kaggle dataset_create_new returned no response")
        create_error = getattr(create_response, "error", "")
        if create_error:
            raise RuntimeError("Kaggle dataset creation error: %s"
                               % create_error)
        print("KAGGLE_DATASET_CREATE epoch=%d slug=%s public=False"
              % (epoch, slug), flush=True)
        last_privacy_error = None
        for attempt in range(1, 7):
            try:
                update = ApiUpdateDatasetMetadataRequest()
                update.owner_slug = owner
                update.dataset_slug = slug
                settings = DatasetSettings()
                settings.title = title
                settings.is_private = True
                license_other = SettingsLicense()
                license_other.name = "other"
                settings.licenses = [license_other]
                update.settings = settings
                with api.build_kaggle_client() as client:
                    update_response = client.datasets.dataset_api_client.update_dataset_metadata(update)
                    update_errors = (getattr(update_response, "errors", None) or
                                     getattr(update_response, "error", None))
                    if update_errors:
                        raise RuntimeError(
                            "Kaggle privacy update errors: %r"
                            % update_errors)
                privacy = tr.kaggle_dataset_privacy(owner, slug)
                if privacy is True:
                    break
                last_privacy_error = (
                    "get_dataset_metadata response has no explicit "
                    "is_private field" if privacy is None
                    else "API returned is_private=%r" % privacy)
            except Exception as exc:
                last_privacy_error = repr(exc)
            if attempt < 6:
                time.sleep(5)
        if privacy is not True:
            raise RuntimeError("privacy update/readback did not verify: "
                               "%s" % last_privacy_error)
    except Exception as exc:
        api_error = repr(exc)
    if privacy is not True:
        fail("epoch %d dataset %s privacy not affirmatively set/read "
             "back as private (value=%r error=%s); stop and inspect "
             "Kaggle page" % (epoch, dataset_id, privacy, api_error))
    dataset_url = "https://www.kaggle.com/datasets/%s/%s" % (owner, slug)
    record = {
        "epoch": epoch,
        "dataset": dataset_id,
        "url": dataset_url,
        "privacy_requested": "private",
        "privacy_api_verified": True,
        "manual_privacy_badge_check_required": True,
        "adapter_files": checkpoint_files,
        "corpus_sha256": man["inputs"]["train_corpus_sha256"],
        "heldout_sha256": man["inputs"]["heldout_corpus_sha256"],
        "gate": gate,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                        time.gmtime()),
    }
    print("EPOCH_CHECKPOINT_PERSISTED: "
          + json.dumps(record, sort_keys=True), flush=True)
    print("MANUAL_PRIVACY_BADGE_CHECK_REQUIRED: " + dataset_url,
          flush=True)
    return record


def run_gate(model, tokenizer, device, heldout_prefixes,
             heldout_records, epoch, global_step):
    """Per-epoch format gate: greedy-generate the class line for
    each held-out record from the training prefix. Same generation
    shape as the Stage 4 selection probe (greedy, eos set includes
    <end_of_turn> id 106). Returns the gate record dict."""
    import torch
    gen_eos = model.generation_config.eos_token_id
    eos_ids = set(gen_eos if isinstance(gen_eos, (list, tuple))
                  else [gen_eos])
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)
    eos_ids.add(106)  # <end_of_turn>: the trained stop
    was_cache = model.config.use_cache
    model.config.use_cache = True
    model.eval()
    per_record = []
    n_format = 0
    n_match = 0
    for prefix_ids, rec in zip(heldout_prefixes, heldout_records):
        gold_family = rec["family"]
        gold_line = "TASK_CLASS: " + gold_family
        inp = torch.tensor([prefix_ids], device=device)
        with torch.no_grad():
            gen = model.generate(
                inp, max_new_tokens=32, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=sorted(eos_ids))
        new_ids = gen[0][inp.shape[1]:]
        completion = tokenizer.decode(new_ids,
                                      skip_special_tokens=True)
        format_ok, class_match, gen_first = score_gate_generation(
            completion, gold_family)
        n_format += int(format_ok)
        n_match += int(class_match)
        per_record.append({
            "instance_id": rec["instance_id"],
            "family": gold_family,
            "gold_line": gold_line,
            "gen_first_line": gen_first,
            "format_ok": format_ok,
            "class_match": class_match,
            "gen_new_tokens": int(len(new_ids)),
        })
        print("GATE_TASK %s epoch=%d format=%s match=%s gen=%r"
              % (rec["instance_id"], epoch, format_ok, class_match,
                 gen_first), flush=True)
    model.train()
    model.config.use_cache = was_cache
    gate = {
        "epoch": epoch,
        "global_step": global_step,
        "n": len(heldout_records),
        "format_ok": n_format,
        "format_rate": round(n_format / len(heldout_records), 4),
        "class_match": n_match,
        "class_match_rate": round(n_match / len(heldout_records), 4),
        "per_record": per_record,
    }
    print("GATE_EPOCH_%d: format %d/%d class_match %d/%d"
          % (epoch, n_format, len(heldout_records), n_match,
             len(heldout_records)), flush=True)
    return gate


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--corpus_train", required=True)
    ap.add_argument("--corpus_heldout", required=True)
    ap.add_argument("--base_model", required=True,
                    help="local path of the pinned base model mount")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--dequant_dir", default=None)
    ap.add_argument("--resume_from_dataset", default=None,
                    help="banked private Stage 6 dataset, owner/slug")
    ap.add_argument("--resume_from_epoch", type=int, default=1,
                    help="completed epoch represented by the banked adapter")
    ap.add_argument("--resume_from_global_step", type=int, default=13,
                    help="global optimizer step represented by that adapter")
    ap.add_argument("--resume_adapter_sha256", default=None,
                    help="optional pinned adapter_model.safetensors SHA-256")
    args = ap.parse_args()

    man = load_manifest(args.manifest)
    cfg = man["training"]
    pins = man["inputs"]

    # ---- input pins ---------------------------------------------------
    for key, path in (("train_corpus_sha256", args.corpus_train),
                      ("heldout_corpus_sha256", args.corpus_heldout)):
        want = pins.get(key)
        if not isinstance(want, str) or not re.fullmatch(r"[0-9a-f]{64}",
                                                         want):
            fail("manifest inputs %s is not a frozen sha256 pin" % key)
        got = sha256_file(path)
        if got != want:
            fail("corpus sha256 %s != manifest pin %s" % (got, want))
    train_sha = pins["train_corpus_sha256"]
    heldout_sha = pins["heldout_corpus_sha256"]

    train = load_records(args.corpus_train)
    heldout = load_records(args.corpus_heldout)
    corpus_info = validate_corpus_records(train, heldout)
    print("CORPUS_VALIDATED train=102 heldout=18 weight_mean=%.5f"
          % corpus_info["weight_mean"], flush=True)
    weights = [r["stage6_weight"] for r in train]

    # The base must be a Kaggle model input. The corpus is embedded
    # in the kernel and staged to /kaggle/working -- it is NOT a
    # dataset input, so no /kaggle/input requirement applies to it.
    kaggle_input_root = os.path.realpath("/kaggle/input") + os.sep
    base_real = os.path.realpath(args.base_model)
    if not base_real.startswith(kaggle_input_root):
        fail("base model must be a pre-uploaded Kaggle input under "
             "/kaggle/input")

    if os.path.isdir(args.output_dir) and os.listdir(args.output_dir):
        fail("output_dir %s is not fresh; the Stage 6 run requires a "
             "fresh output_dir" % args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    status = v1.StatusWriter(args.output_dir)
    status.update(state="starting", run=RUN_IDENTITY,
                  corpus_sha256=train_sha,
                  heldout_sha256=heldout_sha)
    status.log("start", run=RUN_IDENTITY, corpus_train=args.corpus_train,
               corpus_heldout=args.corpus_heldout,
               base_model=args.base_model,
               epochs=cfg["epochs"],
               expected_records=cfg["expected_records"],
               expected_optimizer_steps=cfg["expected_optimizer_steps"])

    # ---- MEASURE gate (before any model load) ------------------------
    import torch
    from transformers import (AutoTokenizer,
                              get_cosine_schedule_with_warmup)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    features = []
    lengths = {}
    for r in train:
        f = tr.build_feature(tokenizer, r)
        features.append(f)
        lengths[r["instance_id"]] = len(f[0])
    heldout_prefixes = []
    heldout_lengths = {}
    for r in heldout:
        f = tr.build_feature(tokenizer, r)
        labels = f[1]
        prefix_len = len(labels) - sum(1 for x in labels if x != -100)
        heldout_prefixes.append(f[0][:prefix_len])
        heldout_lengths[r["instance_id"]] = len(f[0])
    all_lengths = dict(lengths)
    all_lengths.update(heldout_lengths)
    over = {k: v for k, v in all_lengths.items()
            if v > cfg["max_seq_len"]}
    with open(os.path.join(args.output_dir, "token_lengths_kernel.json"),
              "w", encoding="utf-8") as fh:
        json.dump({"cap": cfg["max_seq_len"], "lengths": all_lengths,
                   "over_cap": over}, fh, indent=2, sort_keys=True)
    status.log("measure", records=len(all_lengths),
               tokens_min=min(all_lengths.values()),
               tokens_max=max(all_lengths.values()),
               over_cap=sorted(over))
    if over:
        print("MEASURE_GATE_FAIL: %d record(s) exceed %d tokens: %s"
              % (len(over), cfg["max_seq_len"],
                 ", ".join("%s=%d" % kv for kv in sorted(over.items()))),
              flush=True)
        status.update(state="measure_gate_fail", over_cap=sorted(over))
        return 3
    print("MEASURE_GATE_PASS: %d records, max %d tokens (cap %d)"
          % (len(all_lengths), max(all_lengths.values()),
             cfg["max_seq_len"]), flush=True)

    # ---- step arithmetic ----------------------------------------------
    micros_per_epoch = math.ceil(len(train) / cfg["micro_batch_size"])
    steps_per_epoch = math.ceil(micros_per_epoch / cfg["grad_accum"])
    total_steps = steps_per_epoch * cfg["epochs"]
    if total_steps != cfg["expected_optimizer_steps"]:
        fail("step arithmetic: computed %d total steps, manifest "
             "expects %d" % (total_steps,
                             cfg["expected_optimizer_steps"]))
    status.log("steps_planned", micros_per_epoch=micros_per_epoch,
               steps_per_epoch=steps_per_epoch, total_steps=total_steps)
    resume_epoch = args.resume_from_epoch if args.resume_from_dataset else 0
    resume_global_step = (args.resume_from_global_step
                          if args.resume_from_dataset else 0)
    if args.resume_from_dataset:
        if resume_global_step != resume_epoch * steps_per_epoch:
            fail("resume global step %d must equal completed epoch %d "
                 "* %d steps/epoch" %
                 (resume_global_step, resume_epoch, steps_per_epoch))
        if resume_global_step >= total_steps:
            fail("resume checkpoint leaves no epochs to train")
        if not args.resume_adapter_sha256:
            if args.resume_from_dataset == \
                    "your-kaggle-username/kai-stage6-pointer-e1":
                args.resume_adapter_sha256 = (
                    "56edc57ca4f3bccc2cab256b24336e47ee180fc81679c3c9726ed4e54984a787")
            else:
                fail("--resume_adapter_sha256 is required for a non-e1 "
                     "resume dataset")
        resume_info = {
            "resume_from_dataset": args.resume_from_dataset,
            "resume_from_global_step": resume_global_step,
            "resume_from_epoch": resume_epoch,
        }
    else:
        if args.resume_adapter_sha256:
            fail("--resume_adapter_sha256 requires --resume_from_dataset")
        resume_info = {}

    # ---- base + fresh or banked adapter (precedent load path, via v1) --
    torch.manual_seed(cfg["seed"])
    import random as _random
    _random.seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_dtype, is_quantized = v1.resolve_load_dtype(
        args.base_model, "auto", device)
    dequant_dir = None
    if is_quantized:
        dequant_dir = args.dequant_dir or os.path.join(
            os.path.dirname(os.path.abspath(args.output_dir)),
            "dequant_base")
        v1.dequantize_base(args.base_model, dequant_dir)
        base_model = v1.load_qlora_base(dequant_dir, device)
        placed_by_device_map = True
        n_norm = 0
        for pname, param in base_model.named_parameters():
            if "norm" in pname and param.dtype != torch.float32:
                param.data = param.data.to(torch.float32)
                n_norm += 1
        print("qlora prep: %d norm params cast to fp32" % n_norm)
        tr.offload_per_layer_embedding(base_model)
    else:
        base_model = v1.load_causal_lm(args.base_model, load_dtype)
        placed_by_device_map = False

    # Score the base before loading any banked adapter. Fresh runs keep
    # the original zero-effect LoRA baseline; resumed runs score the
    # bare base, then load only the banked adapter weights.
    class _Cfg(object):
        pass
    lcfg = _Cfg()
    lcfg.lora_r = cfg["lora_r"]
    lcfg.lora_alpha = cfg["lora_alpha"]
    lcfg.lora_dropout = cfg["lora_dropout"]
    lcfg.lora_target_modules = cfg["lora_target_modules_regex"]
    resume_adapter_dir = None
    resume_adapter_sha = None
    if args.resume_from_dataset:
        resume_adapter_dir, resume_adapter_sha, resume_meta = (
            resolve_resume_adapter(
                args.resume_from_dataset, resume_epoch,
                resume_global_step, args.resume_adapter_sha256,
                train_sha, heldout_sha, sha256_file(args.manifest)))
        validate_resume_adapter_config(resume_adapter_dir, cfg)
        base_gate_model = base_model
    else:
        model = v1.get_peft_model(base_model, v1.build_lora_config(lcfg))
        if not placed_by_device_map:
            model.to(device)
        base_gate_model = model

    base_gate_model.config.use_cache = True
    gate_records = []
    gate0 = run_gate(base_gate_model, tokenizer, device, heldout_prefixes,
                     heldout, epoch=0, global_step=0)
    gate_records.append(gate0)
    with open(os.path.join(args.output_dir, "gate_epoch_00.json"),
              "w", encoding="utf-8") as fh:
        json.dump(gate0, fh, indent=2, sort_keys=True)
    status.log("gate", epoch=0, global_step=0,
               format_ok=gate0["format_ok"],
               class_match=gate0["class_match"])

    if args.resume_from_dataset:
        from peft import PeftModel
        model = PeftModel.from_pretrained(
            base_model, resume_adapter_dir, is_trainable=True)
        if not placed_by_device_map:
            model.to(device)
        gate1 = run_gate(model, tokenizer, device, heldout_prefixes,
                         heldout, epoch=resume_epoch,
                         global_step=resume_global_step)
        gate_records.append(gate1)
        with open(os.path.join(
                args.output_dir,
                "gate_epoch_%02d.json" % resume_epoch),
                "w", encoding="utf-8") as fh:
            json.dump(gate1, fh, indent=2, sort_keys=True)
        status.log("gate", epoch=resume_epoch,
                   global_step=resume_global_step,
                   format_ok=gate1["format_ok"],
                   class_match=gate1["class_match"],
                   resume_from_dataset=args.resume_from_dataset)
    else:
        model.config.use_cache = False

    model.config.use_cache = False
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    if cfg["gradient_checkpointing"]:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    status.log("model_ready", base_model=args.base_model,
               quantized=is_quantized, dequant_dir=dequant_dir,
               resume_from_dataset=args.resume_from_dataset,
               resume_from_global_step=resume_global_step)

    # ---- optimiser / scheduler -----------------------------------------
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        fail("no trainable parameters after PEFT wrapping -- the "
             "target-modules regex matched nothing")
    optimizer = torch.optim.AdamW(
        trainable, lr=cfg["learning_rate"], betas=(0.9, 0.999),
        weight_decay=cfg["weight_decay"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, cfg["warmup_steps"], max(total_steps,
                                            cfg["warmup_steps"] + 1))

    dataset = v1.TraceDataset(features)
    collate = v1.make_collate(tokenizer.pad_token_id)

    # ---- training loop (weighted loss; partial group keeps its own
    # weight sum) ---------------------------------------------------------
    # Weights-only continuation: AdamW moments are fresh, while the
    # cosine schedule is advanced to the original global-step position.
    model.train()
    global_step = resume_global_step
    local_optimizer_steps = 0
    step_losses = []
    epoch_checkpoint_records = []
    if resume_global_step:
        for _ in range(resume_global_step):
            scheduler.step()
    for epoch in range(resume_epoch, cfg["epochs"]):
        micros = v1.epoch_micro_batches(len(dataset),
                                        cfg["micro_batch_size"],
                                        cfg["seed"], epoch)
        group_sizes = tr.accumulation_group_sizes(len(micros),
                                                  cfg["grad_accum"])
        group_weight_sums = compute_group_weight_sums(
            micros, weights, cfg["grad_accum"])
        accum_count = 0
        accum_weighted = 0.0
        for mi, batch_idx in enumerate(micros):
            group_no = mi // cfg["grad_accum"]
            group_sum = group_weight_sums[group_no]
            w = weights[batch_idx[0]]
            batch = collate([dataset[i] for i in batch_idx])
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = tr.tail_loss(model, batch)
            # Weighted mean over the group: this micro contributes
            # w_i / sum_w(group) of its token-mean CE. The logged
            # step loss is the same weighted mean.
            (loss * (w / group_sum)).backward()
            accum_count += 1
            accum_weighted += float(loss.item()) * w
            if torch.cuda.is_available():
                print("micro epoch %d mi %d rec %s len %d w %.4f "
                      "peak_gib %.3f"
                      % (epoch, mi, train[batch_idx[0]]["instance_id"],
                         int(batch["input_ids"].shape[1]), w,
                         torch.cuda.max_memory_allocated() / 2**30),
                      flush=True)
            last_micro = (mi == len(micros) - 1)
            if accum_count == cfg["grad_accum"] or last_micro:
                torch.nn.utils.clip_grad_norm_(
                    trainable, cfg["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                local_optimizer_steps += 1
                step_loss = accum_weighted / group_sum
                step_losses.append(step_loss)
                accum_count, accum_weighted = 0, 0.0
                status.update(state="running", global_step=global_step,
                              epoch=epoch, loss=step_loss)
                status.log("step", step=global_step, epoch=epoch,
                           loss=step_loss,
                           lr=scheduler.get_last_lr()[0])
                print("step %d epoch %d loss %.4f" % (global_step, epoch,
                                                      step_loss),
                      flush=True)
        # ---- per-epoch format gate, then checkpoint + publish --------
        epoch_num = epoch + 1
        gate = run_gate(model, tokenizer, device, heldout_prefixes,
                        heldout, epoch=epoch_num,
                        global_step=global_step)
        gate_records.append(gate)
        with open(os.path.join(
                args.output_dir, "gate_epoch_%02d.json" % epoch_num),
                "w", encoding="utf-8") as fh:
            json.dump(gate, fh, indent=2, sort_keys=True)
        status.log("gate", epoch=epoch_num, global_step=global_step,
                   format_ok=gate["format_ok"],
                   class_match=gate["class_match"])
        epoch_dir = os.path.join(args.output_dir,
                                 "epoch-%02d" % epoch_num)
        if os.path.exists(epoch_dir):
            fail("epoch checkpoint directory already exists: %s"
                 % epoch_dir)
        os.makedirs(epoch_dir)
        model.save_pretrained(epoch_dir, safe_serialization=True)
        tokenizer.save_pretrained(epoch_dir)
        adapter_files = {}
        for name in sorted(os.listdir(epoch_dir)):
            p = os.path.join(epoch_dir, name)
            if os.path.isfile(p):
                adapter_files[name] = {"bytes": os.path.getsize(p),
                                       "sha256": sha256_file(p)}
        if "adapter_model.safetensors" not in adapter_files:
            fail("epoch %d checkpoint has no adapter_model.safetensors"
                 % epoch_num)
        if "adapter_config.json" not in adapter_files:
            fail("epoch %d checkpoint has no adapter_config.json"
                 % epoch_num)
        epoch_meta = build_epoch_checkpoint_meta(
            RUN_IDENTITY, epoch_num, global_step, train_sha,
            heldout_sha, sha256_file(args.manifest), adapter_files,
            gate, resume_info={
                "init_adapter_source": args.resume_from_dataset,
                "init_adapter_sha256": resume_adapter_sha,
                "parent_run_identity": (RUN_IDENTITY
                                        if args.resume_from_dataset else None),
                "parent_checkpoint_dataset": args.resume_from_dataset,
                "resume_from_dataset": args.resume_from_dataset,
                "resume_from_global_step": resume_global_step,
            } if args.resume_from_dataset else None)
        with open(os.path.join(epoch_dir, "epoch_checkpoint.json"),
                  "w", encoding="utf-8") as fh:
            json.dump(epoch_meta, fh, indent=2, sort_keys=True)
        checkpoint_record = publish_epoch_checkpoint(
            epoch_num, epoch_dir, cfg, man, adapter_files, gate)
        epoch_checkpoint_records.append(checkpoint_record)
        # The private Kaggle dataset is now the durable checkpoint.
        # Remove the local copy so no checkpoint exists only in the
        # session disk.
        shutil.rmtree(epoch_dir)
        status.log("epoch_checkpoint_persisted", epoch=epoch_num,
                   dataset=checkpoint_record["dataset"],
                   privacy_api_verified=True,
                   global_step=global_step,
                   gate_class_match=gate["class_match"],
                   gate_format_ok=gate["format_ok"])
        status.log("epoch_end", epoch=epoch, global_step=global_step)

    # ---- final records ---------------------------------------------------
    best = select_best_epoch(gate_records[1:])  # banked + newly trained
    reconciled = reconcile(
        global_step, local_optimizer_steps, epoch_checkpoint_records,
        gate_records[1:], cfg["expected_optimizer_steps"],
        resume_global_step=resume_global_step,
        resume_epoch=resume_epoch)
    run_manifest = {
        "run_identity": RUN_IDENTITY,
        "kernel_id": KERNEL_ID,
        "config_manifest_sha256": sha256_file(args.manifest),
        "corpus_sha256": train_sha,
        "heldout_sha256": heldout_sha,
        "base_model": args.base_model,
        "base_model_id": cfg["base_model_id"],
        "training": cfg,
        "optimizer_steps_actual": global_step,
        "optimizer_steps_this_session": local_optimizer_steps,
        "optimizer_steps_expected": cfg["expected_optimizer_steps"],
        "resume": ({
            "mode": "weights_only",
            "dataset": args.resume_from_dataset,
            "completed_epoch": resume_epoch,
            "global_step": resume_global_step,
            "adapter_sha256": resume_adapter_sha,
            "optimizer_state_restored": False,
            "scheduler_position_restored_by_fast_forward": True,
        } if args.resume_from_dataset else {
            "mode": "fresh",
            "dataset": None,
            "completed_epoch": 0,
            "global_step": 0,
            "optimizer_state_restored": False,
        }),
        "steps_reconciled": reconciled,
        "step_losses": step_losses,
        "token_lengths_max": max(all_lengths.values()),
        "gate_records": gate_records,
        "best_epoch": best,
        "epoch_checkpoints": epoch_checkpoint_records,
        "final_adapter_dataset": epoch_checkpoint_records[-1]["dataset"],
        "finished_at": v1.utc_now(),
    }
    with open(os.path.join(args.output_dir, "run_manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump(run_manifest, fh, indent=2, sort_keys=True)
    with open(os.path.join(args.output_dir, "gate_records.json"), "w",
              encoding="utf-8") as fh:
        json.dump(gate_records, fh, indent=2, sort_keys=True)
    completion = {
        "measure_gate": "pass",
        "run_identity": RUN_IDENTITY,
        "training_completed": True,
        "optimizer_steps_this_session": local_optimizer_steps,
        "resume_from_dataset": args.resume_from_dataset,
        "resume_from_global_step": resume_global_step,
        "steps_reconciled": reconciled,
        "epochs_completed": resume_epoch + len(epoch_checkpoint_records),
        "epochs_completed_this_session": len(epoch_checkpoint_records),
        "epoch_checkpoint_datasets": [x["dataset"] for x in
                                      epoch_checkpoint_records],
        "epoch_checkpoint_urls": [x["url"] for x in
                                  epoch_checkpoint_records],
        "final_adapter_dataset": epoch_checkpoint_records[-1]["dataset"],
        "privacy_api_verified_for_all_epochs": all(
            x.get("privacy_api_verified") is True
            for x in epoch_checkpoint_records),
        "manual_privacy_badge_check_required": True,
        "gate_base_epoch0": gate_records[0],
        "gate_best_epoch": best,
        "pass_bar": "best trained epoch held-out class_match >= 1 "
                    "(beats the Stage 4 base number 0/120)",
        "pass": bool(reconciled),
        "note": "Check the Kaggle page privacy badge for each epoch "
                "dataset before using any checkpoint in fleet smokes.",
    }
    with open(os.path.join(args.output_dir, "completion_report.json"),
              "w", encoding="utf-8") as fh:
        json.dump(completion, fh, indent=2, sort_keys=True)
    status.update(state="finished" if reconciled else "completed_unreconciled",
                  global_step=global_step,
                  steps_reconciled=reconciled)
    status.log("finish", global_step=global_step,
               steps_reconciled=reconciled,
               best_epoch=(best or {}).get("epoch"),
               best_class_match=(best or {}).get("class_match"))
    print("RUN_COMPLETE: global steps %d/78 (%d this session); "
          "reconciled=%s; %d new epoch adapter datasets; "
          "best epoch=%s class_match=%s/18; final=%s"
          % (global_step, local_optimizer_steps, reconciled,
             len(epoch_checkpoint_records),
             (best or {}).get("epoch"), (best or {}).get("class_match"),
             epoch_checkpoint_records[-1]["dataset"]), flush=True)
    return 0 if reconciled else 4


if __name__ == "__main__":
    sys.exit(main())
