"""Frozen B/C replay and preregistered inference interventions; TRAIN/VALID only.

Formal mode never fits a model, optimizes an action, or opens TEST.  Mechanism QA
uses genuine cached input records with an explicitly RANDOM tiny BertModel.
"""
import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ARMS = ("tuned_global", "tuned_attention")
LOCKED_CHECKPOINTS = {
    "tuned_global": "f18221949f6fd53b3fd49b3236a9f9c7b534a3be8635af7f1978129bc85d5992",
    "tuned_attention": "97848a0d4b1adf52bc63eaf90385092b36d8d20c99e5ff36087cf9c39ad92fe1",
}
LOCKED_INIT = "07a7078dd46525fcf3286ae605f4804a854e63ccf28fd4f527d1be5e26395968"
LOCKED_MODEL = "5f4a07c8d86e51fbd245a64c0329541bd8b6eb929937e09c8e33e3516303b9b7"
LOCKED_DATAIO = "5c35f5fc9db9246982ba42f1a20776fda856e3c6ee6e01e40777f1a49797b151"
LOCKED_RUN = "development_fp32_restart_20261210_101548"
FEATURE_KEYS = ("text_ids", "attention_mask", "token_type_ids", "text_content_mask",
                "audio", "audio_mask", "vision", "vision_mask",
                "description", "description_available")
UNIT_IDS = ("T0", "T1", "A0", "A1", "V0", "V1", "GA", "GV")
POLICIES = ("native", "none", "GA_off", "GV_off", "both_full", "GA_full",
            "GV_full", "B_global", "C_mean", "C_row_coeff")
REMOVALS = {"raw_T_off": (0, 1), "raw_A_off": (2, 3), "raw_V_off": (4, 5),
            "raw_A_and_GA_off": (2, 3, 6), "raw_V_and_GV_off": (4, 5, 7)}


class AuditBlocked(RuntimeError):
    """A necessary pinned artifact is absent or disagrees; never substitute it."""


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(path))


def require(condition, message):
    if not bool(condition):
        raise AuditBlocked(message)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metrics(y, p):
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    require(y.shape == p.shape and y.ndim == 1 and len(y), "Metric shape/empty error")
    require(np.isfinite(y).all() and np.isfinite(p).all(), "Nonfinite scores/labels")
    corr = float(np.corrcoef(y, p)[0, 1]) if np.std(y) > 0 and np.std(p) > 0 else None
    return {"N": len(y), "MAE": float(np.abs(y - p).mean()), "Corr": corr,
            "Acc3": float((np.searchsorted([-.1, .1], p, side="left") ==
                           np.searchsorted([-.1, .1], y, side="left")).mean())}


def csv_reference(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    y = np.array([float(r["y"]) for r in rows], np.float64)
    p = np.array([float(r["prediction"]) for r in rows], np.float64)
    alpha = np.array([[float(r["alpha_GA"]), float(r["alpha_GV"])] for r in rows], np.float32)
    require(len(rows) == 647 and len(set(ids)) == 647, "Reference must contain 647 unique VALID IDs")
    require(np.isfinite(alpha).all() and ((alpha >= 0) & (alpha <= 1)).all(), "Invalid reference alpha")
    return {"rows": rows, "ids": ids, "y": y, "prediction": p, "alpha": alpha,
            "SHA256": sha256(path), "metrics": metrics(y, p)}


def load_locked_context(base_root, check_cache=True):
    """Read pinned B/C assets. Missing cache is blocked, never rebuilt.

    check_cache=False only postpones cache/source verification for GPU profiling;
    it does NOT waive checkpoint, code, reference, or metadata identities.
    """
    base = Path(base_root).resolve()
    require(base.is_dir(), "BASE_ROOT missing: " + str(base))
    final_path = base / "outputs/FINAL_STATUS.json"
    require(final_path.is_file(), "Missing accepted root FINAL_STATUS: " + str(final_path))
    final = read_json(final_path)
    require(final.get("status") == "completed" and not final.get("missing_arms") and
            not final.get("errors") and final.get("TEST_used") is False,
            "Root FINAL_STATUS is not the accepted completed TRAIN/VALID run")
    run_name = str(final.get("runs_directory", "")).replace("\\", "/").rstrip("/").split("/")[-1]
    require(run_name == LOCKED_RUN, "Unexpected run version: " + run_name)
    runs = base / "outputs" / run_name
    for name, expected in (("model.py", LOCKED_MODEL), ("dataio.py", LOCKED_DATAIO)):
        path = base / "code" / name
        require(path.is_file() and sha256(path) == expected, "Pinned original source differs: " + str(path))
    model_module = load_module(base / "code/model.py", "locked_chinese_frontend_model")
    dataio = load_module(base / "code/dataio.py", "locked_chinese_frontend_dataio")
    protocols, completes, references, checkpoints = {}, {}, {}, {}
    for arm in ARMS:
        folder = runs / arm / "seed_2026"
        for name in ("protocol.json", "complete.json", "valid_predictions.csv", "best.pt"):
            require((folder / name).is_file(), "Required cloud artifact absent: " + str(folder / name))
        protocol, complete = read_json(folder / "protocol.json"), read_json(folder / "complete.json")
        require(complete.get("status") == "completed" and complete.get("arm") == arm and
                complete.get("seed") == 2026 and complete.get("TEST_used") is False,
                "Complete marker identity differs: " + arm)
        require(protocol.get("amp") is False and protocol.get("numeric_precision") == "FP32" and
                protocol.get("initial_state_SHA256") == LOCKED_INIT,
                "Unmatched FP32 protocol: " + arm)
        require(protocol.get("train_N") == 2722 and protocol.get("valid_N") == 647 and
                not protocol.get("smoke") and protocol.get("TEST_used") is False,
                "Full TRAIN/VALID protocol required: " + arm)
        for name, expected in protocol["code_SHA256"].items():
            require((base / "code" / name).is_file() and sha256(base / "code" / name) == expected,
                    "Accepted source snapshot differs: " + name)
        cp = folder / "best.pt"
        cp_sha = sha256(cp)
        require(cp_sha == LOCKED_CHECKPOINTS[arm] == complete.get("checkpoint_SHA256"),
                "Checkpoint SHA mismatch: " + arm)
        ref = csv_reference(folder / "valid_predictions.csv")
        for k, value in ref["metrics"].items():
            recorded = complete["VALID"][k]
            require((value is None and recorded is None) or abs(value - recorded) <= 1e-12,
                    "Reference CSV does not reproduce complete metric: " + arm + "/" + k)
        protocols[arm], completes[arm], references[arm], checkpoints[arm] = protocol, complete, ref, cp
    b, c = references[ARMS[0]], references[ARMS[1]]
    require(b["ids"] == c["ids"] and np.array_equal(b["y"], c["y"]), "B/C VALID ID/label mismatch")
    for key in ("data_manifest_SHA256", "pretrained_bert_files_SHA256", "initial_state_SHA256"):
        require(protocols[ARMS[0]][key] == protocols[ARMS[1]][key], "B/C protocol mismatch: " + key)
    require(np.array_equal(b["alpha"], np.repeat(b["alpha"][:1], 647, axis=0)), "B gate is not global")
    ctx = {"base_root": base, "runs_directory": runs, "final": final,
           "final_SHA256": sha256(final_path), "protocols": protocols, "complete": completes,
           "references": references, "checkpoints": checkpoints, "dataio": dataio,
           "model_module": model_module, "store": None}
    if check_cache:
        verify_cached_assets(ctx)
    return ctx


def verify_cached_assets(ctx):
    dataio, base = ctx["dataio"], ctx["base_root"]
    protocol = ctx["protocols"]["tuned_global"]
    cache_parent = base / ".cache/trainvalid"
    cache = cache_parent / ("simsv2_" + dataio.DATA_SHA256[:12] + "_fullseq_v2")
    manifest_path = cache / "manifest.json"
    require(manifest_path.is_file(), "Existing matched cache missing; no rebuild permitted: " + str(manifest_path))
    require(sha256(manifest_path) == protocol["data_manifest_SHA256"], "Training cache manifest SHA differs")
    bert = dataio.resolve_path(protocol["bert"], "directory")
    for rel, expected in protocol["pretrained_bert_files_SHA256"].items():
        file = bert / rel
        require(file.is_file() and sha256(file) == expected, "Pretrained BERT resource differs: " + str(file))
    # The prior existence/hash check makes the old implementation take its
    # validated reuse branch. It may check inputs/hashes, but cannot build anew.
    store = dataio.prepare_data(protocol["data"], protocol["descriptions"], cache_parent)
    require(store.path.resolve() == cache.resolve(), "Unexpected cache destination")
    valid = store.dataset("valid")
    ref = ctx["references"]["tuned_global"]
    require(valid.ids.astype(str).tolist() == ref["ids"], "VALID cache ID/order differs from accepted CSV")
    require(np.array_equal(np.asarray(valid.y).reshape(-1).astype(np.float64), ref["y"]),
            "VALID cache labels differ from accepted CSV")
    ctx.update(store=store, bert_dir=bert, cache_manifest_SHA256=sha256(manifest_path))
    return store


def load_locked_model(ctx, arm="tuned_global", device="cpu"):
    """Strictly restore the accepted real ChineseBERT model, without training."""
    require(arm in ARMS, "Only accepted B/C receivers are permitted")
    protocol = ctx["protocols"][arm]
    dataio = ctx["dataio"]
    bert = ctx.get("bert_dir") or dataio.resolve_path(protocol["bert"], "directory")
    for rel, expected in protocol["pretrained_bert_files_SHA256"].items():
        file = Path(bert) / rel
        require(file.is_file() and sha256(file) == expected, "BERT file mismatch: " + str(file))
    checkpoint = ctx["checkpoints"][arm]
    require(sha256(checkpoint) == LOCKED_CHECKPOINTS[arm], "Checkpoint changed after registration")
    cp = torch.load(checkpoint, map_location="cpu")
    require(isinstance(cp, dict) and "state" in cp and cp.get("arm") == arm and
            cp.get("seed") == 2026 and cp.get("epoch") == ctx["complete"][arm]["selected_epoch"],
            "Checkpoint internal identity differs: " + arm)
    require(cp.get("config", {}).get("initial_state_SHA256") == LOCKED_INIT and
            cp["config"].get("data_manifest_SHA256") == protocol["data_manifest_SHA256"],
            "Checkpoint training protocol differs")
    require(all(not torch.is_floating_point(v) or bool(torch.isfinite(v).all())
                for v in cp["state"].values()), "Checkpoint contains nonfinite tensors")
    cls = ctx["model_module"].SourceContextGSCE
    model = cls(str(bert), bert_trainable="last4", fusion=protocol["fusion"],
                gradient_checkpointing=False)
    model.load_state_dict(cp["state"], strict=True)
    require(not model.config.get("bert_injected"), "Random encoder prohibited in formal audit")
    # No optimization exists in this script; also remove accidental grad scope.
    model.requires_grad_(False)
    model.eval().to(device)
    return model


def move_features(batch, device):
    # Labels, IDs, raw text and row indices are scoring/identity metadata only.
    return {k: batch[k].to(device) for k in FEATURE_KEYS}


def minimal_evidence(evidence, device="cpu"):
    needed = ("vectors", "h", "unit_weight", "weights", "present", "unit_modality",
              "unit_source", "alpha", "alpha_raw", "description",
              "description_available", "source_pooled")
    result = {k: evidence[k].detach().to(device) for k in needed}
    result["unit_ids"] = evidence["unit_ids"]
    return result


def force_formed_alpha(model, evidence, value):
    """Reuse EXACT same upstream evidence; equal to public force_alpha in eval.

    This helper changes only whole-GA/GV amplitude. It does not split behavior
    from interpretation and never recomputes attention following source removal.
    """
    a = torch.as_tensor(value, device=evidence["h"].device, dtype=evidence["h"].dtype)
    n = len(evidence["h"])
    if a.ndim == 0:
        a = a.expand(n, 2)
    elif a.shape == (2,):
        a = a[None].expand(n, -1)
    require(tuple(a.shape) == (n, 2) and torch.isfinite(a).all() and
            ((a >= 0) & (a <= 1)).all(), "Invalid forced alpha")
    masked = a * evidence["description_available"].to(a.dtype)
    e = dict(evidence)
    h = torch.cat((evidence["h"][:, :6], evidence["description"] * masked[..., None]), 1)
    e.update(h=h, alpha=masked, alpha_raw=a)
    e["vectors"] = ((h * evidence["weights"][..., None])[:, :, None, :] *
                    model.source_slots[None, :, :, None]).reshape(n, 8, 3 * model.h)
    return e


def policy_values(ctx, native_alpha, indices):
    b = ctx["references"]["tuned_global"]["alpha"][0]
    c = ctx["references"]["tuned_attention"]["alpha"]
    # Mean uses no labels. No policy is selected by VALID performance.
    cmean = c.astype(np.float64).mean(0).astype(np.float32)
    return {"native": None, "none": [0., 0.],
            "GA_off": [0., b[1]], "GV_off": [b[0], 0.],
            "both_full": [1., 1.], "GA_full": [1., b[1]], "GV_full": [b[0], 1.],
            "B_global": b, "C_mean": cmean, "C_row_coeff": c[indices]}


def write_csv(path, rows):
    require(bool(rows), "Cannot export empty table")
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def replay_arm(ctx, model, arm, device, batch_size, tolerance=1e-6):
    ref = ctx["references"][arm]
    loader = DataLoader(ctx["store"].dataset("valid"), batch_size=batch_size,
                        shuffle=False, num_workers=0, collate_fn=ctx["dataio"].collate_batch)
    records, pred, alphas, ids, ys = [], [], [], [], []
    for batch in loader:
        features = move_features(batch, device)
        evidence = model.form_evidence(features)
        out = model.read_evidence(evidence)
        p = out["prediction"].float().cpu().numpy()
        require(np.isfinite(p).all(), "Native replay nonfinite: " + arm)
        records.append((minimal_evidence(evidence), batch["indices"].numpy().copy(),
                        list(batch["ids"]), batch["y"].numpy().reshape(-1).astype(np.float64)))
        ids.extend(batch["ids"])
        ys.extend(batch["y"].numpy().reshape(-1).tolist())
        pred.extend(p.tolist())
        alphas.extend(out["alpha"].float().cpu().numpy().tolist())
    pred, ys, alphas = np.asarray(pred, np.float64), np.asarray(ys, np.float64), np.asarray(alphas, np.float64)
    require(ids == ref["ids"] and np.array_equal(ys, ref["y"]), "Native replay ID/label mismatch")
    gap = float(np.max(np.abs(pred - ref["prediction"])))
    agap = float(np.max(np.abs(alphas - ref["alpha"])))
    require(gap <= tolerance and agap <= tolerance, "Native replay differs: " + arm +
            "; prediction_gap=" + str(gap) + "; alpha_gap=" + str(agap))
    qa = {"status": "passed", "N": len(pred), "max_abs_prediction_gap": gap,
          "max_abs_alpha_gap": agap, "tolerance": tolerance, "metrics": metrics(ys, pred), "accepted_CSV_metrics": ref["metrics"],
          "checkpoint_SHA256": LOCKED_CHECKPOINTS[arm], "local_or_cloud_actual_replay": True,
          "feature_keys": list(FEATURE_KEYS), "labels_passed_to_model": False}
    return records, qa


@torch.no_grad()
def evaluate_interventions(ctx, model, arm, cached, device):
    rows = []
    ref = ctx["references"][arm]
    for saved, indices, ids, y in cached:
        evidence = minimal_evidence(saved, device)
        native = model.read_evidence(evidence)["prediction"].float().cpu().numpy()
        settings = []
        for name, a in policy_values(ctx, evidence["alpha"], indices).items():
            # Single-source policies retain this receiver's native OTHER gate.
            if name in ("GA_off", "GA_full", "GV_off", "GV_full"):
                a = evidence["alpha"].clone()
                a[:, 0 if name.startswith("GA") else 1] = 0. if name.endswith("off") else 1.
            e = evidence if a is None else force_formed_alpha(model, evidence, a)
            settings.append((name, e, None))
        if arm == "tuned_global":
            for name, removed in REMOVALS.items():
                keep = evidence["present"].clone()
                keep[:, list(removed)] = False
                settings.append((name, evidence, keep))
        for name, e, keep in settings:
            out = model.read_evidence(e, keep=keep)
            p = out["prediction"].float().cpu().numpy()
            a = out["alpha"].float().cpu().numpy()
            masks = out["keep"].cpu().numpy()
            require(np.isfinite(p).all(), "Intervention nonfinite: " + arm + "/" + name)
            for i, sample_id in enumerate(ids):
                ne, ee = abs(float(native[i]) - y[i]), abs(float(p[i]) - y[i])
                rows.append({"arm": arm, "policy": name, "row": int(indices[i]), "id": sample_id,
                    "y": float(y[i]), "native_prediction": float(native[i]), "prediction": float(p[i]),
                    "delta_score": float(p[i] - native[i]), "native_absolute_error": ne,
                    "absolute_error": ee, "delta_absolute_error": ee - ne,
                    "alpha_GA": float(a[i, 0]), "alpha_GV": float(a[i, 1]),
                    "formed_unit_mask": "".join("1" if x else "0" for x in masks[i]),
                    "scope": "whole_descriptor_amplitude" if name in POLICIES else "post_formation_binary_mask",
                    "labels_used_for_action_selection": False, "TEST_used": False})
    summary = []
    names = list(POLICIES) + (list(REMOVALS) if arm == "tuned_global" else [])
    for name in names:
        block = sorted((r for r in rows if r["policy"] == name), key=lambda r: r["row"])
        require(len(block) == len(ref["ids"]) and [r["id"] for r in block] == ref["ids"], "Policy coverage differs")
        met = metrics([r["y"] for r in block], [r["prediction"] for r in block])
        delta = np.array([r["delta_absolute_error"] for r in block])
        score = np.array([r["delta_score"] for r in block])
        alpha = np.array([[r["alpha_GA"], r["alpha_GV"]] for r in block])
        summary.append(dict(arm=arm, policy=name, **met,
            alpha_GA_mean=float(alpha[:, 0].mean()), alpha_GA_SD=float(alpha[:, 0].std()),
            alpha_GV_mean=float(alpha[:, 1].mean()), alpha_GV_SD=float(alpha[:, 1].std()),
            delta_MAE_vs_native=float(delta.mean()), mean_abs_delta_score=float(abs(score).mean()),
            error_improved_N=int((delta < -1e-8).sum()), error_worsened_N=int((delta > 1e-8).sum()),
            error_near_zero_N=int((abs(delta) <= 1e-8).sum()),
            total_error_gain=float(-delta[delta < 0].sum()), total_error_cost=float(delta[delta > 0].sum()),
            TEST_used=False))
    return rows, summary


def interaction_rows(rows):
    table = {}
    for r in rows:
        if r["arm"] == "tuned_global":
            table.setdefault(r["id"], {})[r["policy"]] = r
    output = []
    for sample_id, d in table.items():
        for source, single, desc, joint in (("A", "raw_A_off", "GA_off", "raw_A_and_GA_off"),
                                            ("V", "raw_V_off", "GV_off", "raw_V_and_GV_off")):
            n = d["native"]
            output.append({"id": sample_id, "source": source, "y": n["y"],
                "native_prediction": n["prediction"], "source_off_prediction": d[single]["prediction"],
                "descriptor_off_prediction": d[desc]["prediction"], "joint_off_prediction": d[joint]["prediction"],
                "score_nonadditivity": d[joint]["prediction"] - d[single]["prediction"] - d[desc]["prediction"] + n["prediction"],
                "absolute_error_nonadditivity": d[joint]["absolute_error"] - d[single]["absolute_error"] - d[desc]["absolute_error"] + n["absolute_error"],
                "definition": "joint_off - source_off - descriptor_off + native",
                "scope": "model_behavior_after_fixed_evidence_formation_not_semantic_truth"})
    return output


def run_formal(a):
    started = time.perf_counter()
    require(a.batch_size > 0 and a.cpu_threads > 0, "Positive batch/threads required")
    require(not str(a.device).startswith("cuda") or torch.cuda.is_available(), "Requested CUDA unavailable")
    torch.set_num_threads(a.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ctx = load_locked_context(a.base_root)
    all_rows, all_summary, replay_qa = [], [], {}
    for arm in ARMS:
        model = load_locked_model(ctx, arm, a.device)
        cached, qa = replay_arm(ctx, model, arm, a.device, a.batch_size)
        replay_qa[arm] = qa
        print(json.dumps({"event": "full647_native_replay_passed", "arm": arm, **qa}), flush=True)
        rows, summary = evaluate_interventions(ctx, model, arm, cached, a.device)
        all_rows.extend(rows)
        all_summary.extend(summary)
        del model, cached
        if str(a.device).startswith("cuda"):
            torch.cuda.empty_cache()
    out = Path(a.out)
    write_csv(out / "policy_predictions_VALID.csv", all_rows)
    write_csv(out / "policy_comparison_VALID.csv", all_summary)
    write_csv(out / "source_descriptor_nonadditivity_VALID.csv", interaction_rows(all_rows))
    write_json(out / "NATIVE_REPLAY_QA.json", replay_qa)
    result = {"status": "completed", "scope": "fixed pretrained B/C post-training inference diagnosis; exploratory VALID",
        "N_each_policy": 647, "B_policy_labels": 15, "C_policy_labels": 10,
        "base_root": str(ctx["base_root"]), "accepted_runs": str(ctx["runs_directory"]),
        "root_FINAL_STATUS_SHA256": ctx["final_SHA256"], "checkpoint_pins": LOCKED_CHECKPOINTS, "script_SHA256": sha256(__file__),
        "native_replay_all647_passed": True, "training_performed": False, "TEST_used": False,
        "oracle_policy_selection": False, "C_coefficients_on_B": "fixed transplanted intervention, not C-model performance or deployable B-only policy",
        "interpretation_boundary": "gates whole GA/GV descriptions; no verified semantic truth or isolated interpretation component",
        "causal_boundary": "within-model intervention effects, not proof that saturation caused between-model performance difference",
        "SCD_CCE_boundary": "new gate policies require new traces/certificates; old certificates are not inherited",
        "seconds": time.perf_counter() - started,
        "files_SHA256": {p.name: sha256(p) for p in out.glob("*") if p.is_file() and p.name != "AUDIT_COMPLETE.json"}}
    write_json(out / "AUDIT_COMPLETE.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def mechanism_qa(a):
    """Real cached rows, random tiny encoder, zero optimizer steps."""
    from transformers import BertConfig, BertModel
    require(a.qa_cache_dir, "--mechanism-qa requires --qa-cache-dir with EXISTING registered cache")
    base = Path(a.base_root).resolve()
    require(sha256(base / "code/model.py") == LOCKED_MODEL, "QA model source differs")
    require(sha256(base / "code/dataio.py") == LOCKED_DATAIO, "QA data source differs")
    module = load_module(base / "code/model.py", "qa_chinese_frontend_model")
    dataio = load_module(base / "code/dataio.py", "qa_chinese_frontend_dataio")
    cache = Path(a.qa_cache_dir)
    require((cache / "manifest.json").is_file(), "QA requires explicit existing cache leaf")
    store = dataio.PreparedData(cache)
    ds = store.dataset("valid")
    batch = dataio.collate_batch([ds[0], ds[1]])
    torch.set_num_threads(a.cpu_threads)
    torch.manual_seed(2026)
    tiny = BertModel(BertConfig(vocab_size=21128, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, intermediate_size=64, max_position_embeddings=512))
    model = module.SourceContextGSCE(bert=tiny, bert_trainable="last4", fusion="global")
    model.eval()
    features = move_features(batch, "cpu")
    values = ([0., 0.], [1., 1.], [.51274955, .50601882], [.98791117, .9935714],
              np.array([[.94, .99], [.99, .96]], np.float32))
    gaps = []
    with torch.no_grad():
        evidence = model.form_evidence(features)
        saved = minimal_evidence(evidence)
        for value in values:
            forced = force_formed_alpha(model, evidence, value)
            explicit = model(features, force_alpha=value)["prediction"]
            gap = float((model.read_evidence(forced)["prediction"] - explicit).abs().max())
            require(gap <= 1e-6, "Cached-evidence alpha differs from public force_alpha")
            gaps.append(gap)
        require(torch.equal(saved["vectors"], evidence["vectors"]), "Interventions mutated native evidence")
        keep = evidence["present"].clone()
        keep[:, [2, 3, 6]] = False
        direct = model.read_evidence(evidence, keep)["prediction"]
        forward = model(features, keep=keep)["prediction"]
        require(float((direct-forward).abs().max()) <= 1e-6, "Post-formation mask mismatch")
    # Execute the entire intervention-table path on these TWO real rows.
    # Synthetic policy constants below test code mechanics, never B/C performance.
    with torch.no_grad():
        native_prediction = model.read_evidence(evidence)["prediction"].numpy()
    ids = list(batch["ids"])
    qa_b = evidence["alpha"].detach().numpy()
    qa_c = np.array([[.94, .99], [.99, .96]], dtype=np.float32)
    qa_refs = {"tuned_global": {"ids": ids, "alpha": qa_b, "prediction": native_prediction},
               "tuned_attention": {"ids": ids, "alpha": qa_c, "prediction": native_prediction}}
    cached = [(minimal_evidence(evidence), np.array([0, 1]), ids,
               batch["y"].numpy().reshape(-1).astype(np.float64))]
    qr, qs = evaluate_interventions({"references": qa_refs}, model, "tuned_global", cached, "cpu")
    require(len(qr) == 30 and len(qs) == 15 and all(r["N"] == 2 for r in qs), "Two-row matrix coverage failed")
    qi = interaction_rows(qr)
    require(len(qi) == 4, "Two-row interaction export failed")
    for sample_id in ids:
        d = {r["policy"]: r for r in qr if r["id"] == sample_id}
        require(abs(d["native"]["prediction"] - d["B_global"]["prediction"]) <= 1e-6,
                "Duplicate baseline labels disagree")
    # Actual gradient path through fixed alpha and head, with no optimization.
    model.zero_grad(set_to_none=True)
    loss = model(features, force_alpha=[.4, .8])["prediction"].square().mean()
    loss.backward()
    require(model.blackbox[0].weight.grad is not None and torch.isfinite(model.blackbox[0].weight.grad).all(), "Head gradient QA failed")
    require(model.description_project[0][1].weight.grad is not None and
            float(model.description_project[0][1].weight.grad.abs().sum()) > 0, "Descriptor gradient missing")
    result = {"status": "passed", "scope": "real VALID input rows + RANDOM tiny BERT mechanism QA, not research prediction results",
        "real_rows": [0, 1], "N": 2, "tiny_BERT_injected": True, "pretrained_B_C_loaded": False,
        "public_force_alpha_vs_cached_evidence_maxgaps": gaps, "original_evidence_not_mutated": True,
        "public_mask_path_matches_cached_evidence": True, "finite_real_gradient_path": True,
        "two_real_row_policy_table": {"policy_labels": 15, "rows": 30, "interaction_rows": 4,
            "policy_coefficients": "explicit synthetic QA values; not restored B/C coefficients"},
        "optimizer_steps": 0, "TEST_used": False, "labels_passed_to_model": False,
        "model_source_SHA256": sha256(base / "code/model.py"), "dataio_source_SHA256": sha256(base / "code/dataio.py"),
        "cache_manifest_SHA256": sha256(cache / "manifest.json"), "script_SHA256": sha256(__file__)}
    write_json(Path(a.out) / "MECHANISM_QA.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-root", default="/root/DA_GSCE_ChineseFrontend_20261209")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--cpu-threads", type=int, default=2)
    p.add_argument("--mechanism-qa", action="store_true")
    p.add_argument("--qa-cache-dir")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        if args.mechanism_qa:
            mechanism_qa(args)
        else:
            require(not (out / "AUDIT_COMPLETE.json").exists(), "Preserve completed audit; choose a fresh --out")
            run_formal(args)
    except Exception as e:
        marker = {"status": "blocked" if isinstance(e, (AuditBlocked, FileNotFoundError)) else "failed",
                  "error": type(e).__name__ + ": " + str(e), "training_performed": False,
                  "TEST_used": False, "actual_B_C_replay_not_claimed": True}
        write_json(out / "AUDIT_FAILURE.json", marker)
        print(json.dumps(marker, ensure_ascii=False), flush=True)
        raise