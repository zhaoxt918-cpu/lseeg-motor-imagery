"""Fixed six-variant EEG-only input ablation; Run3 is scored after CV freezes.

All main variants share TimePool and 2482 parameters: the block2 pooling slot
uses ordinary avg_pool2d(8) for 312 positions and adaptive averaging to 39 for
437 positions, BEFORE the original dropout. Native EEGNet(1750), 2962 parameters,
is used only for the additional B_V1 capacity control. Existing V0 checkpoints
are reused only after exact input/fold/budget provenance verification.
"""

import argparse
import contextlib
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from benchmark_training import ReplaySampler, state_fingerprint
from data_utils import load_run, extract_trials
from diagnose_training import cv_folds, epoch_orders, seed_run
from evaluate import ROOT, _prepare_runtime, _save_json
from model import EEGNet
from preprocess_v2 import VARIANTS, extract_cue_windows, preprocess_variant
from run_cross_run_validation import markdown_table
from run_evaluation import Transcript
from test_load_all_subjects import discover_subjects
from test_model import require_finite, train_one_epoch


OUTPUT = ROOT / "reports" / "dl_input_ablation"
EPOCHS = 100
POOL_VERSION = "TimePool_before_dropout_avg8_if312_adaptive39_if437_v1"


class TimePool(nn.Module):
    """Parameter-free pooling in the original block2.pool position."""
    def __init__(self, kernel=8, target=39):
        super().__init__()
        self.kernel, self.target = kernel, target

    def forward(self, X):
        if X.shape[-1] == 312:
            return F.avg_pool2d(X, (1, self.kernel))
        if X.shape[-1] == 437:
            return F.adaptive_avg_pool2d(X, (1, self.target))
        raise ValueError("TimePool expects 312 (1250 raw samples) or 437 (1750 raw samples) time positions.")


class FixedHeadWindowEEGNet(EEGNet):
    """Original parameter tensors and dropout order; only the pooling slot adapts."""
    def __init__(self):
        super().__init__()
        self.block2.pool = TimePool(kernel=8, target=39)

    def forward(self, X):
        if X.ndim != 4 or tuple(X.shape[1:3]) != (1, 8) or X.shape[-1] not in (1250, 1750):
            raise ValueError("Expected (batch,1,8,1250 or 1750).")
        features = self.block2(self.block1(X))
        return self.classifier(features.flatten(1))


def create_model(points, long_model):
    model = FixedHeadWindowEEGNet() if long_model == "fixed_head" else EEGNet(time_points=points)
    expected = (864, 2962) if long_model == "native" and points == 1750 else (624, 2482)
    actual = model.classifier.in_features, sum(value.numel() for value in model.parameters())
    if actual != expected:
        raise AssertionError(f"Classifier/parameter invariant failed: {actual} != {expected}")
    return model


def array_hash(X):
    return hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()


def dataset(X, y):
    if X.ndim != 3 or X.shape[1] != 8 or X.shape[-1] not in (1250, 1750) or len(y) != len(X):
        raise ValueError("Invalid EEG/label shape.")
    if X.dtype != np.float32 or not np.isfinite(X).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Finite float32 EEG and both classes are required.")
    return TensorDataset(torch.from_numpy(X).unsqueeze(1), torch.from_numpy(y))


@torch.inference_mode()
def score(model, data):
    model.eval()
    truth, predictions, probabilities = [], [], []
    for X, y in DataLoader(data, batch_size=16, shuffle=False, num_workers=0, pin_memory=True):
        logits = model(X.to("cuda", non_blocking=True))
        require_finite((logits,), "input ablation evaluation")
        truth.extend(y.tolist())
        predictions.extend(logits.argmax(1).cpu().tolist())
        probabilities.extend(logits.softmax(1)[:, 1].cpu().tolist())
    return {"accuracy": float(accuracy_score(truth, predictions)),
            "ba": float(balanced_accuracy_score(truth, predictions)), "truth": truth,
            "predictions": predictions, "p_move": probabilities}


def load_training(subject):
    short, long, labels, provenance = [], [], [], []
    for run in (1, 2):
        path = ROOT / "Training set" / f"{subject}-{run:03d}_eeg.csv"
        if not path.exists() and run == 2:
            print(f"Warning: {subject} missing Run2; use existing Run1 only.", flush=True)
            continue
        df, channels = load_run(path)
        X, y, _ = extract_trials(df, channels)
        XL, yl, positions = extract_cue_windows(df, channels, 2.)
        if not np.array_equal(XL[..., 500:], X) or not np.array_equal(y, yl):
            raise AssertionError("Short/long windows do not share exactly the same cue trials.")
        short.append(X)
        long.append(XL)
        labels.append(y)
        provenance.append({"run": run, "raw_trials_sha256": array_hash(X), "labels_sha256": array_hash(y),
                           "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "window_rows": positions})
    return np.concatenate(short), np.concatenate(long), np.concatenate(labels), provenance


def train_case(subject, variant, tag, X, y, validation, long_model):
    seed_run(42)
    model = create_model(X.shape[-1], long_model).to("cuda")
    initial_hash = state_fingerprint(model.state_dict())
    orders = epoch_orders(len(y), EPOCHS, seed=42)
    sampler = ReplaySampler(orders)
    loader = DataLoader(dataset(X, y), batch_size=16, sampler=sampler, num_workers=0, pin_memory=True)
    validation_dataset = dataset(*validation) if validation is not None else None
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    seed_run(42)
    torch.cuda.synchronize()
    started = time.perf_counter()
    history = []
    for epoch in range(1, EPOCHS + 1):
        sampler.epoch = epoch - 1
        loss = train_one_epoch(model, loader, optimizer, torch.device("cuda:0"))
        if not np.isfinite(loss):
            raise FloatingPointError(f"{subject} {variant} {tag} epoch{epoch}: nonfinite loss.")
        record = {"epoch": epoch, "train_loss": loss}
        if validation_dataset is not None:
            metrics = score(model, validation_dataset)
            record.update(val_accuracy=metrics["accuracy"], val_ba=metrics["ba"])
        history.append(record)
        if epoch % 20 == 0:
            print(f"{subject} {variant} {tag} epoch {epoch}/100: loss={loss:.8f} "
                  + (f"val_acc={record['val_accuracy']:.6f}" if validation_dataset is not None else "Run3 not accessed")
                  + "; finite=True", flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    path = OUTPUT / "checkpoints" / f"{subject}_{variant}_{tag}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {"last_state": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
             "subject": subject, "variant": variant, "tag": tag, "epochs": 100, "seed": 42,
             "points": X.shape[-1], "long_model": long_model,
             "model_config": {name: getattr(model, name) for name in
                              ("time_points", "num_classes", "F1", "D", "F2", "kernel_length", "dropout")}}
    torch.save(saved, path)
    result = {"checkpoint": str(path.relative_to(OUTPUT)), "epochs": 100, "seed": 42,
              "initial_state_sha256": initial_hash, "train_n": len(y), "history": history,
              "parameter_count": sum(value.numel() for value in model.parameters()),
              "head_features": model.classifier.in_features, "pool_version": POOL_VERSION if long_model == "fixed_head" else "original_avg8",
              "seconds": elapsed, "all_losses_finite": True, "reused": False}
    if validation_dataset is not None:
        result["final_metrics"] = metrics
    del model, optimizer, loader
    gc.collect()
    torch.cuda.empty_cache()
    return result


def load_model(result, points, policy):
    model = create_model(points, policy).to("cuda")
    saved = torch.load(OUTPUT / result["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(saved["last_state"], strict=True)
    return model.eval()


def reuse_v0(subject, tag, old, X_val=None, y_val=None):
    source = ROOT / "reports" / "filter_band_experiment" / "A" / old["checkpoint"]
    destination = OUTPUT / "checkpoints" / f"{subject}_V0_{tag}.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    if not destination.exists():
        shutil.copyfile(source, destination)
    if hashlib.sha256(source.read_bytes()).digest() != hashlib.sha256(destination.read_bytes()).digest():
        raise AssertionError("V0 checkpoint copy differs from source.")
    losses = [row["train_loss"] for row in old["history"]]
    if len(losses) != 100 or old["seed"] != 42 or not np.isfinite(losses).all():
        raise AssertionError("Invalid cached baseline budget/seed/loss.")
    result = {"checkpoint": str(destination.relative_to(OUTPUT)), "epochs": 100, "seed": 42,
              "history": old["history"], "train_n": old["train_n"], "parameter_count": 2482,
              "seconds": 0., "all_losses_finite": True, "reused": True,
              "initial_state_sha256": old["initial_state_sha256"]}
    if X_val is not None:
        model = load_model(result, 1250, "fixed_head")
        result["final_metrics"] = score(model, dataset(X_val, y_val))
        if result["final_metrics"]["ba"] != old["final_val_ba"]:
            raise AssertionError("Reused V0 final BA differs from historical result.")
        del model
    return result


def run_cv_and_source(subject, variant, X, y, provenance, policy, *, resume):
    entry_path = OUTPUT / "runs" / f"{subject}_{variant}.json"
    entry_path.parent.mkdir(parents=True, exist_ok=True)
    input_variant = "V1" if variant == "B_V1" else variant
    fingerprint = {"X": array_hash(X), "y": array_hash(y), "long_model": "short" if variant == "V0" else policy,
                   "variant": asdict(VARIANTS[input_variant]), "epochs": 100, "seed": 42}
    if variant != "V0":
        fingerprint["pool_version"] = POOL_VERSION if policy == "fixed_head" else "original_avg8"
    entry = {"subject": subject, "variant": variant, "fingerprint": fingerprint, "folds": [], "source": None}
    if resume and entry_path.exists():
        entry = json.loads(entry_path.read_text(encoding="utf-8"))
        if entry["fingerprint"] != fingerprint:
            raise RuntimeError("Cached input/protocol mismatch.")
    baseline = None
    if variant == "V0":
        baseline = json.loads((ROOT / "reports" / "filter_band_experiment" / "A" / f"{subject}.json").read_text(encoding="utf-8"))
        if array_hash(X) != baseline["processed_array_sha256"][0] or array_hash(y) != baseline["processed_array_sha256"][1]:
            raise AssertionError("V0 inputs differ from existing A checkpoints.")
        for current, old in zip(provenance, baseline["raw_provenance"]):
            if any(current[key] != old[key] for key in ("run", "raw_trials_sha256", "labels_sha256", "csv_sha256")):
                raise AssertionError("V0 raw-run provenance differs.")
    for fold, (train, heldout) in enumerate(cv_folds(len(y)), 1):
        if len(entry["folds"]) >= fold:
            continue
        if baseline is not None:
            old = baseline["cv_runs"][fold - 1]
            if train.tolist() != old["train_indices"] or heldout.tolist() != old["val_indices"]:
                raise AssertionError("Cached CV indices differ.")
            result = reuse_v0(subject, f"cv{fold}", old, X[heldout], y[heldout])
        else:
            result = train_case(subject, variant, f"cv{fold}", X[train], y[train], (X[heldout], y[heldout]), policy)
        result.update(train_indices=train.tolist(), val_indices=heldout.tolist())
        entry["folds"].append(result)
        _save_json(entry_path, entry)
    if entry["source"] is None:
        if baseline is not None:
            old = next(run for run in baseline["run3_runs"] if run["seed"] == 42)
            entry["source"] = reuse_v0(subject, "source", old)
        else:
            entry["source"] = train_case(subject, variant, "source", X, y, None, policy)
        _save_json(entry_path, entry)
    entry["cv_accuracy"] = float(np.mean([fold["final_metrics"]["accuracy"] for fold in entry["folds"]]))
    entry["pool_version"] = POOL_VERSION if policy == "fixed_head" else "original_avg8"
    entry["complete"] = True
    _save_json(entry_path, entry)
    print(f"CV DONE {subject} {variant}: cv_accuracy={entry['cv_accuracy']:.8f}, source trained on all {len(y)} trials", flush=True)
    return entry


def verify_timepool_control():
    """Mandatory 100-epoch proof before main long-window training is allowed."""
    short, _, y, _ = load_training("S001")
    X = preprocess_variant(short, "V0")
    train, val = cv_folds(len(y))[0]
    old = json.loads((ROOT / "reports/filter_band_experiment/A/S001.json").read_text(encoding="utf-8"))["cv_runs"][0]
    result = train_case("S001", "V0", "timepool_control", X[train], y[train], (X[val], y[val]), "fixed_head")
    actual = torch.load(OUTPUT / result["checkpoint"], map_location="cpu", weights_only=True)["last_state"]
    reference = torch.load(ROOT / "reports/filter_band_experiment/A" / old["checkpoint"], map_location="cpu", weights_only=True)["last_state"]
    checks = {"pool_version": POOL_VERSION, "epochs": 100, "seed": 42,
              "parameter_count": result["parameter_count"], "head_features": result["head_features"],
              "loss_curve_bitwise_equal": bool(np.array_equal([h["train_loss"] for h in result["history"]],
                                                               [h["train_loss"] for h in old["history"]])),
              "final_state_bitwise_equal": all(torch.equal(actual[key], reference[key]) for key in actual),
              "seconds": result["seconds"]}
    _save_json(OUTPUT / "timepool_control_verification.json", checks)
    print("TIMEPOOL CONTROL:", checks, flush=True)
    if not checks["loss_curve_bitwise_equal"] or not checks["final_state_bitwise_equal"]:
        raise AssertionError("New 1250-point path does not reproduce the baseline bitwise.")


def finalize(entries, policy):
    main_entries = [e for e in entries if e["variant"] in VARIANTS]
    capacity_entries = [e for e in entries if e["variant"] == "B_V1"]
    cv = pd.DataFrame([{"subject": e["subject"], "variant": e["variant"], "cv_accuracy": e["cv_accuracy"]} for e in main_entries])
    summaries = cv.groupby("variant")["cv_accuracy"].agg(["median", "mean", "min", "max"])
    best = summaries["mean"].idxmax()
    _save_json(OUTPUT / "cv_selection_frozen_before_run3.json", {"selection_metric": "mean_subject_cv_accuracy",
              "best_variant": best, "cv_summary": summaries.reset_index().to_dict("records"), "Run3_accessed": False})
    print("CV SELECTION FROZEN BEFORE RUN3\n" + summaries.to_string(), flush=True)
    rows = []
    by_key = {(e["subject"], e["variant"]): e for e in entries}
    for subject in sorted(cv["subject"].unique()):
        df, channels = load_run(ROOT / "Training set" / f"{subject}-003_eeg.csv")
        raw_short, y, _ = extract_trials(df, channels)
        raw_long, yl, _ = extract_cue_windows(df, channels, 2.)
        if not np.array_equal(y, yl) or not np.array_equal(raw_long[..., 500:], raw_short):
            raise AssertionError("Run3 window alignment differs.")
        for variant in [*VARIANTS, "B_V1"]:
            entry = by_key[(subject, variant)]
            X = preprocess_variant(raw_short if variant == "V0" else raw_long, "V1" if variant == "B_V1" else variant)
            model = load_model(entry["source"], X.shape[-1], "native" if variant == "B_V1" else policy)
            metrics = score(model, dataset(X, y))
            rows.append({"subject": subject, "variant": variant, "train_n": entry["source"]["train_n"],
                         "n_times": X.shape[-1], "parameter_count": entry["source"]["parameter_count"],
                         "head_features": model.classifier.in_features,
                         "cv_accuracy": entry["cv_accuracy"], "run3_accuracy": metrics["accuracy"], "run3_ba": metrics["ba"]})
            entry["run3_final_metrics"] = metrics
            _save_json(OUTPUT / "runs" / f"{subject}_{variant}.json", entry)
            del model
    frame = pd.DataFrame(rows)
    capacity = frame.loc[frame["variant"].eq("B_V1")].copy()
    frame = frame.loc[frame["variant"].isin(VARIANTS)].copy()
    if len(frame) != 102 or not frame["parameter_count"].eq(2482).all() or not frame["head_features"].eq(624).all():
        raise AssertionError("Main experiment must have 102 rows with head624/params2482.")
    if len(capacity) != 17 or not capacity["parameter_count"].eq(2962).all() or not capacity["head_features"].eq(864).all():
        raise AssertionError("B_V1 must have 17 rows with head864/params2962.")
    baseline = frame.loc[frame["variant"].eq("V0")].set_index("subject")
    frame["cv_delta_vs_v0"] = [row.cv_accuracy - baseline.loc[row.subject, "cv_accuracy"] for row in frame.itertuples()]
    frame["run3_delta_vs_v0"] = [row.run3_accuracy - baseline.loc[row.subject, "run3_accuracy"] for row in frame.itertuples()]
    frame.to_csv(OUTPUT / "ablation.csv", index=False, encoding="utf-8-sig")
    main_v1 = frame.loc[frame["variant"].eq("V1")].set_index("subject")
    capacity["cv_delta_vs_main_v1"] = [row.cv_accuracy - main_v1.loc[row.subject, "cv_accuracy"] for row in capacity.itertuples()]
    capacity["run3_delta_vs_main_v1"] = [row.run3_accuracy - main_v1.loc[row.subject, "run3_accuracy"] for row in capacity.itertuples()]
    capacity.to_csv(OUTPUT / "capacity_B.csv", index=False, encoding="utf-8-sig")
    steps = []
    for variant, previous, name in (("V1", "V0", "W窗口"), ("V2", "V1", "C参考"), ("V3", "V2", "N+D组合"),
                                    ("V4", "V3", "F滤波方向和阶数"), ("V5", "V4", "去掉Z")):
        pivot = frame.pivot(index="subject", columns="variant", values="cv_accuracy")
        delta = pivot[variant] - pivot[previous]
        steps.append({"环节": name, "配对CV平均变化": float(delta.mean()), "配对CV中位变化": float(delta.median()),
                      "改善被试数": int((delta > 1e-12).sum()), "下降被试数": int((delta < -1e-12).sum())})
    all_runs = [run for entry in entries for run in [*entry["folds"], entry["source"]]]
    main_runs = [run for entry in main_entries for run in [*entry["folds"], entry["source"]]]
    control = json.loads((OUTPUT / "timepool_control_verification.json").read_text(encoding="utf-8"))
    verification = {"subject_variants": len(frame), "cv_folds": sum(len(e["folds"]) for e in main_entries),
                    "source_models": len(main_entries), "epochs_per_model": 100,
                    "main_head_features": 624, "main_parameter_count": 2482,
                    "main_models": len(main_runs), "B_capacity_models": len(all_runs) - len(main_runs),
                    "B_head_features": 864, "B_parameter_count": 2962,
                    "reused_models": sum(run["reused"] for run in all_runs),
                    "new_models": sum(not run["reused"] for run in all_runs),
                    "finite_epoch_losses": sum(len(run["history"]) for run in all_runs),
                    "training_seconds": sum(run["seconds"] for run in all_runs),
                    "all_losses_finite": all(len(run["history"]) == 100 and np.isfinite([h["train_loss"] for h in run["history"]]).all()
                                             for run in all_runs), "long_model": policy, "timepool_control": control}
    if not verification["all_losses_finite"]:
        raise FloatingPointError("Some runs have incomplete/nonfinite epoch losses.")
    _save_json(OUTPUT / "verification.json", verification)
    highest = float(summaries[["mean", "median"]].to_numpy().max())
    strongest = max(steps, key=lambda row: row["配对CV平均变化"])
    lines = ["# EEGNet输入管线消融", "", f"最高17被试平均CV accuracy的变体为{best}：{summaries.loc[best,'mean']:.6f}。"
             f"最高CV中位数为{summaries['median'].max():.6f}；"
             f"{'至少一项达到' if highest >= .75 else '平均数与中位数均未达到'}0.75。", "",
             "窗口不是主因。" if highest <= .68 else "固定六组消融已完成；按CV报告输入环节的影响。", "",
             f"按相邻变体的逐被试配对平均CV变化，数值最大的环节为{strongest['环节']}，"
             f"变化{strongest['配对CV平均变化']:+.6f}。N与D合并测试，无法拆分二者独立贡献；"
             "F同时改变滤波方向和阶数，无法仅归因于相位。", "",
             f"V1−V0的逐被试配对CV平均变化为{steps[0]['配对CV平均变化']:+.6f}，"
             f"改善{steps[0]['改善被试数']}人、下降{steps[0]['下降被试数']}人。"
             f"CV中位数变化为{summaries.loc['V1','median']-summaries.loc['V0','median']:+.6f}。"
             "两种汇总指标的变化不一致，V1单独不能支持“准备期信息有效”的结论。"
             "V1改变的是准备期样本与窗口边界；长窗口也改变时间聚合方式，但分类头和参数量固定。"
             "即使V1提高CV，也不能仅凭本对照认定准备期携带独立类别信息；没有准备期单独输入或等长对照。", "",
             "## 固定模型与短窗一致性", "",
             "V0–V5全部使用同一个TimePool(kernel=8,target=39)结构，放在block2原pool槽位、dropout之前。"
             "T=1250时，block2卷积后的312个位置走原avg_pool2d(8)→39；"
             "T=1750时，437个位置直接走adaptive_avg_pool2d((1,39))，不是先池化成54再池化。"
             "分类头始终为624维，参数量始终2482。", "",
             "训练前在S001原第一折上用新结构跑满100 epoch，loss曲线与最终权重均与原始模型逐位一致。"
             "V0的既有100epoch checkpoint经输入哈希、分折和训练预算验证后复用，并用同构TimePool路径推理。", "",
             "固定训练：Adam 1e-3、batch16、100epoch、seed42、无早停、交叉熵、无权重衰减/类别权重/scheduler。"
             "CV为仅Run1+2的固定KFold(5,shuffle=True,random_state=42)，报告五折accuracy均值。"
             "各变体同一原始trial分折；所有最终源模型用本被试全部Run1+2训练；Run3只在CV选择冻结后评分。", "",
             "处理顺序W→C→N→D→带通→Z；N固定为50Hz Q30前向lfilter；"
             "V0–V3带通为4阶filtfilt，V4–V5为6阶sosfilt；每个EEG trial/通道的初始滤波状态为零。", "",
             "## CV分布", "", markdown_table(summaries.reset_index()), "", "## 相邻环节配对变化", "",
             "这些变化以已经加入前序步骤为条件，不是全因子设计中相互独立的主效应。", "",
             markdown_table(pd.DataFrame(steps)), "", "## 逐被试相对V0的CV差值", "",
             markdown_table(frame.pivot(index="subject", columns="variant", values="cv_delta_vs_v0").reset_index()), "",
             "## Run3记录（未参与选择）", "",
             markdown_table(frame.groupby("variant").agg(accuracy_median=("run3_accuracy", "median"),
                 accuracy_mean=("run3_accuracy", "mean"), BA_median=("run3_ba", "median"), BA_mean=("run3_ba", "mean")).reset_index()), "",
             "## 完整性", "", "```json", json.dumps(verification, ensure_ascii=False, indent=2), "```", "",
             "S006使用75条训练，S007使用50条，其余通常100条；不补造数据。所有输入仅含8通道EEG。", "",
             "training_seconds为各模型训练/验证计时之和，包含并行期间等待，不代表总墙钟时间；"
             "714个预算中复用102个既有V0模型，新训练612个模型。1250点一致性控制训练另计。", "",
             "## 附注B：仅V1的原始前向容量对照", "",
             "B组使用原始EEGNet(time_points=1750)，分类头864维、2962参数；17被试各跑一次seed42、"
             "五折CV和全量Run1+2源模型训练，均100epoch。B组不参与变体选择、贡献排名或0.68/0.75主结论。"
             "它同时改变最终时间聚合和分类头容量，不能把差异完全归于参数个数。", "",
             markdown_table(capacity[["subject", "cv_accuracy", "cv_delta_vs_main_v1", "run3_accuracy", "run3_delta_vs_main_v1"]]), "",
             f"B组CV accuracy median/mean={capacity['cv_accuracy'].median():.6f}/{capacity['cv_accuracy'].mean():.6f}。", "",
             "## 附录：不训练的测试先验诊断", "", (OUTPUT / "prior_diagnostic" / "conclusion.txt").read_text(encoding="utf-8").strip(), "",
             "本次实验采用接近50/50的先验结论；不设置class weight、不实施配额或阈值校正。以下结果只作记录。", "",
             "### 0b：现有A/B/C五种子预测（每被试15模型）", "",
             markdown_table(pd.read_csv(OUTPUT / "prior_diagnostic" / "test_subject_summary.csv")), "",
             "### 0c：Run3阈值对照（未用于选择）", "",
             markdown_table(pd.read_csv(OUTPUT / "prior_diagnostic" / "threshold_summary.csv")), "",
             "[官方Data描述](https://www.kaggle.com/competitions/low-cost-motor-imagery-decoding-for-rehab/data)。"
             "未找到独立sample_submission；完整50trial的均衡描述不等于每个40trial测试文件均为20/20。", "",
             "[逐被试结果](./ablation.csv) · [完整控制台](./console.log) · [先验诊断明细](./prior_diagnostic/test_subject_summary.csv)", ""]
    (OUTPUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("ABLATION COMPLETE\n" + summaries.to_string(), flush=True)
    print("INCREMENTAL CONTRIBUTIONS\n" + pd.DataFrame(steps).to_string(index=False), flush=True)
    print("VERIFICATION:", verification, flush=True)
    _save_json(OUTPUT / "complete.json", {"complete": True, "pool_version": POOL_VERSION,
               "main_rows": len(frame), "capacity_rows": len(capacity), "selection": best})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-model", choices=("fixed_head",), default="fixed_head")
    parser.add_argument("--v0-only", action="store_true", help="Reuse unchanged V0 checkpoints; no long-window decision or Run3 scoring")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "console.log").open("a", encoding="utf-8", buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout, handle)):
            _prepare_runtime()
            if args.verify_only:
                verify_timepool_control()
                return
            control_path = OUTPUT / "timepool_control_verification.json"
            control = json.loads(control_path.read_text(encoding="utf-8")) if control_path.exists() else {}
            if not args.v0_only and (control.get("pool_version") != POOL_VERSION or not control.get("loss_curve_bitwise_equal")
                                    or not control.get("final_state_bitwise_equal")):
                raise RuntimeError("Run --verify-only and pass the 100-epoch TimePool control before V1-V5.")
            if (OUTPUT / "complete.json").exists() and not args.subjects and not args.v0_only:
                print("Experiment already complete; no retraining or repeated Run3 scoring.", flush=True)
                return
            protected = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in ROOT.glob("*.py")
                         if path.name not in ("bench_dl_input.py", "preprocess_v2.py", "test_preprocess_v2.py", "diagnose_test_prior.py")}
            _save_json(OUTPUT / "configuration.json", {"long_model": args.long_model, "variants": {k: asdict(v) for k,v in VARIANTS.items()},
                       "epochs": 100, "seed": 42, "selection": "CV only; maximum mean subject accuracy", "protected_sha256": protected,
                       "main_head_features": 624, "main_parameter_count": 2482, "pool_version": POOL_VERSION,
                       "B_capacity_only": "V1 native1750, head864, params2962; excluded from main selection",
                       "class_weights": None, "quota_correction": False, "timepool_control": control})
            subjects = args.subjects or discover_subjects(ROOT / "Training set")
            entries = []
            for subject in subjects:
                short, long, y, provenance = load_training(subject)
                for variant in (("V0",) if args.v0_only else [*VARIANTS, "B_V1"]):
                    X = preprocess_variant(short if variant == "V0" else long, "V1" if variant == "B_V1" else variant)
                    print(f"INPUT {subject} {variant}: shape={X.shape}, min/max={X.min():.6f}/{X.max():.6f}, "
                          f"std={X.std():.6f}, finite=True; labels={np.bincount(y,minlength=2).tolist()}", flush=True)
                    entries.append(run_cv_and_source(subject, variant, X, y, provenance,
                                   "native" if variant == "B_V1" else args.long_model, resume=args.resume))
            if args.subjects or args.v0_only:
                print("Subset pilot complete; Run3 was not accessed.", flush=True)
                return
            if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in protected.items()):
                raise AssertionError("An existing source file changed.")
            finalize(entries, args.long_model)


if __name__ == "__main__":
    main()
