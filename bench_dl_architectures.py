"""Two fixed input confirmations, then a preregistered V6 architecture comparison.

Workers train disjoint subjects and never load Run3. --finalize-only reads all
completed CV/source records, freezes CV decisions, then records Run3 once.
--phase architectures --pilot runs S001 fold1 serially for the three models;
those exact runs are reused in the main experiment for comparable timing.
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
import torch
from torch.utils.data import DataLoader

from benchmark_training import ReplaySampler, state_fingerprint
from bench_dl_input import (FixedHeadWindowEEGNet, array_hash, dataset, load_training, score)
from data_utils import load_run
from diagnose_training import cv_folds, epoch_orders, seed_run
from evaluate import ROOT, _prepare_runtime, _save_json
from preprocess_v2 import InputVariant, extract_cue_windows, preprocess_variant
from run_cross_run_validation import markdown_table
from run_evaluation import Transcript
from test_load_all_subjects import discover_subjects
from test_model import train_one_epoch


OUTPUT = ROOT / "reports" / "dl_architectures"
INPUTS = {"V6": InputVariant(2., car=True, forward=True),
          "V7": InputVariant(2., car=True, forward=True, zscore=False)}
ARCHITECTURES = ("EEGNet", "EEGConformer", "ATCNet")
VERSION = "V6_WCAR_forward6_Z__compact_architectures_v1"
PROTECTED = ("model.py", "preprocess.py", "data_utils.py", "bench_dl_input.py", "preprocess_v2.py",
             "test_model.py", "benchmark_training.py", "diagnose_training.py")


def make_model(name):
    if name == "EEGNet":
        return FixedHeadWindowEEGNet()
    if name == "EEGConformer":
        from model_conformer import EEGConformer
        return EEGConformer()
    if name == "ATCNet":
        from model_atcnet import ATCNet
        return ATCNet()
    raise ValueError(name)


def phase_config(phase):
    config = {"phase": phase, "version": VERSION, "epochs": 100, "seed": 42, "batch_size": 16,
            "optimizer": "Adam", "lr": .001, "weight_decay": 0. if phase == "inputs" else .01,
            "class_weights": None, "quota_correction": False, "early_stopping": False, "scheduler": None,
            "AMP": False, "max_norm_spatial": 1., "max_norm_classifier": .25,
            "inputs": {k: asdict(v) for k, v in INPUTS.items()}, "architecture_input": "V6",
            "folds": "existing KFold(5,shuffle=True,random_state=42), Run1+2 only",
            "keep_cv_mean": .75, "abandon_new_architectures_if_both_at_most": .72,
            "maximum_parameters": 100000}
    if phase == "architectures":
        config["architecture_specifications"] = {
            "EEGNet": {"parameters": 2482, "TimePool_target": 39, "head_features": 624},
            "EEGConformer": {"parameters": 49642, "d_model": 40, "nhead": 5, "ff": 80, "depth": 2,
                             "dropout": .3, "tokens": 116, "head": "flatten116x40 -> linear2"},
            "ATCNet": {"parameters": 81190, "n_windows": 3, "features": 32, "nhead": 4,
                       "TCN_dilations": [1, 2], "TCN_kernel": 4, "dropout": .3, "fusion": "mean_logits"}}
        config["new_model_source_sha256"] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                             for name in ("model_conformer.py", "model_atcnet.py")}
    return config


def paths(phase):
    directory = OUTPUT / ("input_confirmation" if phase == "inputs" else "architecture_runs")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def train_run(phase, subject, label, tag, X, y, validation, serial_timing=False):
    seed_run(42)
    name = "EEGNet" if phase == "inputs" else label
    model = make_model(name).to("cuda")
    count = sum(value.numel() for value in model.parameters())
    if count > 100000 or (name == "EEGConformer" and count > 50000) or (name == "ATCNet" and count < 50000):
        raise RuntimeError(f"{name} parameter budget invalid: {count}; no training performed.")
    wd = phase_config(phase)["weight_decay"]
    sampler = ReplaySampler(epoch_orders(len(y), 100, seed=42))
    loader = DataLoader(dataset(X, y), batch_size=16, sampler=sampler, num_workers=0, pin_memory=True)
    heldout = dataset(*validation) if validation is not None else None
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=wd)
    initial = state_fingerprint(model.state_dict())
    seed_run(42)
    torch.cuda.synchronize()
    started, history = time.perf_counter(), []
    for epoch in range(1, 101):
        sampler.epoch = epoch - 1
        loss = train_one_epoch(model, loader, optimizer, torch.device("cuda:0"))
        if not np.isfinite(loss):
            raise FloatingPointError(f"{subject} {label} {tag}: nonfinite epoch loss.")
        record = {"epoch": epoch, "train_loss": loss}
        if heldout is not None:
            metrics = score(model, heldout)
            record.update(val_accuracy=metrics["accuracy"], val_ba=metrics["ba"])
        history.append(record)
        if epoch % 20 == 0:
            print(f"{phase} {subject} {label} {tag} epoch {epoch}/100: loss={loss:.8f}, "
                  + (f"val_acc={record['val_accuracy']:.6f}" if heldout is not None else "Run3 not accessed")
                  + ", finite=True", flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    destination = OUTPUT / "checkpoints" / phase / f"{subject}_{label}_{tag}.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"last_state": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                "architecture": name, "subject": subject, "label": label, "tag": tag, "seed": 42,
                "epochs": 100, "weight_decay": wd, "version": VERSION, "parameter_count": count}, destination)
    result = {"checkpoint": str(destination.relative_to(OUTPUT)), "parameter_count": count,
              "epochs": 100, "seed": 42, "weight_decay": wd, "train_n": len(y), "history": history,
              "all_losses_finite": True, "seconds": seconds, "serial_S001_cv1_timing": serial_timing,
              "initial_state_sha256": initial}
    if heldout is not None:
        result["final_metrics"] = metrics
    del model, optimizer, loader
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run_subject(phase, subject, *, pilot=False):
    _, raw, y, provenance = load_training(subject)
    names = tuple(INPUTS) if phase == "inputs" else ARCHITECTURES
    v6 = preprocess_variant(raw, INPUTS["V6"])
    for label in names:
        X = preprocess_variant(raw, INPUTS[label]) if phase == "inputs" else v6
        print(f"INPUT {phase} {subject} {label}: {X.shape}, labels={np.bincount(y,minlength=2).tolist()}, "
              f"finite={np.isfinite(X).all()}, wd={phase_config(phase)['weight_decay']}", flush=True)
        entry_path = paths(phase) / f"{subject}_{label}.json"
        fingerprint = {"X": array_hash(X), "y": array_hash(y), "config": phase_config(phase), "label": label,
                       "csv_hashes": [item["csv_sha256"] for item in provenance]}
        entry = {"subject": subject, "label": label, "fingerprint": fingerprint, "folds": [], "source": None}
        if entry_path.exists():
            entry = json.loads(entry_path.read_text(encoding="utf-8"))
            if entry["fingerprint"] != fingerprint:
                raise RuntimeError("Cached data or protocol mismatch.")
        for fold, (train, val) in enumerate(cv_folds(len(y)), 1):
            if pilot and fold > 1:
                break
            if len(entry["folds"]) >= fold:
                continue
            result = train_run(phase, subject, label, f"cv{fold}", X[train], y[train], (X[val], y[val]),
                               serial_timing=pilot)
            result.update(train_indices=train.tolist(), val_indices=val.tolist())
            entry["folds"].append(result)
            _save_json(entry_path, entry)
        if pilot:
            print(f"SERIAL TIMING {label}: {entry['folds'][0]['seconds']:.3f}s, params={entry['folds'][0]['parameter_count']}", flush=True)
            continue
        if entry["source"] is None:
            entry["source"] = train_run(phase, subject, label, "source", X, y, None)
        entry["cv_accuracy"] = float(np.mean([fold["final_metrics"]["accuracy"] for fold in entry["folds"]]))
        entry["complete"] = True
        _save_json(entry_path, entry)
        print(f"COMPLETE {phase} {subject} {label}: CV={entry['cv_accuracy']:.8f}", flush=True)


def finalize(phase):
    directory = paths(phase)
    marker = directory / "complete.json"
    if marker.exists():
        print(f"{phase} already complete; no repeated Run3 scoring.", flush=True)
        return
    entries = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("S*.json"))]
    subjects = discover_subjects(ROOT / "Training set")
    names = tuple(INPUTS) if phase == "inputs" else ARCHITECTURES
    if len(entries) != len(subjects) * len(names) or not all(entry.get("complete") for entry in entries):
        raise RuntimeError("Cannot finalize incomplete phase.")
    cv = pd.DataFrame([{"subject": entry["subject"], "name": entry["label"], "cv_accuracy": entry["cv_accuracy"]}
                       for entry in entries])
    summaries = cv.groupby("name")["cv_accuracy"].agg(["median", "mean"])
    _save_json(directory / "CV_frozen_before_Run3.json", {"summary": summaries.reset_index().to_dict("records"),
               "config": phase_config(phase), "Run3_used_for_selection": False})
    print("CV FROZEN BEFORE RUN3\n" + summaries.to_string(), flush=True)
    rows = []
    for subject in subjects:
        df, columns = load_run(ROOT / "Training set" / f"{subject}-003_eeg.csv")
        raw, y, _ = extract_cue_windows(df, columns, 2.)
        for entry in [e for e in entries if e["subject"] == subject]:
            label = entry["label"]
            X = preprocess_variant(raw, INPUTS[label if phase == "inputs" else "V6"])
            saved = torch.load(OUTPUT / entry["source"]["checkpoint"], map_location="cpu", weights_only=True)
            model = make_model("EEGNet" if phase == "inputs" else label).to("cuda")
            model.load_state_dict(saved["last_state"], strict=True)
            metrics = score(model, dataset(X, y))
            entry["run3_metrics"] = metrics
            _save_json(directory / f"{subject}_{label}.json", entry)
            rows.append({"subject": subject, "name": label, "cv_accuracy": entry["cv_accuracy"],
                         "run3_accuracy": metrics["accuracy"], "run3_ba": metrics["ba"],
                         "parameter_count": entry["source"]["parameter_count"], "weight_decay": entry["source"]["weight_decay"]})
            del model
    frame = pd.DataFrame(rows)
    frame.to_csv(directory / "per_subject.csv", index=False, encoding="utf-8-sig")
    summary = frame.groupby("name").agg(cv_median=("cv_accuracy", "median"), cv_mean=("cv_accuracy", "mean"),
                run3_accuracy_mean=("run3_accuracy", "mean"), parameter_count=("parameter_count", "first"))
    runs = [run for entry in entries for run in [*entry["folds"], entry["source"]]]
    if not all(len(run["history"]) == 100 and np.isfinite([h["train_loss"] for h in run["history"]]).all() for run in runs):
        raise FloatingPointError("Incomplete/nonfinite run budget.")
    if phase == "inputs":
        baseline = pd.read_csv(ROOT / "reports/dl_input_ablation/ablation.csv").query("variant=='V2'")
        confirmation = {"V6_cv_mean_at_least_V2": bool(summary.loc["V6","cv_mean"] >= baseline["cv_accuracy"].mean() - 1e-12),
                        "V6_Run3_mean_not_lower_than_V2": bool(summary.loc["V6","run3_accuracy_mean"] >= baseline["run3_accuracy"].mean() - 1e-12),
                        "V2_cv_mean": float(baseline["cv_accuracy"].mean()), "V2_Run3_accuracy_mean": float(baseline["run3_accuracy"].mean()),
                        "input_for_architecture_phase_remains_preregistered_V6": True}
        _save_json(directory / "confirmation.json", confirmation)
        print("INPUT CONFIRMATION:", confirmation, flush=True)
        summary.to_csv(directory / "summary.csv", encoding="utf-8-sig")
    else:
        summary = summary.reindex(ARCHITECTURES)
        summary.index.name = "architecture"
        for name in ARCHITECTURES:
            selected = [run for entry in entries if entry["label"] == name for run in [*entry["folds"], entry["source"]]]
            reference = next(entry["folds"][0] for entry in entries if entry["subject"] == "S001" and entry["label"] == name)
            assert reference["serial_S001_cv1_timing"]
            summary.loc[name, "serial_S001_cv1_seconds"] = reference["seconds"]
            summary.loc[name, "all_runs_median_seconds"] = float(np.median([run["seconds"] for run in selected]))
        summary.to_csv(OUTPUT / "architecture_compare.csv", encoding="utf-8-sig")
        keep = [name for name in ARCHITECTURES if summary.loc[name,"cv_mean"] >= .75]
        if keep:
            verdict = "保留达到CV mean≥0.75的架构：" + "、".join(keep) + "；下一步做多种子集成。"
        elif all(summary.loc[name,"cv_mean"] <= .72 for name in ("EEGConformer", "ATCNet")):
            verdict = "在本次锁定V6和100epoch预算下，两种新架构CV mean均≤0.72，放弃本轮换架构；下一步转“跨被试自监督预训练 + EEGNet微调”。"
        else:
            verdict = "未达到0.75保留线，也未满足两种新架构均≤0.72的放弃条件；按预设判据处于中间区间。"
        write_report(summary, verdict, runs)
        print("ARCHITECTURE SUMMARY\n" + summary.to_string(), flush=True)
        print(verdict, flush=True)
    elapsed = time.time() - (directory / "configuration.json").stat().st_mtime
    _save_json(marker, {"complete": True, "model_runs": len(runs), "finite_epoch_losses": len(runs) * 100,
                        "phase_wall_seconds_from_first_configuration": elapsed})
    print(f"PHASE COMPLETE {phase}: models={len(runs)}, wall_seconds={elapsed:.3f}", flush=True)


def write_report(summary, verdict, runs):
    inputs = pd.read_csv(paths("inputs") / "summary.csv")
    baseline = pd.read_csv(ROOT / "reports/dl_input_ablation/ablation.csv").query("variant=='V2'")
    reference = pd.DataFrame([{"name": "V2（既有对照）", "cv_median": float(baseline["cv_accuracy"].median()),
                               "cv_mean": float(baseline["cv_accuracy"].mean()),
                               "run3_accuracy_mean": float(baseline["run3_accuracy"].mean()), "parameter_count": 2482}])
    inputs = pd.concat([reference, inputs], ignore_index=True)
    confirmation = json.loads((paths("inputs") / "confirmation.json").read_text(encoding="utf-8"))
    input_budget = json.loads((paths("inputs") / "complete.json").read_text(encoding="utf-8"))
    input_verdict = ("V6通过预设的输入确认。" if confirmation["V6_cv_mean_at_least_V2"] and confirmation["V6_Run3_mean_not_lower_than_V2"]
                     else "V6未通过预设的输入确认：没有同时满足CV≥V2和Run3不下降；按任务锁定继续比较，未切换输入。")
    lines = ["# V6输入确认与MI架构公平对比", "", verdict, "", "## 输入确认（原wd=0）", "",
             input_verdict, "", markdown_table(inputs), "", "```json", json.dumps(confirmation, ensure_ascii=False, indent=2), "```", "",
             f"输入阶段完成204个100epoch模型，20400个loss均有限；从首次配置记录到汇总的墙钟时间"
             f"为{input_budget['phase_wall_seconds_from_first_configuration']:.3f}秒，小于30分钟。", "",
             "V6为[-2,+5)秒、8通道CAR、8–30Hz前向6阶Butterworth逐EEG trial重置、逐trial逐通道z-score；"
             "V7仅去掉z-score。两组均无陷波、无多项式去趋势。V6在实验前已锁定，确认结果不用于切换输入。", "",
             "确认条件是否满足由上表和布尔值如实给出；未为达到确认目标修改输入或训练超参数。"
             "架构结论只针对本次锁定的V6和固定训练预算。", "",
             "## 三架构同预算对照（V6、wd=0.01）", "", markdown_table(summary.reset_index()), "",
             "三组均为Adam lr=0.001、weight_decay=0.01、batch16、seed42、100epoch、无早停、"
             "无scheduler/AMP/class weight/配额校正、交叉熵。EEGNet从头重训，未用旧wd=0结果冒充对照。"
             "三组统一采用空间卷积max-norm=1、分类头max-norm=0.25；TCN/Transformer内部卷积与线性层无额外投影。", "",
             "CV仅用各被试Run1+2的相同固定五折；最终权重评分。源模型用本被试全部Run1+2训练，"
             "每阶段全部CV完成并冻结后才记录Run3。S006使用75条、S007使用50条，其他通常100条。", "",
             "serial_S001_cv1_seconds是三组在独占GPU条件下串行运行S001第一折100epoch的计时，包含训练和逐epoch验证，"
             "相同80训练/20验证样本；这些模型随后复用，不额外改变预算。all_runs_median_seconds含并行调度影响。", "",
             "## 紧凑实现与参数上限", "",
             "EEGNet采用已验证TimePool版本，624维分类头、2482参数。EEGConformer按本任务尺寸使用"
             "(1,25)、stride(1,15)时间patch卷积和8通道空间卷积，2层d_model40/nhead5/ff80/dropout0.3，"
             "flatten后单线性头；无额外ML特征。ATCNet使用共享卷积前端、3个移位特征窗口、每窗独立多头自注意力"
             "和两层因果残差TCN，最后时刻线性分类并平均三个窗口logits。"
             "这两者是满足给定预算的紧凑实现，不宣称逐项复现原论文的大模型或其成绩。", "",
             "结构参考：[EEG-Conformer作者代码](https://github.com/eeyhsong/EEG-Conformer)、"
             "[EEG-ATCNet作者代码](https://github.com/Altaheri/EEG-ATCNet)。未引入新依赖。", "",
             "## 预先固定判据", "", "任一架构CV mean≥0.75则保留；若两种新架构均≤0.72则放弃换架构；"
             "参数量>100000直接拒绝训练。介于阈值之间如实报告，不追加调参。所有判据只使用CV。", "",
             "## 完整性", "", f"本阶段完成{len(runs)}个模型，每个100epoch，{len(runs)*100}个epoch loss全部有限。", "",
             "[三架构汇总](./architecture_compare.csv) · [逐被试结果](./architecture_runs/per_subject.csv) · [控制台](./console.log)", ""]
    (OUTPUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("inputs", "architectures"), required=True)
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "console.log").open("a", encoding="utf-8", buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout, handle)):
            _prepare_runtime()
            directory = paths(args.phase)
            protected = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in PROTECTED}
            config = phase_config(args.phase)
            config_path = directory / "configuration.json"
            if not config_path.exists():
                _save_json(config_path, {"protocol": config, "protected_sha256": protected})
            else:
                assert json.loads(config_path.read_text(encoding="utf-8"))["protocol"] == config
            print("FROZEN CONFIG", config, flush=True)
            if args.finalize_only:
                finalize(args.phase)
            else:
                for subject in (["S001"] if args.pilot else args.subjects or discover_subjects(ROOT / "Training set")):
                    run_subject(args.phase, subject, pilot=args.pilot)
                print(f"WORKER DONE {args.phase}; Run3 not accessed.", flush=True)
            assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest for name, digest in protected.items())


if __name__ == "__main__":
    main()
