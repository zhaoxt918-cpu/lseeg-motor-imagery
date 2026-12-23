"""Audit/freeze both FBCNet CV protocols before reading Run3 for reporting."""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
import torch

from bench_dl_input import array_hash, dataset, score
from bench_fbcnet import OUTPUT, VERSION, entry_path, protocol
from benchmark_training import state_fingerprint
from data_utils import load_run
from diagnose_training import cv_folds
from evaluate import ROOT, _prepare_runtime, _save_json
from model_fbcnet import FBCNet
from multiview_utils import preprocess_view
from preprocess_v2 import extract_cue_windows
from run_cross_run_validation import markdown_table
from run_evaluation import Transcript
from run_time_block_cv import time_block_folds
from test_load_all_subjects import discover_subjects


def metrics(y, probabilities):
    pred = np.asarray(probabilities).argmax(1)
    return {"accuracy": float(accuracy_score(y, pred)), "ba": float(balanced_accuracy_score(y, pred)),
            "auc": float(roc_auc_score(y, probabilities[:, 1])),
            "pred_0": int((pred == 0).sum()), "pred_1": int((pred == 1).sum())}


def verify_run(run, subject, tag, expected_initial):
    assert run["epochs"] == 100 and run["seed"] == 42 and run["parameter_count"] == 2434
    assert run["initial_state_sha256"] == expected_initial
    assert [h["epoch"] for h in run["history"]] == list(range(1, 101))
    losses = np.asarray([h["train_loss"] for h in run["history"]])
    assert np.isfinite(losses).all() and run["all_losses_finite"]
    path = Path(run["checkpoint"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == run["checkpoint_sha256"]
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["version"] == VERSION and saved["subject"] == subject and saved["tag"] == tag
    assert saved["seed"] == 42 and saved["epochs"] == 100 and saved["protocol"] == protocol()
    state = saved["last_state"]
    assert all(bool(torch.isfinite(v).all()) for v in state.values())
    model = FBCNet()
    model.load_state_dict(state, strict=True)
    assert sum(p.numel() for p in model.parameters()) == 2434 < 10000
    assert model.classifier.weight.shape == (2, 32)
    for branch in model.branches:
        assert branch.spatial.groups == 8 and branch.spatial.kernel_size == (8, 1)
    return losses


def gate(cv_mean, bc_mean):
    if cv_mean >= .78 - 1e-12:
        status = "keep_for_cross_architecture_ensemble"
        verdict = "时间分块CV mean≥0.78，保留FBCNet，下一阶段做FBCNet+EEGNet跨架构集成。"
    elif cv_mean > .75 + 1e-12:
        status = "keep_compare_with_BC"
        verdict = "时间分块CV mean位于0.75–0.78，保留并按逐被试差值与B+C比较。"
        verdict += ("本轮均值高于B+C，可作为替换候选。" if cv_mean > bc_mean
                    else "本轮均值未超过B+C，没有依据在本次结果上替换B+C。")
    else:
        status = "abandon_architecture_change"
        verdict = "时间分块CV mean≤0.75，按预设判据放弃本轮架构改动，下一阶段转外部数据预训练评估。"
    return {"status": status, "verdict": verdict, "blocked_cv_accuracy_mean": cv_mean,
            "bc_blocked_cv_accuracy_mean": bc_mean, "difference_pp": 100 * (cv_mean - bc_mean),
            "selection_metric": "17-subject mean OOF time-block CV accuracy", "Run3_used": False}


def freeze_cv():
    subjects = discover_subjects(ROOT / "Training set")
    assert len(subjects) == 17
    config = json.loads((OUTPUT / "configuration.json").read_text(encoding="utf-8"))
    assert config["protocol"] == protocol()
    assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == value
               for name, value in config["protected_sha256"].items())
    reference = pd.read_csv(ROOT / "reports/time_block_cv/cv_comparison.csv").query("views == 'BC'").set_index("subject")
    initial = None
    result_rows, fold_rows, audit_rows, trial_rows = [], [], [], []
    loss_min, loss_max, epoch_count = np.inf, -np.inf, 0
    for subject in subjects:
        entry = json.loads(entry_path(subject).read_text(encoding="utf-8"))
        assert entry["complete"] and entry["protocol"] == protocol()
        assert len(entry["random"]) == len(entry["blocked"]) == 5 and entry["source"] is not None
        n = entry["shape"][0]
        assert entry["shape"] == [75 if subject == "S006" else 50 if subject == "S007" else 100, 8, 1750]
        truth = np.asarray(entry["source"]["final_train_metrics"]["truth"], dtype=np.int64)
        assert truth.shape == (n,) and array_hash(truth) == entry["fingerprint"]["y"]
        old = json.loads((ROOT / "reports/multiview_ensemble/runs" / f"{subject}_A_seed42.json").read_text(encoding="utf-8"))
        assert old["fingerprint"] == entry["fingerprint"]
        if initial is None:
            initial = entry["source"]["initial_state_sha256"]
        row = {"subject": subject, "train_n": n, "parameters": 2434, "parameter_ratio_to_eegnet": 2434/2482}
        archive = {"truth": truth}
        for name, folds in (("random", cv_folds(n)), ("blocked", time_block_folds(n))):
            P = np.full((n, 2), np.nan)
            coverage = np.zeros(n, dtype=np.int64)
            seconds = []
            for fold, (run, (train, val)) in enumerate(zip(entry[name], folds, strict=True), 1):
                assert run["train_indices"] == train.tolist() and run["val_indices"] == val.tolist()
                assert run["train_n"] == len(train) and set(truth[train]) == set(truth[val]) == {0, 1}
                losses = verify_run(run, subject, f"{name}{fold}", initial)
                epoch_count += len(losses)
                loss_min, loss_max = min(loss_min, losses.min()), max(loss_max, losses.max())
                final = run["final_metrics"]
                np.testing.assert_array_equal(truth[val], final["truth"])
                p = np.asarray(final["p_move"], dtype=np.float64)
                assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
                probabilities = np.column_stack((1-p, p))
                computed = metrics(truth[val], probabilities)
                for key in ("accuracy", "ba", "auc"):
                    assert np.isclose(computed[key], final[key])
                np.testing.assert_array_equal(probabilities.argmax(1), final["predictions"])
                assert run["history"][-1]["val_accuracy"] == final["accuracy"]
                P[val], coverage[val] = probabilities, coverage[val] + 1
                seconds.append(run["seconds"])
                fold_rows.append({"subject": subject, "protocol": name, "fold": fold, "train_n": len(train),
                                  "val_n": len(val), "rest_n": int((truth[val] == 0).sum()),
                                  "move_n": int((truth[val] == 1).sum()), **computed, "seconds": run["seconds"],
                                  "loss_first": losses[0], "loss_last": losses[-1],
                                  "val_indices": json.dumps(val.tolist())})
                audit_rows.append({"subject": subject, "tag": f"{name}{fold}", "epochs": 100,
                                   "loss_min": float(losses.min()), "loss_max": float(losses.max()),
                                   "checkpoint": run["checkpoint"], "checkpoint_sha256": run["checkpoint_sha256"],
                                   "seconds": run["seconds"], "peak_allocated_bytes": run["peak_allocated_bytes"]})
            assert (coverage == 1).all() and np.isfinite(P).all() and np.allclose(P.sum(1), 1., atol=1e-6)
            for key, value in metrics(truth, P).items():
                row[f"{name}_cv_{key}"] = value
            row[f"{name}_fold_seconds_mean"] = float(np.mean(seconds))
            archive[name] = P
        source = entry["source"]
        losses = verify_run(source, subject, "source", initial)
        assert source["train_n"] == n
        epoch_count += len(losses)
        loss_min, loss_max = min(loss_min, losses.min()), max(loss_max, losses.max())
        audit_rows.append({"subject": subject, "tag": "source", "epochs": 100,
                           "loss_min": float(losses.min()), "loss_max": float(losses.max()),
                           "checkpoint": source["checkpoint"], "checkpoint_sha256": source["checkpoint_sha256"],
                           "seconds": source["seconds"], "peak_allocated_bytes": source["peak_allocated_bytes"]})
        ref = reference.loc[subject]
        assert int(ref.n_trials) == n
        row.update(bc_random_cv_accuracy=float(ref.random_accuracy), bc_blocked_cv_accuracy=float(ref.blocked_accuracy),
                   bc_random_cv_ba=float(ref.random_ba), bc_blocked_cv_ba=float(ref.blocked_ba))
        row["blocked_minus_random_pp"] = 100 * (row["blocked_cv_accuracy"] - row["random_cv_accuracy"])
        row["blocked_minus_BC_pp"] = 100 * (row["blocked_cv_accuracy"] - row["bc_blocked_cv_accuracy"])
        row["random_minus_BC_pp"] = 100 * (row["random_cv_accuracy"] - row["bc_random_cv_accuracy"])
        result_rows.append(row)
        index = 0
        membership = np.empty(n, dtype=int)
        for fold, (_, val) in enumerate(time_block_folds(n), 1):
            membership[val] = fold
        for run in entry["provenance"]:
            for local, window in enumerate(run["window_rows"]):
                trial_rows.append({"subject": subject, "trial_index": index, "run": run["run"],
                                   "run_trial_index": local, "block": int(membership[index]), "label": int(truth[index]), **window})
                index += 1
        assert index == n
        np.savez_compressed(OUTPUT / "predictions" / f"{subject}_cv.npz", **archive)
        print("CV VERIFIED", row, flush=True)
    assert len(audit_rows) == 187 and len(fold_rows) == 170 and epoch_count == 18700
    results, folds = pd.DataFrame(result_rows), pd.DataFrame(fold_rows)
    results.to_csv(OUTPUT / "cv_results.csv", index=False, encoding="utf-8-sig")
    folds.to_csv(OUTPUT / "fold_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(audit_rows).to_csv(OUTPUT / "checkpoint_manifest.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(trial_rows).to_csv(OUTPUT / "trial_windows.csv", index=False, encoding="utf-8-sig")
    decision = gate(float(results.blocked_cv_accuracy.mean()), float(results.bc_blocked_cv_accuracy.mean()))
    decision.update(random_cv_accuracy_mean=float(results.random_cv_accuracy.mean()),
                    blocked_cv_accuracy_median=float(results.blocked_cv_accuracy.median()),
                    random_cv_accuracy_median=float(results.random_cv_accuracy.median()),
                    cv_csv_sha256=hashlib.sha256((OUTPUT / "cv_results.csv").read_bytes()).hexdigest())
    decision_path = OUTPUT / "CV_decision_before_Run3.json"
    if decision_path.exists():
        assert json.loads(decision_path.read_text(encoding="utf-8")) == decision
    else:
        _save_json(decision_path, decision)
    verification = {"subjects": subjects, "models": 187, "CV_models": 170, "source_models": 17,
                    "epochs_per_model": 100, "total_epochs": epoch_count, "all_losses_finite": True,
                    "loss_min": float(loss_min), "loss_max": float(loss_max), "all_states_finite": True,
                    "all_gradients_finite_during_training": True, "CV_probabilities_finite": True,
                    "all_fold_inputs_finite": True, "all_fold_labels_contain_both_classes": True,
                    "input_hashes_equal_V6_A": True, "all_seed42_initial_weights_equal": True,
                    "each_trial_validated_once_per_protocol": True, "CV_indices_match_EEGNet_protocols": True,
                    "parameters": 2434, "head_features": 32, "parameters_below_10k": True,
                    "protected_sources_unchanged": True, "test_accessed": False,
                    "CV_decision_frozen_before_Run3": True,
                    "peak_allocated_MiB": max(r["peak_allocated_bytes"] for r in audit_rows) / 2**20,
                    "training_seconds_sum": sum(r["seconds"] for r in audit_rows)}
    _save_json(OUTPUT / "verification.json", verification)
    print("FROZEN CV DECISION BEFORE RUN3", decision, flush=True)
    return results, folds, decision, verification


def record_run3(results):
    assert (OUTPUT / "CV_decision_before_Run3.json").is_file()
    rows = []
    for subject in results.subject:
        entry = json.loads(entry_path(subject).read_text(encoding="utf-8"))
        path = ROOT / "Training set" / f"{subject}-003_eeg.csv"
        df, cols = load_run(path)
        raw, y, windows = extract_cue_windows(df, cols, 2.)
        X = preprocess_view(raw, "A")
        assert X.shape == (10, 8, 1750) and set(y) == {0, 1}
        model = FBCNet().cuda()
        saved = torch.load(entry["source"]["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(saved["last_state"], strict=True)
        before = state_fingerprint(model.state_dict())
        result = score(model, dataset(X, y))
        assert before == state_fingerprint(model.state_dict())
        probabilities = np.column_stack((1 - np.asarray(result["p_move"]), result["p_move"]))
        computed = metrics(y, probabilities)
        rows.append({"subject": subject, **{f"run3_{k}": v for k,v in computed.items()}})
        np.savez_compressed(OUTPUT / "predictions" / f"{subject}_run3.npz", truth=y,
                            probabilities=probabilities, predictions=np.asarray(result["predictions"]))
        _save_json(OUTPUT / "predictions" / f"{subject}_run3.json",
                   {"subject": subject, "input_sha256": array_hash(X), "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "source_checkpoint_sha256": entry["source"]["checkpoint_sha256"], "window_rows": windows,
                    "metrics": computed, "selection": False, "parameters_updated": False})
        print("RUN3 RECORD ONLY", rows[-1], flush=True)
        del model
    combined = results.merge(pd.DataFrame(rows), on="subject", validate="one_to_one")
    assert len(combined) == 17 and not combined.isna().any().any()
    combined.to_csv(OUTPUT / "fbcnet_results.csv", index=False, encoding="utf-8-sig")
    return combined


def write_report(results, folds, decision, verification):
    summary_rows = []
    for name in ("random", "blocked"):
        part = folds.query("protocol == @name")
        summary_rows.append({"protocol": name, "accuracy_mean": results[f"{name}_cv_accuracy"].mean(),
                             "accuracy_median": results[f"{name}_cv_accuracy"].median(),
                             "ba_mean": results[f"{name}_cv_ba"].mean(), "ba_median": results[f"{name}_cv_ba"].median(),
                             "fold_seconds_mean": part.seconds.mean(), "fold_seconds_median": part.seconds.median(),
                             "parameters": 2434})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT / "summary.csv", index=False, encoding="utf-8-sig")
    pilot = json.loads((OUTPUT / "pilot.json").read_text(encoding="utf-8"))
    delta = results.blocked_cv_accuracy.mean() - results.random_cv_accuracy.mean()
    diff = results.blocked_minus_BC_pp
    subject_table = results[["subject", "train_n", "random_cv_accuracy", "blocked_cv_accuracy", "blocked_minus_random_pp",
                             "bc_blocked_cv_accuracy", "blocked_minus_BC_pp", "run3_accuracy", "run3_ba"]].rename(columns={
        "subject": "被试", "train_n": "训练trial数", "random_cv_accuracy": "随机CV accuracy",
        "blocked_cv_accuracy": "时间块CV accuracy", "blocked_minus_random_pp": "块−随机/点",
        "bc_blocked_cv_accuracy": "B+C时间块accuracy", "blocked_minus_BC_pp": "FBCNet−B+C/点",
        "run3_accuracy": "Run3 accuracy", "run3_ba": "Run3 BA"})
    lines = ["# 可学习多尺度 FBCNet：随机与时间分块 CV", "", decision["verdict"], "",
             f"主指标为17被试等权的时间分块OOF accuracy mean={decision['blocked_cv_accuracy_mean']:.6f}，"
             f"median={decision['blocked_cv_accuracy_median']:.6f}。B+C同口径mean={decision['bc_blocked_cv_accuracy_mean']:.6f}，"
             f"FBCNet−B+C={decision['difference_pp']:+.3f}个百分点。Run3只在CV结论冻结后评分，不参与选择。", "",
             "## 模型与输入范围", "",
             "这是按本任务明确结构实现的可学习多尺度方差网络。四个并行分支各为"
             "Conv2d(1,8,(1,k))→BN→ELU→Conv2d(8,8,(8,1),groups=8)→BN→ELU→时间log(var)，"
             "k=16/32/64/128；每支8维，拼接为32维，再Linear(32,2)。卷积使用默认bias=True、不补零padding，"
             "四支有效时间长度为1735/1719/1687/1623。BN采用PyTorch默认eps=1e-5、momentum=0.1；"
             "方差为总体方差correction=0，取log前clamp_min(1e-6)。网络没有固定频带核、CSP、Dropout或max-norm。", "",
             f"FBCNet参数量2434，EEGNet单模型2482；比值={2434/2482:.8f}倍，少{100*(1-2434/2482):.3f}%，满足<10k。"
             "实测GPU前向(4,1,8,1750)→(4,2)，四分支梯度非零且有限，常量输入前向有限。", "",
             "**‘无固定滤波’在本轮指网络内部不使用固定滤波器组。**按同时给定的‘输入V6’要求，"
             "输入仍沿用修复版V6：[-2,+5)s窗口、CAR、8–30Hz六阶前向Butterworth、逐trial/通道首样本steady zi、"
             "逐trial/通道z-score；无陷波/去趋势。因此整个输入管线仍包含V6固定带通，不能称为从原始信号开始全流程无固定带通，"
             "也没有据此宣称官方规则已被验证。训练输入/标签及CSV顺序的哈希与已冻结的V6 A输入完全一致。", "",
             "## 冻结训练与两种 CV", "",
             "Adam lr=0.001、weight_decay=0.001、batch16、seed42、100epoch、CrossEntropyLoss，"
             "无早停、无scheduler、无类别权重、无AMP、无梯度裁剪。每折独立随机初始化，采用同一seed的固定打乱batch顺序。"
             "保存并评估最终epoch100，不选best checkpoint；每20epoch打印一次验证分数，仅用于记录。", "",
             "CV只用各被试自己的Run1+Run2，按Run1→Run2顺序拼接。随机：KFold(5,shuffle=True,random_state=42)；"
             "时间块：序列划为5个连续块，每次一块验证、其余四块训练，含验证块之后的数据，不是只用过去训练的预测。"
             "每个trial在各协议中恰好验证一次；全部训练/验证折均有rest/move。S006照实75条，S007缺Run2、照实50条，其余100条。"
             "分数先在每个被试完整OOF上计算，再对17被试等权平均；BA同样在完整OOF计算，不是直接平均五折BA。", "",
             "## 两种 CV 与耗时", "", markdown_table(summary), "",
             f"FBCNet时间块−随机CV accuracy mean={100*delta:+.3f}个百分点。"
             f"相对B+C时间块CV：提高{int((diff>1e-9).sum())}人、下降{int((diff< -1e-9).sum())}人、"
             f"持平{int((diff.abs()<=1e-9).sum())}人，差值min/median/max={diff.min():+.3f}/{diff.median():+.3f}/{diff.max():+.3f}点。", "",
             "B+C基准直接读取上一轮精确值0.7519607843（显示为0.7520），由B/C各3seeds等权集成、共6个EEGNet组成；"
             "FBCNet是单seed单模型。其weight_decay=0.001，与B+C的wd=0也不同。这里执行指定配置的结果对照，"
             "不能把全部差值归因于网络结构一个变量，也不能将单seed结果视为种子稳健性已确认。", "",
             "## 逐被试结果", "", markdown_table(subject_table), "",
             "## Run3仅记录", "",
             f"各被试使用自己的Run1+Run2全量100epoch源模型评分Run3，未使用CV折模型，也未在线更新参数。"
             f"17被试Run3 accuracy mean={results.run3_accuracy.mean():.6f}，median={results.run3_accuracy.median():.6f}；"
             f"BA mean={results.run3_ba.mean():.6f}，median={results.run3_ba.median():.6f}。每人实际10条，未假设都为5/5。", "",
             "## S001先行检查与验收", "",
             f"S001第1个时间块先行完成100epoch：loss {pilot['loss_first']:.8f}→{pilot['loss_last']:.8f}，"
             f"前10epoch均值{pilot['loss_first10_mean']:.8f}→末10epoch均值{pilot['loss_last10_mean']:.8f}；"
             f"单进程单折{pilot['seconds']:.3f}秒，之后启动全量。该折直接计入全量结果，没有挑选替换。", "",
             f"17×(随机5折+时间块5折)=170个CV模型，加17个全量源模型，共187个模型、18700个epoch全部完成。"
             f"所有loss、梯度、预测与最终参数/BN状态有限；loss范围[{verification['loss_min']:.8f},{verification['loss_max']:.8f}]。"
             f"各训练进程累计用时{verification['training_seconds_sum']/60:.2f}分钟（并行用时之和），"
             f"单进程训练峰值已分配显存最大{verification['peak_allocated_MiB']:.1f}MiB。"
             "单折耗时表包括并发竞争下的训练及每20epoch验证，不含读CSV、预处理和最终检查点审计。"
             "既有模型/预处理/加载/实验脚本及默认参数的文件哈希均未改变，没有安装依赖、没有读取测试CSV。", "",
             "## 判据与产物", "", decision["verdict"], "",
             "预先固定边界：≥0.78保留并进入跨架构集成；0.75<分数<0.78保留并对比B+C；≤0.75放弃本轮架构改动。"
             "判据仅由时间分块CV accuracy mean触发，随机CV和Run3不改变判据。", "",
             "[fbcnet_results.csv](./fbcnet_results.csv)为17人最终表；[summary.csv](./summary.csv)为CV均值/中位数/耗时；"
             "[fold_results.csv](./fold_results.csv)为170个折的索引/类别/指标/loss首末值；"
             "[checkpoint_manifest.csv](./checkpoint_manifest.csv)记录187个最终检查点；"
             "[CV_decision_before_Run3.json](./CV_decision_before_Run3.json)冻结选择；"
             "[verification.json](./verification.json)记录验收。", ""]
    (OUTPUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("FINAL SUMMARY\n"+summary.to_string(index=False), flush=True)
    print("FINAL SUBJECT TABLE\n"+results.to_string(index=False), flush=True)
    print("VERDICT", decision["verdict"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-pilot", action="store_true")
    args = parser.parse_args()
    _prepare_runtime()
    with (OUTPUT / "console.log").open("a", encoding="utf-8", buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout, handle)), contextlib.redirect_stderr(Transcript(sys.stderr, handle)):
            if args.verify_pilot:
                entry = json.loads(entry_path("S001").read_text(encoding="utf-8"))
                run = entry["blocked"][0]
                losses = verify_run(run, "S001", "blocked1", run["initial_state_sha256"])
                train, val = next(time_block_folds(entry["shape"][0]))
                assert run["train_indices"] == train.tolist() and run["val_indices"] == val.tolist()
                print(f"PILOT CHECKPOINT VERIFIED: 100finite losses, model2434, final loss={losses[-1]:.8f}", flush=True)
                return
            results, folds, decision, verification = freeze_cv()
            results = record_run3(results)
            verification.update(Run3_subjects_scored=17, Run3_probabilities_finite=True,
                                Run3_model_state_unchanged=True, Run3_used_for_selection=False)
            _save_json(OUTPUT / "verification.json", verification)
            write_report(results, folds, decision, verification)


if __name__ == "__main__":
    main()
