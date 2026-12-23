"""Validate all final-epoch block models, then compare to frozen random OOF CV."""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
import torch

from bench_dl_input import array_hash
from evaluate import ROOT, _save_json
from run_cross_run_validation import markdown_table
from run_evaluation import Transcript
from run_time_block_cv import (COMBINATIONS, OUTPUT, RANDOM_OUTPUT, SEEDS, VERSION,
                               protocol, read_entry, time_block_folds)
from test_load_all_subjects import discover_subjects


def metric(y, probabilities):
    predictions = probabilities.argmax(1)
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(1), 1., atol=1e-6, rtol=0)
    return float(accuracy_score(y, predictions)), float(balanced_accuracy_score(y, predictions))


def preflight():
    rows = []
    for subject in discover_subjects(ROOT / "Training set"):
        with np.load(RANDOM_OUTPUT / "predictions" / f"{subject}_cv.npz", allow_pickle=False) as archive:
            truth = archive["truth"]
        for block, (train, val) in enumerate(time_block_folds(len(truth)), 1):
            counts = np.bincount(truth[val], minlength=2)
            assert counts.min() > 0 and set(truth[train]) == {0, 1}
            rows.append({"subject": subject, "block": block, "train_n": len(train), "val_n": len(val),
                         "rest_n": int(counts[0]), "move_n": int(counts[1])})
    assert len(rows) == 85
    pd.DataFrame(rows).to_csv(OUTPUT / "preflight_blocks.csv", index=False, encoding="utf-8-sig")
    run = read_entry("S001", "A", 42)["folds"][0]
    old = json.loads((RANDOM_OUTPUT / "runs/S001_A_seed42.json").read_text(encoding="utf-8"))
    y, P, losses = check_run(run, "S001", "A", 42, 1, 100, old["folds"][0]["initial_state_sha256"])
    print("PREFLIGHT: all85 validation blocks and complements contain both classes; "
          f"S001 first checkpoint verified, y={y.shape}, P={P.shape}, finite losses={len(losses)}", flush=True)
    paths = [OUTPUT / "runs" / f"S001_{view}_seed{seed}.json" for view in "ABC" for seed in SEEDS]
    if not all(p.exists() and json.loads(p.read_text(encoding="utf-8")).get("complete") for p in paths):
        return
    with np.load(RANDOM_OUTPUT / "predictions/S001_cv.npz", allow_pickle=False) as archive:
        truth = archive["truth"]
    views = {}
    for view in "ABC":
        all_P = np.empty((3, len(truth), 2))
        for k, seed in enumerate(SEEDS):
            entry = read_entry("S001", view, seed)
            old = json.loads((RANDOM_OUTPUT / "runs" / f"S001_{view}_seed{seed}.json").read_text(encoding="utf-8"))
            assert entry["fingerprint"] == old["fingerprint"]
            for block, (run, (_, val)) in enumerate(zip(entry["folds"], time_block_folds(len(truth)), strict=True), 1):
                y, P, _ = check_run(run, "S001", view, seed, block, len(truth), old["folds"][0]["initial_state_sha256"])
                np.testing.assert_array_equal(truth[val], y)
                all_P[k, val] = P
        views[view] = all_P.mean(0)
    print("S001 FULL45-CHECKPOINT PREFLIGHT", {combo: metric(truth, np.stack([views[v] for v in combo]).mean(0))
                                                for combo in COMBINATIONS}, flush=True)


def check_run(run, subject, view, seed, block, n, expected_initial):
    train, val = list(time_block_folds(n))[block - 1]
    assert run["train_indices"] == train.tolist() and run["val_indices"] == val.tolist()
    assert run["train_n"] == len(train) and run["block"] == block
    assert run["seed"] == seed and run["epochs"] == 100 and run["lr"] == .001 and run["weight_decay"] == 0
    assert [h["epoch"] for h in run["history"]] == list(range(1, 101))
    losses = [h["train_loss"] for h in run["history"]]
    assert np.isfinite(losses).all() and run["all_losses_finite"]
    assert np.isfinite([[h["val_accuracy"], h["val_ba"]] for h in run["history"]]).all()
    assert run["initial_state_sha256"] == expected_initial
    saved = torch.load(run["checkpoint"], map_location="cpu", weights_only=True)
    assert saved["version"] == VERSION and saved["subject"] == subject and saved["view"] == view
    assert saved["seed"] == seed and saved["tag"] == f"block{block}"
    assert saved["epochs"] == 100 and saved["lr"] == .001 and saved["weight_decay"] == 0
    assert saved["optimizer_groups"] == 1 and saved["parameter_count"] == 2482
    assert saved["points"] == (1250 if view == "C" else 1750)
    state = saved["last_state"]
    assert state["classifier.weight"].shape == (2, 624)
    assert all(bool(torch.isfinite(v).all()) for v in state.values())
    count = sum(v.numel() for k, v in state.items()
                if not k.endswith(("running_mean", "running_var", "num_batches_tracked")))
    assert count == 2482
    final = run["final_metrics"]
    y = np.asarray(final["truth"], dtype=np.int64)
    p = np.asarray(final["p_move"], dtype=np.float64)
    P = np.column_stack((1 - p, p))
    assert len(y) == len(val) and set(y) == {0, 1} and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    acc, ba = metric(y, P)
    assert np.isclose(acc, final["accuracy"]) and np.isclose(ba, final["ba"])
    assert run["history"][-1]["val_accuracy"] == final["accuracy"]
    assert run["history"][-1]["val_ba"] == final["ba"]
    np.testing.assert_array_equal(P.argmax(1), final["predictions"])
    return y, P, losses


def collect():
    subjects = discover_subjects(ROOT / "Training set")
    config = json.loads((OUTPUT / "configuration.json").read_text(encoding="utf-8"))
    assert config["protocol"] == protocol()
    assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == value
               for name, value in config["protected_sha256"].items())
    reference_csv = pd.read_csv(RANDOM_OUTPUT / "integration_cv.csv")
    rows, seed_rows, fold_rows, checkpoint_rows, block_frames = [], [], [], [], []
    loss_min, loss_max, total_epochs = np.inf, -np.inf, 0
    for subject in subjects:
        random = np.load(RANDOM_OUTPUT / "predictions" / f"{subject}_cv.npz", allow_pickle=False)
        truth = random["truth"]
        n = len(truth)
        assert n == (75 if subject == "S006" else 50 if subject == "S007" else 100)
        frame = pd.read_csv(OUTPUT / "trial_blocks" / f"{subject}.csv")
        np.testing.assert_array_equal(frame.trial_index, np.arange(n))
        np.testing.assert_array_equal(frame.label, truth)
        assert frame.run.is_monotonic_increasing
        for _, run in frame.groupby("run"):
            assert run.cue.is_monotonic_increasing and run.run_trial_index.tolist() == list(range(len(run)))
        block_frames.append(frame)
        blocked, old_views = {}, {}
        archive = {"truth": truth}
        for view in "ABC":
            entries = [read_entry(subject, view, seed) for seed in SEEDS]
            assert all(e["complete"] and len(e["folds"]) == 5 and e["protocol"] == protocol() for e in entries)
            assert all(e["fingerprint"] == entries[0]["fingerprint"] for e in entries)
            assert entries[0]["fingerprint"]["y"] == array_hash(truth)
            all_P = np.empty((3, n, 2), dtype=np.float64)
            for k, (seed, entry) in enumerate(zip(SEEDS, entries, strict=True)):
                old = json.loads((RANDOM_OUTPUT / "runs" / f"{subject}_{view}_seed{seed}.json").read_text(encoding="utf-8"))
                assert entry["fingerprint"] == old["fingerprint"]
                assert entry["shape"] == old["shape"] == [n, 8, 1250 if view == "C" else 1750]
                seen = np.zeros(n, dtype=np.int64)
                expected_initial = old["folds"][0]["initial_state_sha256"]
                for block, (run, (train, val)) in enumerate(zip(entry["folds"], time_block_folds(n), strict=True), 1):
                    y, P, losses = check_run(run, subject, view, seed, block, n, expected_initial)
                    np.testing.assert_array_equal(y, truth[val])
                    assert set(truth[train]) == {0, 1}
                    assert (frame.block.iloc[val] == block).all()
                    all_P[k, val] = P
                    seen[val] += 1
                    loss_min, loss_max = min(loss_min, min(losses)), max(loss_max, max(losses))
                    total_epochs += len(losses)
                    checkpoint_rows.append({"subject": subject, "view": view, "seed": seed, "block": block,
                                            "epochs": 100, "train_n": len(train), "val_n": len(val),
                                            "loss_first": losses[0], "loss_last": losses[-1],
                                            "loss_min": min(losses), "loss_max": max(losses), "seconds": run["seconds"],
                                            "checkpoint": str(run["checkpoint"]),
                                            "sha256": hashlib.sha256(Path(run["checkpoint"]).read_bytes()).hexdigest()})
                assert (seen == 1).all()
            archive[view] = all_P
            blocked[view] = all_P.mean(0)
            old_P = random[view]
            assert old_P.shape == all_P.shape and np.isfinite(old_P).all()
            old_views[view] = old_P.mean(0)
            for name, p, rp in [*((f"seed{seed}", all_P[k], old_P[k]) for k, seed in enumerate(SEEDS)),
                                ("ensemble3", blocked[view], old_views[view])]:
                acc, ba = metric(truth, p)
                racc, rba = metric(truth, rp)
                seed_rows.append({"subject": subject, "view": view, "model": name,
                                  "random_accuracy": racc, "blocked_accuracy": acc,
                                  "random_ba": rba, "blocked_ba": ba})
        np.savez_compressed(OUTPUT / "predictions" / f"{subject}_cv.npz", **archive)
        for combo in COMBINATIONS:
            P = np.stack([blocked[v] for v in combo]).mean(0)
            R = np.stack([old_views[v] for v in combo]).mean(0)
            acc, ba = metric(truth, P)
            racc, rba = metric(truth, R)
            previous = reference_csv.query("subject == @subject and views == @combo").iloc[0]
            assert np.isclose(previous.cv_accuracy, racc) and np.isclose(previous.cv_ba, rba)
            rows.append({"subject": subject, "views": combo, "n_trials": n,
                         "random_accuracy": racc, "blocked_accuracy": acc,
                         "blocked_minus_random_pp": 100 * (acc - racc),
                         "random_ba": rba, "blocked_ba": ba, "delta_ba_pp": 100 * (ba - rba)})
            for block, (train, val) in enumerate(time_block_folds(n), 1):
                vacc, vba = metric(truth[val], P[val])
                fold_rows.append({"subject": subject, "views": combo, "block": block,
                                  "train_n": len(train), "val_n": len(val),
                                  "val_first_trial": int(val[0]), "val_last_trial": int(val[-1]),
                                  "rest_n": int((truth[val] == 0).sum()), "move_n": int((truth[val] == 1).sum()),
                                  "accuracy": vacc, "ba": vba})
        print("SUBJECT COMPLETE", subject, pd.DataFrame(rows).query("subject == @subject").to_string(index=False), flush=True)
    assert len(checkpoint_rows) == 765 and total_epochs == 76500 and len(subjects) == 17
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT / "cv_comparison.csv", index=False, encoding="utf-8-sig")
    result.query("views == 'BC'").to_csv(OUTPUT / "bc_subject_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(seed_rows).to_csv(OUTPUT / "view_seed_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(OUTPUT / "fold_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(checkpoint_rows).to_csv(OUTPUT / "checkpoint_manifest.csv", index=False, encoding="utf-8-sig")
    pd.concat(block_frames).to_csv(OUTPUT / "trial_blocks.csv", index=False, encoding="utf-8-sig")
    verification = {"subjects": subjects, "models": len(checkpoint_rows), "epochs_per_model": 100,
                    "total_epochs": total_epochs, "all_losses_finite": True,
                    "loss_min": float(loss_min), "loss_max": float(loss_max),
                    "parameters": 2482, "head_features": 624, "all_model_states_finite": True,
                    "input_and_labels_match_random_CV": True, "initial_weights_match_random_CV_per_seed": True,
                    "all_train_and_validation_folds_contain_both_classes": True,
                    "each_trial_validated_exactly_once_per_seed_view": True,
                    "validation_blocks_contiguous_training_complements": True,
                    "all_protected_sources_unchanged": True, "Run3_accessed": False, "test_accessed": False,
                    "training_seconds_sum": float(sum(r["seconds"] for r in checkpoint_rows)),
                    "fold_seconds_median": float(np.median([r["seconds"] for r in checkpoint_rows]))}
    _save_json(OUTPUT / "verification.json", verification)
    return result, verification


def summarize(result):
    rows = []
    for combo, frame in result.groupby("views", sort=False):
        row = {"views": combo}
        for prefix in ("random", "blocked"):
            for stat in ("mean", "median", "min", "max"):
                row[f"{prefix}_accuracy_{stat}"] = float(getattr(frame[f"{prefix}_accuracy"], stat)())
            row[f"{prefix}_ba_mean"] = float(frame[f"{prefix}_ba"].mean())
            row[f"{prefix}_ba_median"] = float(frame[f"{prefix}_ba"].median())
        row["blocked_minus_random_pp"] = float(frame.blocked_minus_random_pp.mean())
        row["subjects_up"] = int((frame.blocked_minus_random_pp > 1e-9).sum())
        row["subjects_down"] = int((frame.blocked_minus_random_pp < -1e-9).sum())
        row["subjects_equal"] = int((frame.blocked_minus_random_pp.abs() <= 1e-9).sum())
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["random_rank"] = summary.random_accuracy_mean.rank(ascending=False, method="min").astype(int)
    summary["blocked_rank"] = summary.blocked_accuracy_mean.rank(ascending=False, method="min").astype(int)
    summary.to_csv(OUTPUT / "summary.csv", index=False, encoding="utf-8-sig")
    return summary


def lb_decision(blocked, random, public_lb, lb_source, score_scope="matching_BC"):
    if score_scope not in ("matching_BC", "task_reference"):
        raise ValueError("Unknown public LB score scope.")
    label = "当前B+C public LB" if score_scope == "matching_BC" else "任务给定的public LB参照"
    decision = {"blocked_BC_accuracy_mean": blocked, "random_BC_accuracy_mean": random,
                "random_minus_blocked_pp": 100 * (random - blocked),
                "public_LB": public_lb, "LB_source": lb_source if public_lb is not None else None,
                "LB_score_scope": score_scope, "LB_comparison_label": label,
                "matching_BC_LB_confirmed": bool(public_lb is not None and score_scope == "matching_BC"),
                "comparison_metric": "raw OOF CV accuracy vs supplied public LB accuracy",
                "online_in_CV": False, "previous_submission_LB_reference": .72,
                "previous_LB_is_current_BC": False, "protocol_adopted": False}
    if public_lb is None:
        decision.update(status="matching_BC_LB_not_supplied",
                        verdict="当前 B+C 提交的 public LB 未提供，不能据此判定时间分块 CV 是否满足与 LB 相差≤2点。")
    else:
        if not 0 <= public_lb <= 1:
            raise ValueError("Public LB must be an accuracy in [0,1].")
        gap = abs(blocked - public_lb)
        decision.update(blocked_minus_LB_pp=100 * (blocked - public_lb), absolute_gap_pp=100 * gap,
                        random_minus_LB_pp=100 * (random - public_lb))
        if gap <= .02 + 1e-12:
            decision.update(status="adopt_blocked_CV", protocol_adopted=True,
                            verdict=f"时间分块 CV 与{label}的差≤2点，按预设判据，后续所有模型选择改用时间分块 CV。")
        elif gap >= .04 - 1e-12:
            decision.update(status="additional_session_difference_to_investigate",
                            verdict=f"时间分块 CV 与{label}仍相差4点以上，按预设判据需要另查测试集的额外 session 差异。")
        else:
            decision.update(status="gap_between_2_and_4_points",
                            verdict=f"时间分块 CV 与{label}相差2至4点，未触发预设的采用或额外差异判据。")
    _save_json(OUTPUT / "protocol_decision.json", decision)
    return decision


def write_report(result, summary, verification, decision):
    bc = result.query("views == 'BC'")
    row = summary.query("views == 'BC'").iloc[0]
    main = summary[["views", "random_accuracy_mean", "blocked_accuracy_mean", "blocked_minus_random_pp",
                    "random_rank", "blocked_rank", "blocked_accuracy_median", "blocked_ba_mean"]].rename(columns={
                        "views": "组合", "random_accuracy_mean": "随机CV mean", "blocked_accuracy_mean": "时间分块CV mean",
                        "blocked_minus_random_pp": "变化/百分点", "random_rank": "随机排名", "blocked_rank": "分块排名",
                        "blocked_accuracy_median": "分块accuracy median", "blocked_ba_mean": "分块BA mean"})
    subject_table = bc[["subject", "n_trials", "random_accuracy", "blocked_accuracy", "blocked_minus_random_pp",
                       "random_ba", "blocked_ba"]].rename(columns={"subject": "被试", "n_trials": "trial数",
                        "random_accuracy": "随机accuracy", "blocked_accuracy": "分块accuracy",
                        "blocked_minus_random_pp": "分块−随机/百分点", "random_ba": "随机BA", "blocked_ba": "分块BA"})
    deltas = result.pivot(index="subject", columns="views", values="blocked_minus_random_pp").reset_index()
    deltas = deltas[["subject", "A", "B", "C", "BC"]].rename(columns={"subject": "被试"})
    random_order = summary.sort_values("random_accuracy_mean", ascending=False).views.tolist()
    blocked_order = summary.sort_values("blocked_accuracy_mean", ascending=False).views.tolist()
    drop = float(row.random_accuracy_mean - row.blocked_accuracy_mean)
    headline = f"B+C随机KFold CV mean={row.random_accuracy_mean:.6f}，时间分块CV mean={row.blocked_accuracy_mean:.6f}，分块−随机={-100*drop:+.3f}个百分点。"
    direction = ("随机KFold比时间分块高" if drop > 1e-12 else "随机KFold比时间分块低" if drop < -1e-12 else "两者相同")
    lines = ["# 连续时间块 CV 与随机 KFold 对照", "", headline, "", decision["verdict"], "",
             ("没有观察到4个百分点的平均下降；本轮结果不支持‘随机KFold高估约4点’这一预期。"
              if drop < .04 else "本轮平均下降至少4个百分点，下降量已在上面直接列出。"), "",
             "## 主结果与组合排名", "", markdown_table(main), "",
             f"随机排名：{' > '.join(random_order)}；时间分块排名：{' > '.join(blocked_order)}。"
             + ("排名发生变化。" if random_order != blocked_order else "排名未变。"), "",
             f"{direction}{100*abs(drop):.3f}个百分点。B+C逐被试："
             f"分块提高{int(row.subjects_up)}人、下降{int(row.subjects_down)}人、不变{int(row.subjects_equal)}人；"
             f"分块−随机差值min/median/max={bc.blocked_minus_random_pp.min():+.3f}/"
             f"{bc.blocked_minus_random_pp.median():+.3f}/{bc.blocked_minus_random_pp.max():+.3f}个百分点。"
             "这是相同模型/预算下的两种划分之差，不能单独据此证明测试集高估量或其生理原因。", "",
             "## 固定配置与时间块定义", "",
             "仅使用各被试自己的Run1+Run2，按Run1先、Run2后的顺序拼接，每个run内保持CSV的cue时间顺序。"
             "对整个序列等分为5个连续块；每次一块验证，其余4块训练。该定义允许验证块前后的trial参与训练，"
             "与本任务指定的轮流留块一致，不是只用过去训练的滚动预测。"
             "划分不按标签分层、不打乱trial，也未加入额外隔离间隙；训练批次保持原来的随机顺序。", "",
             "15个被试为100条（每块20条）；S006为75条（每块15条），不补数据；S007为50条（每块10条），仅Run1。"
             "Run1/Run2边界不必与块边界重合：通常第3块跨两个run；S006第2块跨两个run。"
             "所有训练块、验证块均包含rest/move。", "",
             "A=8–30Hz/[-2,+5)s，B=4–40Hz/[-2,+5)s，C=8–30Hz/[0,+5)s。"
             "均为修复版V6：CAR→逐trial六阶前向Butterworth（按首样本steady zi独立初始化）→逐trial逐通道z-score，"
             "无陷波、无去趋势。C在原始信号上切5秒再预处理。三视图输入哈希、标签哈希与既有随机KFold实验完全一致。", "",
             "EEGNet固定2482参数、分类头624维；seeds42/43/44，Adam lr=0.001、wd=0、batch16、"
             "100epoch、无早停、无scheduler、无类别权重、无AMP；保留原max-norm约束。"
             "直接调用原训练函数，每折从相同seed的原始初值开始，取最终epoch100。"
             "原模型、预处理、加载、既有实验脚本的文件内容和默认参数未修改。", "",
             "每个视图先将3种子的softmax概率等权平均；B+C再将B/C视图概率等权平均。"
             "每个trial只使用不含该trial的折模型形成OOF概率；先计算各被试完整OOF accuracy/BA，再对17人等权平均，"
             "不是将1625条合并后计算总体accuracy，也不是挑最好折或最好epoch。"
             "随机对照直接读取冻结的既有OOF概率，重新算出的分数与原汇总CSV一致，未重训随机KFold。", "",
             "## B+C逐被试差值", "", markdown_table(subject_table), "",
             "## 各组合逐被试变化", "", "下表为时间分块accuracy−随机accuracy，单位：百分点。", "",
             markdown_table(deltas), "", "## 与 public LB 的判据", ""]
    if decision["public_LB"] is None:
        lines += ["当前B+C候选提交的本地状态没有public LB分数，用户尚未提供对应分数。此前用户报告的0.72属于上一版在线集成，"
                  "不能视为本次B+C的已知LB。以下仅列参照计算：", "",
                  f"相对上一版0.72：随机B+C CV−0.72={100*(row.random_accuracy_mean-.72):+.3f}点；"
                  f"分块B+C CV−0.72={100*(row.blocked_accuracy_mean-.72):+.3f}点。"
                  "这不构成当前B+C是否与LB对齐的验证。", "",
                  f"若当前B+C的LB落在[{max(0.,row.blocked_accuracy_mean-.02):.6f},"
                  f"{min(1.,row.blocked_accuracy_mean+.02):.6f}]，就触发‘后续模型选择改用时间分块CV’；"
                  "否则按实际差值判断2–4点区间或≥4点。"]
    else:
        lines += [f"{decision['LB_comparison_label']}={decision['public_LB']:.6f}，来源：{decision['LB_source']}。"
                  f"分块CV−LB={decision['blocked_minus_LB_pp']:+.3f}点，绝对差={decision['absolute_gap_pp']:.3f}点；"
                  f"随机CV−LB={decision['random_minus_LB_pp']:+.3f}点。", "", decision["verdict"]]
        if not decision["matching_BC_LB_confirmed"]:
            lines += ["", "此处按本任务给定的LB≈0.72作为实用校准参照。0.72此前由用户报告为上一版online提交分数；"
                      "当前B+C提交的独立public LB尚未另行确认，因此不能把该参照描述为当前B+C的实测LB。"
                      "该来源限制保存在protocol_decision.json；补充实际分数后可以只更新报告，无须重训。"]
    lines += ["", "CV沿用原实验的原始概率argmax口径；提交版本还包含因果在线中心化。"
              "因此CV与该在线版本LB之间同时存在推理口径差异；与LB接近只支持本次实用校准判据，"
              "不等于证明时间划分是全部差距的唯一原因。未读取Run3或测试集CSV，未新生成或上传提交。", "",
              "## 完成与审计", "",
              f"17被试×3视图×3种子×5折={verification['models']}个新折模型，"
              f"共{verification['total_epochs']}个epoch全部完成。所有loss、预测概率、最终权重有限，"
              f"loss范围[{verification['loss_min']:.8f}, {verification['loss_max']:.8f}]。"
              f"单折耗时median={verification['fold_seconds_median']:.3f}秒；"
              f"各进程训练用时累计={verification['training_seconds_sum']/60:.2f}分钟（并行任务之和，不是墙钟时间）。", "",
              "[summary.csv](./summary.csv)：四组合汇总与排名；[bc_subject_comparison.csv](./bc_subject_comparison.csv)："
              "B+C逐被试对照；[cv_comparison.csv](./cv_comparison.csv)：全部68个被试×组合；"
              "[fold_results.csv](./fold_results.csv)：逐块分数及类别计数；[trial_blocks.csv](./trial_blocks.csv)："
              "原trial序号/run/窗口索引及所属块；[view_seed_results.csv](./view_seed_results.csv)：种子与视图记录；"
              "[verification.json](./verification.json)：验收；[protocol_decision.json](./protocol_decision.json)：LB判据。", ""]
    (OUTPUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("SUMMARY\n" + summary.to_string(index=False), flush=True)
    print("B+C SUBJECTS\n" + bc.to_string(index=False), flush=True)
    print("PROTOCOL DECISION", decision, flush=True)
    print("VERIFICATION", verification, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-lb", type=float)
    parser.add_argument("--lb-source", default="用户提供的当前B+C提交public LB")
    parser.add_argument("--lb-scope", choices=("matching_BC", "task_reference"), default="matching_BC")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with (OUTPUT / "console.log").open("a", encoding="utf-8", buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout, handle)), contextlib.redirect_stderr(Transcript(sys.stderr, handle)):
            if args.preflight_only:
                preflight()
                return
            if args.report_only:
                result = pd.read_csv(OUTPUT / "cv_comparison.csv")
                verification = json.loads((OUTPUT / "verification.json").read_text(encoding="utf-8"))
            else:
                result, verification = collect()
            summary = summarize(result)
            bc = summary.query("views == 'BC'").iloc[0]
            decision = lb_decision(float(bc.blocked_accuracy_mean), float(bc.random_accuracy_mean),
                                   args.public_lb, args.lb_source, args.lb_scope)
            write_report(result, summary, verification, decision)


if __name__ == "__main__":
    main()
