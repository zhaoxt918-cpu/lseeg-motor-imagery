"""Isolated corrected-input reruns; historical experiment defaults stay intact.

The existing training engine is configured in this process only: new output,
version and explicit steady-state input. Historical reports are never replaced.
Architecture jobs are blocked unless BOTH preregistered V6 gates have passed.
"""

import argparse
import contextlib
from dataclasses import asdict
import hashlib
import json
import sys
import time
import uuid

import numpy as np
import pandas as pd
import torch

import bench_dl_architectures as engine
from audit_v6_input import OUTPUT, summary
from bench_dl_input import dataset, score
from data_utils import load_run
from evaluate import ROOT, _prepare_runtime, _save_json
from preprocess_v2 import InputVariant, extract_cue_windows, preprocess_variant
from run_cross_run_validation import markdown_table
from run_evaluation import Transcript
from test_load_all_subjects import discover_subjects


RERUNS = OUTPUT / "reruns"
FIXED = {"V6": InputVariant(2., car=True, forward=True, initial_state="steady"),
         "V7": InputVariant(2., car=True, forward=True, zscore=False, initial_state="steady")}


def configure_engine():
    """Explicit run configuration, without editing the historical runner."""
    engine.OUTPUT = RERUNS
    engine.VERSION = "v6_audit_per_trial_first_sample_steady_zi_v1"
    engine.INPUTS = FIXED
    engine.ARCHITECTURES = ("EEGNet", "EEGConformer")
    original_config = engine.phase_config

    def configuration(phase):
        result = original_config(phase)
        result["filter_state"] = "independent sosfilt_zi * first sample for each trial/channel"
        result["architecture_gate"] = "V6 CV mean >= historical V2 AND Run3 accuracy mean >= historical V2"
        if "architecture_specifications" in result:
            result["architecture_specifications"].pop("ATCNet", None)
            result["new_model_source_sha256"].pop("model_atcnet.py", None)
        return result

    engine.phase_config = configuration


def input_gate():
    path = engine.paths("inputs") / "confirmation.json"
    if not path.exists():
        return False
    result = json.loads(path.read_text(encoding="utf-8"))
    return result["V6_cv_mean_at_least_V2"] and result["V6_Run3_mean_not_lower_than_V2"]


def finalize_architectures():
    directory = engine.paths("architectures")
    if (directory / "complete.json").exists():
        return
    subjects = discover_subjects(ROOT / "Training set")
    entries = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("S*.json"))]
    assert {(e["subject"], e["label"]) for e in entries} == {(s, a) for s in subjects for a in engine.ARCHITECTURES}
    assert all(e["complete"] and len(e["folds"]) == 5 for e in entries)
    _save_json(directory / "CV_frozen_before_Run3.json", {"CV": [{"subject": e["subject"], "architecture": e["label"],
               "cv_accuracy": e["cv_accuracy"]} for e in entries], "config": engine.phase_config("architectures")})
    rows = []
    for subject in subjects:
        df, cols = load_run(ROOT / "Training set" / f"{subject}-003_eeg.csv")
        raw, y, _ = extract_cue_windows(df, cols, 2.)
        X = preprocess_variant(raw, FIXED["V6"])
        for entry in (e for e in entries if e["subject"] == subject):
            saved = torch.load(RERUNS / entry["source"]["checkpoint"], map_location="cpu", weights_only=True)
            model = engine.make_model(entry["label"]).cuda()
            model.load_state_dict(saved["last_state"])
            metrics = score(model, dataset(X, y))
            entry["run3_metrics"] = metrics
            _save_json(directory / f"{subject}_{entry['label']}.json", entry)
            rows.append({"subject": subject, "architecture": entry["label"], "cv_accuracy": entry["cv_accuracy"],
                         "run3_accuracy": metrics["accuracy"], "run3_ba": metrics["ba"],
                         "parameter_count": entry["source"]["parameter_count"], "weight_decay": .01})
            del model
    frame = pd.DataFrame(rows)
    frame.to_csv(directory / "per_subject.csv", index=False, encoding="utf-8-sig")
    comparison = frame.groupby("architecture").agg(cv_median=("cv_accuracy", "median"), cv_mean=("cv_accuracy", "mean"),
                 run3_accuracy_mean=("run3_accuracy", "mean"), parameter_count=("parameter_count", "first"))
    runs = [r for e in entries for r in [*e["folds"], e["source"]]]
    for name in engine.ARCHITECTURES:
        reference = next(e["folds"][0] for e in entries if e["subject"] == "S001" and e["label"] == name)
        assert reference["serial_S001_cv1_timing"]
        comparison.loc[name, "serial_S001_cv1_seconds"] = reference["seconds"]
    assert all(len(r["history"]) == 100 and np.isfinite([h["train_loss"] for h in r["history"]]).all() for r in runs)
    comparison.to_csv(OUTPUT / "architecture_compare.csv", encoding="utf-8-sig")
    _save_json(directory / "complete.json", {"model_runs": len(runs), "finite_epoch_losses": 100 * len(runs),
               "complete": True})
    print("CORRECTED ARCHITECTURES\n" + comparison.to_string(), flush=True)


def write_report():
    evidence = json.loads((OUTPUT / "audit_evidence.json").read_text(encoding="utf-8"))
    records = evidence["records"]
    stats = pd.DataFrame([r for r in records if r["step"] == 2]).drop(columns="step")
    state = next(r for r in records if r["name"] == "filter_state")
    mechanism_path = OUTPUT / "DC_startup_decomposition.json"
    mechanism = json.loads(mechanism_path.read_text(encoding="utf-8")) if mechanism_path.exists() else None
    overfit = pd.DataFrame([r for r in records if r["step"] == 5]).drop(columns="step")
    df, cols = load_run(ROOT / "Training set/S001-001_eeg.csv")
    raw, _, _ = extract_cue_windows(df, cols, 2.)
    fixed_stats = summary(preprocess_variant(raw[:1], FIXED["V6"]), preprocess_variant(raw[:1], "V2"))
    _save_json(OUTPUT / "fixed_input_statistics.json", fixed_stats)
    csv_records = [*records, {"step": 6, "name": "V6_fixed", **fixed_stats}]
    lines = ["# V6 输入审计与修复复测", "", "## 根因", "",
             "V6 掉到 CV mean=0.5233 的实现根因是：CAR 后仍存在各通道不同的巨大直流偏置，"
             "前向带通以零初值启动，把偏置变成窗口开头的强振铃；逐 trial z-score 随后被该瞬态支配，"
             "压缩了真正的 cue 阶段信号。不是窗口错位、不是跨 trial 传递滤波状态，也不是 CAR 顺序错误。", "",
             "V4 的 N+D 改变了进入前向带通的初值条件，其中二次去趋势连同常数项一起去除了通道直流。"
             "因此去掉 N+D 并非在零状态边界下的独立小改动；旧消融不能把这一交互解释为纯频段/去漂移效应。", "",
             "## 1. 窗口锚点", "",
             "逐条打印并保存了 1,625 条 Run1+2、170 条 Run3 和 680 条测试 trial，"
             "全部 start−cue=−500，无 −750/−1250 或其他偏移。S006 截断的最后 onset 无标签，按现有规则跳过。"
             "Run3 此处只检查行索引，未训练或评分。", "", "[全部窗口](./trial_windows.csv)", "",
             "## 2. 同一输入的统计量", "", "S001 Run1 第一个有效 trial；功率占比使用250Hz、nperseg=500的 Welch PSD，"
             "分母为全频率 PSD 总和，分子为8–30Hz频点总和。Pearson 为展平后的有符号时域相关，"
             "因果与零相位输出存在相位差，低相关本身不作为错误判据。", "", markdown_table(stats), "",
             "## 3. 滤波状态与根因证据", "",
             f"批量逐时间轴滤波与逐条调用结果逐位一致：{state['batch_equals_separate_trials']}；"
             f"默认结果与显式全零 zi 逐位一致：{state['default_equals_explicit_zero_zi']}。旧实现确实独立逐 trial 重置为零，"
             "没有串 trial；问题恰恰是带巨大偏置时的零初值启动。", "",
             f"CAR后各通道首样本：{state['CAR_first_values']}；CAR仅减去瞬时空间均值，并不逐通道去直流。", "",
             f"同一trial未标准化时，零初值滤波峰值={state['zero_init_peak']:.6f}，"
             f"独立首样本稳态初值峰值={state['steady_init_peak']:.6f}，"
             f"整段CSV连续滤波后截窗峰值={state['continuous_peak']:.6f}。"
             f"连续滤波与逐trial零初值的最大差={state['continuous_vs_trial_max_abs']:.6f}、"
             f"RMS差={state['continuous_vs_trial_rms']:.6f}。连续滤波仅作诊断，未用于训练。", "",
             f"稳态初值与逐通道减去本trial首样本再零初值滤波的最大差={state['steady_vs_subtract_initial_max_abs']:.3e}。"
             "这是对直流启动阶跃的直接数值对照。", "",
             "## 4. CAR 路径", ""]
    if mechanism is not None:
        lines[-2:-2] = [f"直接分解验证：旧零初值输出与纯通道直流启动响应的Pearson="
                       f"{mechanism['zero_vs_dc_response_pearson']:.9f}；"
                       f"旧输出−稳态输出−直流启动响应的最大残差仅"
                       f"{mechanism['zero_equals_steady_plus_DC_max_abs_error']:.3e}。", ""]
    for r in records:
        if r["step"] == 4:
            lines.extend([f"- {r['name']}: `{r['evidence']}`"])
    lines.extend(["", "代码路径：预处理中的 CAR 调用先于带通调用；完整带行号源码已打印在控制台。", "",
                  "## 5. 10-trial / 30-epoch 可学习性测试", "", markdown_table(overfit), "",
                  "使用 S001 Run1 前10条（7 rest/3 move），三组均相同seed42、Adam1e-3、wd0、batch16，"
                  "每epoch仅一次更新；accuracy 使用eval模式。三组均为0.70、均未达到1.0，"
                  "V2/V4对照也未通过，故这个短测试不能单独证明V6输入不可分。未为达到1.0增加epoch或调整超参数。", "",
                  "## 修复", "",
                  "新增显式 `initial_state='steady'`：每个 trial、每个通道分别使用 `sosfilt_zi(sos) * x[0]`，"
                  "不读取其他trial或窗外样本，不共享状态，不增加去趋势/陷波，不改变频段或阶数。"
                  "这明确改变了初值条件，不再声称修复版本使用零初值。"
                  "历史零初值路径默认保留，旧V0–V5结果仍可复现；修复版V6/V7由新复测脚本显式启用。", "",
                  "常数偏置不变性、trial隔离/因果性、旧零状态逐位一致及原预处理测试均已通过。", "",
                  "修复后同trial统计：", "", markdown_table(pd.DataFrame([fixed_stats])), ""])
    inputs = engine.paths("inputs")
    if (inputs / "complete.json").exists():
        corrected = pd.read_csv(inputs / "summary.csv")
        history = pd.read_csv(ROOT / "reports/dl_input_ablation/ablation.csv")
        old = pd.read_csv(ROOT / "reports/dl_architectures/input_confirmation/summary.csv")
        tables = []
        for name in ("V2", "V4"):
            group = history.query("variant == @name")
            tables.append({"name": name, "cv_median": group.cv_accuracy.median(), "cv_mean": group.cv_accuracy.mean(),
                           "run3_accuracy_mean": group.run3_accuracy.mean(), "parameter_count": 2482})
        old["name"] = old["name"] + "（旧零初值）"
        tables.extend(old.to_dict("records"))
        corrected["name"] = corrected["name"] + "（修复）"
        tables.extend(corrected.to_dict("records"))
        lines.extend(["## 修复后全量确认（wd=0）", "", markdown_table(pd.DataFrame(tables)), "",
                      "17被试×2变体×(5折CV+全量源模型)=204次训练，全部100epoch，固定seed42，"
                      "EEGNet2482、624维分类头、Adam1e-3/batch16/无早停。CV仅Run1+2；全部CV完成并冻结后记录一次Run3。", ""])
        confirmation = json.loads((inputs / "confirmation.json").read_text(encoding="utf-8"))
        lines.extend(["```json", json.dumps(confirmation, ensure_ascii=False, indent=2), "```", ""])
        new_v6 = pd.read_csv(inputs / "summary.csv").set_index("name").loc["V6"]
        v4mean = history.query("variant=='V4'").cv_accuracy.mean()
        v4run3 = history.query("variant=='V4'").run3_accuracy.mean()
        budget = json.loads((inputs / "complete.json").read_text(encoding="utf-8"))
        lines.extend([f"**修复后V6的CV已恢复并与V4性能水平对齐**：CV mean={new_v6.cv_mean:.6f}，"
                      f"比V4（{v4mean:.6f}）高{100*(new_v6.cv_mean-v4mean):.4f}个百分点。"
                      f"**Run3尚未对齐**：{new_v6.run3_accuracy_mean:.6f}，"
                      f"比V4/V2（{v4run3:.6f}）低{100*(v4run3-new_v6.run3_accuracy_mean):.4f}个百分点。"
                      "二者仍有N+D差异，输入不应逐位相同。", "",
                      f"全量确认墙钟时间{budget['phase_wall_seconds_from_first_configuration']:.3f}秒"
                      f"（{budget['phase_wall_seconds_from_first_configuration']/60:.2f}分钟）。", ""])
        for name, row in pd.read_csv(inputs / "summary.csv").set_index("name").iterrows():
            csv_records.append({"step": 7, "name": name + "_fixed_full_confirmation", **row.to_dict(),
                                "passed": input_gate() if name == "V6" else None})
        per_subject = pd.read_csv(inputs / "per_subject.csv")
        paired = []
        for subject in discover_subjects(ROOT / "Training set"):
            row = {"subject": subject}
            for name in ("V2", "V4"):
                old_row = history.query("subject==@subject and variant==@name").iloc[0]
                row[name + "_cv"] = old_row.cv_accuracy
                row[name + "_run3"] = old_row.run3_accuracy
            for name in ("V6", "V7"):
                new_row = per_subject.query("subject==@subject and name==@name").iloc[0]
                row[name + "_cv"] = new_row.cv_accuracy
                row[name + "_run3"] = new_row.run3_accuracy
            paired.append(row)
        paired = pd.DataFrame(paired)
        paired.to_csv(OUTPUT / "input_comparison.csv", index=False, encoding="utf-8-sig")
        lines.extend(["逐被试accuracy对照（V2/V4为历史对照，V6/V7为修复后）：", "", markdown_table(paired), ""])
        if not input_gate():
            lines.extend(["**修复版V6未同时满足CV≥V2和Run3不降的预设门槛，因此停止架构重跑。**"
                          "未追加滤波变体、未根据Run3继续调参。旧坏输入上的三架构结论作废，不能据此放弃架构。", ""])
        elif not (OUTPUT / "architecture_compare.csv").exists():
            lines.extend(["修复版V6通过双门槛，正在按固定wd=0.01预算重跑EEGNet与EEGConformer；ATCNet不重跑。", ""])
    else:
        lines.extend(["修复后V6/V7全量确认正在进行；尚不作性能对齐或架构判断。", ""])
    if (OUTPUT / "architecture_compare.csv").exists():
        architecture = pd.read_csv(OUTPUT / "architecture_compare.csv")
        lines.extend(["## 修复后架构比较（共同wd=0.01）", "", markdown_table(architecture), "",
                      "共同V6稳态初值输入、相同折分/样本顺序、seed42、100epoch、最终epoch评分，"
                      "共204次训练和20,400个有限epoch loss。耗时为独占GPU的S001第一折100epoch（含逐epoch CV评分）。"
                      "ATCNet未重跑。旧零状态V6上的架构结论作废。", ""])
        keep = architecture.loc[architecture.cv_mean >= .75, "architecture"].tolist()
        if keep:
            lines.extend(["按预设CV mean≥0.75门槛，保留：" + "、".join(keep) + "。多种子集成属于下一任务。", ""])
        else:
            lines.extend(["两架构均未达到CV mean≥0.75保留线；本次没有ATCNet复测，不能套用‘两个新架构均≤0.72’的旧结论。", ""])
    verification_path = OUTPUT / "verification.json"
    if verification_path.exists():
        verification = json.loads(verification_path.read_text(encoding="utf-8"))
        lines.extend(["## 完整性核对", "",
                      f"独立读取{verification['model_runs']}个唯一检查点，"
                      f"{verification['finite_epoch_losses']}个epoch loss全部有限，保存权重和BN状态全部有限。"
                      "17被试修复输入/标签哈希、原折分全部匹配，每个CV验证折都同时含两类。"
                      "17被试历史V4输入仍逐位一致；原model.py、preprocess.py、data_utils.py哈希未变。"
                      "核对过程未再次评分Run3。", "",
                      "Pandas读取部分CSV时仍出现既有Marker_val混合类型警告，训练和哈希核对正常完成。"
                      "首次并行启动有一个进程遇到共享配置临时文件冲突，发生于训练前；"
                      "初始化完成后恢复该组，最终204次训练均完整，无丢失或复用坏输入检查点。", ""])
    pd.DataFrame(csv_records).to_csv(OUTPUT / "audit_steps.csv", index=False, encoding="utf-8-sig")
    lines.extend(["## 产物", "", "[逐步审计](./audit_steps.csv) · [窗口明细](./trial_windows.csv) · "
                  "[完整控制台](./console.log) · [30epoch曲线](./overfit_30epochs.csv) · [修复复测](./reruns/)", ""])
    (OUTPUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("inputs", "architectures"), default="inputs")
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    configure_engine()
    RERUNS.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "console.log").open("a", encoding="utf-8", buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout, handle)):
            _prepare_runtime()
            if args.report_only:
                write_report()
                return
            if args.phase == "architectures" and not input_gate():
                raise RuntimeError("V6 input gate not passed: architecture rerun prohibited.")
            directory = engine.paths(args.phase)
            config = engine.phase_config(args.phase)
            path = directory / "configuration.json"
            hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in engine.PROTECTED}
            if not path.exists():
                staging = path.with_name("configuration_" + uuid.uuid4().hex + ".json")
                _save_json(staging, {"protocol": config, "protected_sha256": hashes})
                staging.replace(path)
            else:
                assert json.loads(path.read_text(encoding="utf-8"))["protocol"] == config
            print("CORRECTED CONFIG", config, flush=True)
            if args.finalize_only:
                engine.finalize("inputs") if args.phase == "inputs" else finalize_architectures()
                write_report()
            else:
                for subject in (["S001"] if args.pilot else args.subjects or discover_subjects(ROOT / "Training set")):
                    engine.run_subject(args.phase, subject, pilot=args.pilot)
                print("WORKER DONE; Run3 not accessed.", flush=True)
            assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest for name, digest in hashes.items())


if __name__ == "__main__":
    main()
