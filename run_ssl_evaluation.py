"""Matched random versus SimCLR initialization, CV-only paired-gain decisions."""

import argparse
import contextlib
import gc
import hashlib
import json
import sys
import time
import uuid

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from benchmark_training import ReplaySampler, state_fingerprint
from bench_dl_input import array_hash, dataset, load_training, score
from data_utils import load_run
from diagnose_training import cv_folds, epoch_orders, seed_run
from evaluate import ROOT, _prepare_runtime, _save_json
from preprocess_v2 import extract_cue_windows, preprocess_variant
from run_cross_run_validation import markdown_table
from run_evaluation import Transcript
from ssl_protocol import GROUPS, INPUT, OUTPUT, VERSION, encoder_path, protocol
from ssl_utils import fine_optimizer, initialize_classifier
from test_load_all_subjects import discover_subjects
from test_model import train_one_epoch


PROTECTED = ("model.py", "preprocess.py", "data_utils.py", "preprocess_v2.py", "bench_dl_input.py",
             "test_model.py", "diagnose_training.py", "benchmark_training.py", "ssl_utils.py", "ssl_protocol.py")


def directory(seed):
    path = OUTPUT / f"runs_seed{seed}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_encoder(seed):
    saved = torch.load(encoder_path(seed), map_location="cpu", weights_only=True)
    assert saved["seed"] == seed and saved["epochs"] == 200 and saved["protocol"] == protocol(seed)
    assert saved["labels_used"] is False and saved["test_files_read"] == []
    assert state_fingerprint(saved["encoder_state"]) == saved["encoder_sha256"]
    assert len(saved["history"]) == 200 and np.isfinite([h["loss"] for h in saved["history"]]).all()
    assert all(bool(torch.isfinite(v).all()) for v in saved["encoder_state"].values())
    return saved


def initialize(seed):
    encoder = load_encoder(seed)
    hashes = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in PROTECTED}
    record = {"protocol": protocol(seed), "encoder_sha256": encoder["encoder_sha256"], "protected_sha256": hashes}
    path = directory(seed) / "configuration.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == record
    else:
        staging = path.with_name("configuration_" + uuid.uuid4().hex + ".json")
        _save_json(staging, record)
        staging.replace(path)
    print("FINE-TUNING CONFIG", record, flush=True)
    return encoder, hashes


def encoder_state(model):
    return {k:v for k,v in model.state_dict().items() if k.startswith(("block1.", "block2."))}


def train_case(subject, group, tag, X, y, validation, seed, pretrained, *, pilot=False):
    model = initialize_classifier(seed, pretrained["encoder_state"] if group == "ssl" else None).cuda()
    assert sum(p.numel() for p in model.parameters()) == 2482 and model.classifier.in_features == 624
    initial_encoder = state_fingerprint(encoder_state(model))
    initial_head = state_fingerprint(model.classifier.state_dict())
    expected_head = state_fingerprint(initialize_classifier(seed).classifier.state_dict())
    assert initial_head == expected_head
    if group == "ssl":
        assert initial_encoder == pretrained["encoder_sha256"]
    sampler = ReplaySampler(epoch_orders(len(y), 100, seed=seed))
    loader = DataLoader(dataset(X, y), batch_size=16, sampler=sampler, num_workers=0, pin_memory=True)
    heldout = dataset(*validation) if validation is not None else None
    optimizer = fine_optimizer(model)
    assert [g["lr"] for g in optimizer.param_groups] == [1e-4, 1e-3]
    assert all(g["weight_decay"] == 0 for g in optimizer.param_groups)
    print(f"CASE seed{seed} {subject} {group} {tag}: train={X.shape}, "
          f"labels={np.bincount(y,minlength=2).tolist()}, "
          + (f"val={validation[0].shape}, labels={np.bincount(validation[1],minlength=2).tolist()}" if validation is not None
             else "full own Run1+2; Run3 labels not accessed"), flush=True)
    seed_run(seed)
    torch.cuda.synchronize()
    started, history = time.perf_counter(), []
    for epoch in range(1, 101):
        sampler.epoch = epoch - 1
        loss = train_one_epoch(model, loader, optimizer, torch.device("cuda:0"))
        item = {"epoch": epoch, "train_loss": loss}
        if heldout is not None:
            metrics = score(model, heldout)
            item.update(val_accuracy=metrics["accuracy"], val_ba=metrics["ba"])
        history.append(item)
        if epoch % 20 == 0:
            print(f"seed{seed} {subject} {group} {tag} epoch {epoch}/100: loss={loss:.8f}, "
                  + (f"CV accuracy={metrics['accuracy']:.6f}" if heldout is not None else "Run3 not scored")
                  + ", finite=True", flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter()-started
    path = OUTPUT / "checkpoints" / f"seed{seed}" / f"{subject}_{group}_{tag}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"last_state": {k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                "version": VERSION, "seed": seed, "epochs": 100, "group": group, "subject": subject, "tag": tag,
                "weight_decay": 0., "encoder_lr": 1e-4, "head_lr": 1e-3, "parameter_count": 2482,
                "initial_encoder_sha256": initial_encoder, "initial_head_sha256": initial_head}, path)
    result = {"checkpoint": str(path.relative_to(OUTPUT)), "seed": seed, "epochs": 100, "train_n": len(y),
              "weight_decay": 0., "encoder_lr": 1e-4, "head_lr": 1e-3, "parameter_count": 2482,
              "initial_encoder_sha256": initial_encoder, "initial_head_sha256": initial_head,
              "history": history, "seconds": seconds, "all_losses_finite": True, "pilot_serial_timing": pilot}
    if heldout is not None:
        result["final_metrics"] = metrics
    del model, optimizer, loader
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run_subject(subject, seed, pretrained, *, pilot=False):
    _, raw, y, provenance = load_training(subject)
    X = preprocess_variant(raw, INPUT)
    reference = json.loads((ROOT / f"reports/v6_input_audit/reruns/input_confirmation/{subject}_V6.json").read_text(encoding="utf-8"))
    assert array_hash(X) == reference["fingerprint"]["X"] and array_hash(y) == reference["fingerprint"]["y"]
    print(f"VERIFIED {subject}: V6={X.shape}, labels={np.bincount(y,minlength=2).tolist()}, finite={np.isfinite(X).all()}", flush=True)
    for group in GROUPS:
        path = directory(seed) / f"{subject}_{group}.json"
        fingerprint = {"X": array_hash(X), "y": array_hash(y), "protocol": protocol(seed),
                       "pretrained_encoder_sha256": pretrained["encoder_sha256"],
                       "csv_sha256": [p["csv_sha256"] for p in provenance]}
        entry = {"subject": subject, "seed": seed, "group": group, "fingerprint": fingerprint, "folds": [], "source": None}
        if path.exists():
            entry = json.loads(path.read_text(encoding="utf-8"))
            assert entry["fingerprint"] == fingerprint
        for fold, (train, val) in enumerate(cv_folds(len(y)), 1):
            if pilot and fold > 1:
                break
            if len(entry["folds"]) >= fold:
                continue
            run = train_case(subject, group, f"cv{fold}", X[train], y[train], (X[val], y[val]), seed, pretrained, pilot=pilot)
            run.update(train_indices=train.tolist(), val_indices=val.tolist())
            entry["folds"].append(run)
            _save_json(path, entry)
        if pilot:
            print(f"SERIAL seed{seed} {group}: {entry['folds'][0]['seconds']:.3f}s for S001 fold1.", flush=True)
            continue
        if entry["source"] is None:
            entry["source"] = train_case(subject, group, "source", X, y, None, seed, pretrained)
        entry["cv_accuracy"] = float(np.mean([r["final_metrics"]["accuracy"] for r in entry["folds"]]))
        entry["complete"] = True
        _save_json(path, entry)
        print(f"COMPLETE seed{seed} {subject} {group}: CV accuracy={entry['cv_accuracy']:.8f}", flush=True)


def complete_entries(seed):
    entries = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory(seed).glob("S*.json"))]
    subjects = discover_subjects(ROOT / "Training set")
    assert {(e["subject"],e["group"]) for e in entries} == {(s,g) for s in subjects for g in GROUPS}
    assert all(e.get("complete") and len(e["folds"]) == 5 and e["source"] is not None for e in entries)
    return entries


def gain_decision(gain):
    if gain >= .02-1e-12:
        return "保留无标签对比预训练：CV mean相对匹配随机对照提升≥2.0个百分点。"
    if gain < .01-1e-12:
        return "按预设判据，判定“8 通道 1800 条不足以支撑自监督”，停止该方向（限本次A方案与预算）。"
    return "提升处于1.0–2.0个百分点，需加seed43复核再定。"


def freeze(seed):
    entries = complete_entries(seed)
    frame = pd.DataFrame([{"subject":e["subject"], "group":e["group"], "cv_accuracy":e["cv_accuracy"]} for e in entries])
    paired = frame.pivot(index="subject", columns="group", values="cv_accuracy")
    paired["cv_gain"] = paired.ssl-paired.random
    gain = float(paired.cv_gain.mean())
    summary = {"seed":seed, "random_cv_mean":float(paired.random.mean()), "ssl_cv_mean":float(paired.ssl.mean()),
               "cv_gain":gain, "verdict":gain_decision(gain), "Run3_used":False,
               "needs_seed43": bool(seed == 42 and .01-1e-12 <= gain < .02-1e-12),
               "subjects":paired.reset_index().to_dict("records")}
    path = directory(seed)/"CV_frozen_before_Run3.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == summary
    else:
        _save_json(path, summary)
    print("CV FROZEN BEFORE RUN3", summary, flush=True)
    return summary


def included_seeds():
    first = freeze(42)
    if first["needs_seed43"]:
        freeze(43)
        return [42,43]
    return [42]


def finalize():
    seeds = included_seeds()
    all_rows = []
    frozen = [freeze(seed) for seed in seeds]
    overall_gain = float(np.mean([item["cv_gain"] for item in frozen]))
    decision = gain_decision(overall_gain)
    if len(seeds) == 2 and .01-1e-12 <= overall_gain < .02-1e-12:
        decision = "seed42/43复核后平均提升仍为1.0–2.0个百分点，结果尚不确定；不继续追加种子或变体。"
    global_frozen = {"seeds":seeds, "cv_gain_mean":overall_gain, "verdict":decision, "Run3_used":False}
    path = OUTPUT / "CV_decision_before_Run3.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == global_frozen
    else:
        _save_json(path, global_frozen)
    for seed in seeds:
        entries = complete_entries(seed)
        for subject in discover_subjects(ROOT / "Training set"):
            pair = [e for e in entries if e["subject"] == subject]
            if any("run3_metrics" not in e for e in pair):
                df, channels = load_run(ROOT / "Training set" / f"{subject}-003_eeg.csv")
                raw, y, _ = extract_cue_windows(df, channels, 2.)
                X = preprocess_variant(raw, INPUT)
                print(f"REPORT ONLY seed{seed} {subject} Run3: {X.shape}, labels={np.bincount(y,minlength=2).tolist()}", flush=True)
                for entry in pair:
                    if "run3_metrics" in entry:
                        continue
                    saved = torch.load(OUTPUT / entry["source"]["checkpoint"], map_location="cpu", weights_only=True)
                    model = initialize_classifier(seed).cuda()
                    model.load_state_dict(saved["last_state"])
                    entry["run3_metrics"] = score(model, dataset(X,y))
                    _save_json(directory(seed)/f"{subject}_{entry['group']}.json",entry)
                    del model
            mapping = {e["group"]:e for e in pair}
            row = {"seed":seed, "subject":subject}
            for group in GROUPS:
                row[group+"_cv_accuracy"] = mapping[group]["cv_accuracy"]
                row[group+"_run3_accuracy"] = mapping[group]["run3_metrics"]["accuracy"]
                row[group+"_run3_ba"] = mapping[group]["run3_metrics"]["ba"]
            row["cv_gain"] = row["ssl_cv_accuracy"]-row["random_cv_accuracy"]
            row["run3_gain"] = row["ssl_run3_accuracy"]-row["random_run3_accuracy"]
            all_rows.append(row)
            print("COMPARISON", row, flush=True)
    frame = pd.DataFrame(all_rows)
    frame.to_csv(OUTPUT / "ssl_compare.csv",index=False,encoding="utf-8-sig")
    write_report(frame,global_frozen)


def write_report(frame, decision):
    rows, curves = [], []
    for seed in decision["seeds"]:
        group_frame = frame.query("seed==@seed")
        for group in GROUPS:
            rows.append({"seed":seed,"group":group,"cv_median":group_frame[group+"_cv_accuracy"].median(),
                         "cv_mean":group_frame[group+"_cv_accuracy"].mean(),
                         "run3_accuracy_mean":group_frame[group+"_run3_accuracy"].mean(),"parameters":2482})
        pretrain = json.loads((OUTPUT / f"pretrain_summary_seed{seed}.json").read_text(encoding="utf-8"))
        history = pretrain["history"]
        curves.append({"seed":seed,"epoch1":history[0]["loss"],"epoch50":history[49]["loss"],
                       "epoch100":history[99]["loss"],"epoch150":history[149]["loss"],"epoch200":history[-1]["loss"],
                       "first20_mean":float(np.mean([h["loss"] for h in history[:20]])),
                       "last20_mean":float(np.mean([h["loss"] for h in history[-20:]])),
                       "min_epoch_loss":min(h["loss"] for h in history),"max_epoch_loss":max(h["loss"] for h in history)})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / "summary.csv",index=False,encoding="utf-8-sig")
    improved, declined = int((frame.cv_gain>1e-12).sum()), int((frame.cv_gain < -1e-12).sum())
    lines = ["# 跨被试无标签预训练与单被试微调", "", decision["verdict"], "",
             f"两组CV mean的配对差值（SSL−随机）为 **{decision['cv_gain_mean']*100:+.4f}个百分点**。"
             "Run3仅在CV结论冻结后记录，不参与判据。", "", "## 两组结果", "", markdown_table(summary), "",
             "每被试CV是固定5折最终epoch accuracy的平均；表中再对17被试等权汇总。"
             "若触发seed43复核，各seed结果分别保留，最终差值为两seed配对均值；不按Run3选择seed。", "",
             "## 无标签预训练数据与边界", "",
             "仅使用Training set的50个CSV、17被试Run1+Run2+Run3，共1795条，包含1625条Run1+2和170条Run3。"
             "未读取任何测试CSV或测试统计量。rest/move标记仅同等用作cue定位，预训练不创建分类目标，"
             "不使用rest/move身份、被试编号或run编号作为对比学习监督。正样本仅为同一trial的两个独立增强视图。", "",
             "按本任务指定，预训练包含未来CV验证trial及Run3的无标签输入；因此这是一项使用验证输入的"
             "无标签预训练（transductive）评估，不能表述为验证输入从未见过的归纳评估。"
             "微调的监督梯度仅来自本被试当前CV训练折；完整源模型仅使用自己的Run1+2标签。", "",
             "输入均为V6修复版：cue前2秒至cue后5秒、8通道1750点；CAR → 8–30Hz前向6阶Butterworth，"
             "每trial/通道首样本steady初值 → float32 → per-trial/per-channel z-score；无陷波/去趋势。"
             "微调输入/标签哈希与既有V6修复审计逐被试核对。", "",
             "## 方案A与loss曲线", "",
             "EEGNet既有block1+block2含TimePool，flatten为624维，encoder共1232参数；"
             "投影头624→256→128，中间ReLU，预训练总参数194128；下游丢弃投影头，分类模型仍2482参数。"
             "对同一trial独立抽两个视图，以归一化投影的余弦相似度计算双向NT-Xent；"
             "分母排除自身、包含正对和其他样本，温度0.5。方法参考"
             "[SimCLR原论文](https://arxiv.org/abs/2002.05709)。", "",
             "每视图先均匀随机选择8–15/12–20/20–30Hz子带，在V6输入上重新作逐trial steady前向6阶带通；"
             "再加入σ=0.1高斯噪声，随机遮10段（长度40–60点、含端点，允许重叠），"
             "最后独立随机丢弃1–2通道。噪声放在mask/dropout之前，以保证遮挡处严格为零；增强后不再z-score。", "",
             "预训练Adam lr=1e-3、wd=1e-4、batch128、200epoch；每epoch包含全部1795条，"
             "14个满batch加最后3条，不丢弃尾batch。最后小batch的负样本数较少，epoch loss按样本数加权。"
             "无scheduler/AMP。encoder沿用空间卷积max-norm=1，投影头无额外max-norm。", "",
             markdown_table(pd.DataFrame(curves)), "",
             "loss为每epoch的NT-Xent训练均值；以上仅描述损失变化，保留/停止仍由下游CV配对增益决定。", "",
             "## 匹配对照与微调", "",
             "两组均从相同seed创建新的随机分类头；SSL组仅覆盖encoder参数及BN运行统计量，"
             "随机组保留随机encoder。两组同结构、同输入、相同固定KFold(5,shuffle=True,random_state=42)、"
             "同每epoch样本顺序、同dropout随机seed；均重新训练，不复用此前结果。", "",
             "**两组都使用Adam：encoder lr=1e-4，head lr=1e-3，wd=0，batch16，100epoch，无早停，"
             "最终epoch评分。**没有把随机对照的encoder lr设为旧baseline的1e-3。"
             "微调无数据增强、无class weight/配额校正/AMP/scheduler；"
             "沿用空间max-norm=1和分类头max-norm=0.25。所有encoder参数均可更新。", "",
             "S006完整Run1+2为75条，S007缺Run2仅50条，其余各100条；不补造数据。"
             "每seed完成17被试×2组×(5折+全量源模型)=204次100epoch微调。", "",
             "## 逐被试结果", "", markdown_table(frame), "",
             f"CV提升{improved}个被试/seed，下降{declined}个，持平{len(frame)-improved-declined}个。", "",
             "## 预先固定判据", "",
             "SSL相对匹配随机初始化的17被试CV mean提升≥2.0个百分点保留；<1.0个百分点停止；"
             "1.0–2.0个百分点加入seed43整套预训练及匹配微调复核。Run3不参与判据。"
             "如果复核两seed平均仍在中间区间，报告未定，不继续加变体。", "", "**"+decision["verdict"]+"**", ""]
    if (OUTPUT/"verification.json").exists():
        check = json.loads((OUTPUT/"verification.json").read_text(encoding="utf-8"))
        lines.extend(["## 完整性", "", f"已核对{check['fine_tuning_checkpoints']}个下游检查点、"
                      f"{check['finite_fine_tuning_epoch_losses']}个有限微调epoch loss，"
                      f"以及{check['finite_pretrain_epoch_losses']}个有限预训练epoch loss；"
                      "保存参数和BN状态均有限。两组分类头初值一致，SSL初始化encoder与预训练产物完全一致，"
                      "折分与输入哈希匹配；核心源码未修改，测试集文件读取数为0。核对时没有再次评分Run3。", ""])
    lines.extend(["[配对结果](./ssl_compare.csv) · [汇总](./summary.csv) · [预训练loss完整曲线](./pretrain_loss_seed42.csv) · [编码器](./encoder.pt) · "
                  "[控制台](./console.log) · [检查点](./checkpoints/) · [CV冻结结论](./CV_decision_before_Run3.json)", ""])
    (OUTPUT/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print("SUMMARY\n"+summary.to_string(index=False),flush=True)
    print("PAIRED CV GAIN",decision["cv_gain_mean"],decision["verdict"],flush=True)


def verify():
    decision = json.loads((OUTPUT/"CV_decision_before_Run3.json").read_text(encoding="utf-8"))
    seen, fine_losses, pretrain_losses = set(),0,0
    for seed in decision["seeds"]:
        pretrained = load_encoder(seed)
        pretrain_losses += len(pretrained["history"])
        assert [h["epoch"] for h in pretrained["history"]] == list(range(1,201))
        assert all(h["n_examples"]==1795 and h["steps"]==15 for h in pretrained["history"])
        assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
                   for name,digest in pretrained["source_sha256"].items())
        full_pretrain = torch.load(OUTPUT/"checkpoints"/f"pretrain_seed{seed}_last.pt",map_location="cpu",weights_only=True)
        assert all(bool(torch.isfinite(v).all()) for v in full_pretrain["model"].values())
        expected_head = state_fingerprint(initialize_classifier(seed).classifier.state_dict())
        expected_random_encoder = state_fingerprint(encoder_state(initialize_classifier(seed)))
        configuration = json.loads((directory(seed)/"configuration.json").read_text(encoding="utf-8"))
        assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
                   for name,digest in configuration["protected_sha256"].items())
        entries = complete_entries(seed)
        for subject in discover_subjects(ROOT/"Training set"):
            pair = [e for e in entries if e["subject"]==subject]
            assert pair[0]["fingerprint"] == pair[1]["fingerprint"]
            for entry in pair:
                n = entry["source"]["train_n"]
                assert n == (75 if subject=="S006" else 50 if subject=="S007" else 100)
                for fold,(train,val) in zip(entry["folds"],cv_folds(n),strict=True):
                    assert fold["train_indices"]==train.tolist() and fold["val_indices"]==val.tolist()
                    assert len(set(fold["final_metrics"]["truth"]))==2
                for run in [*entry["folds"],entry["source"]]:
                    assert [h["epoch"] for h in run["history"]] == list(range(1,101))
                    assert np.isfinite([h["train_loss"] for h in run["history"]]).all()
                    assert run["initial_head_sha256"] == expected_head
                    expected_encoder = pretrained["encoder_sha256"] if entry["group"]=="ssl" else expected_random_encoder
                    assert run["initial_encoder_sha256"] == expected_encoder
                    assert run["encoder_lr"]==1e-4 and run["head_lr"]==1e-3 and run["weight_decay"]==0
                    path = OUTPUT/run["checkpoint"]
                    assert path not in seen
                    seen.add(path)
                    saved = torch.load(path,map_location="cpu",weights_only=True)
                    assert saved["version"]==VERSION and saved["seed"]==seed and saved["epochs"]==100
                    assert saved["weight_decay"]==0 and saved["encoder_lr"]==1e-4 and saved["head_lr"]==1e-3
                    assert all(bool(torch.isfinite(v).all()) for v in saved["last_state"].values())
                    count = sum(v.numel() for k,v in saved["last_state"].items()
                                if not k.endswith(("running_mean","running_var","num_batches_tracked")))
                    assert count==2482
                    fine_losses += len(run["history"])
                assert len(entry["run3_metrics"]["truth"])==10
    assert len(seen)==204*len(decision["seeds"])
    manifest = json.loads((OUTPUT/"pretrain_manifest.json").read_text(encoding="utf-8"))
    assert manifest["test_files_read"]==[] and manifest["class_targets_created"] is False
    audited_windows = pd.read_csv(ROOT/"reports/v6_input_audit/trial_windows.csv")
    for file in manifest["files"]:
        expected = audited_windows[audited_windows["file"].eq(file["file"]) & audited_windows["split"].ne("test")]
        assert expected[["onset","cue","start","stop"]].to_dict("records") == file["rows"]
    result = {"seeds":decision["seeds"],"fine_tuning_checkpoints":len(seen),
              "finite_fine_tuning_epoch_losses":fine_losses,"finite_pretrain_epoch_losses":pretrain_losses,
              "all_saved_states_finite":True,"identical_random_head_initialization":True,
              "same_input_and_fold_hashes":True,"matched_group_learning_rates":True,
              "all_fine_tuning_weight_decay_zero":True,"all_pretrain_targets_absent":True,
              "test_files_read":0,"Run3_labels_used_for_pretraining_or_selection":False,
              "Run3_rescored_during_verification":False,"pretrain_trials":1795,
              "all_unlabeled_window_rows_match_prior_audit":True,
              "pretraining_each_epoch_uses_all1795_trials":True}
    _save_json(OUTPUT/"verification.json",result)
    print("VERIFIED",result,flush=True)
    write_report(pd.read_csv(OUTPUT/"ssl_compare.csv"),decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(42,43),default=42)
    parser.add_argument("--subjects",nargs="+")
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--initialize-only",action="store_true")
    parser.add_argument("--freeze-only",action="store_true")
    parser.add_argument("--finalize-only",action="store_true")
    parser.add_argument("--verify-only",action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/"console.log").open("a",encoding="utf-8",buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout,handle)),contextlib.redirect_stderr(Transcript(sys.stderr,handle)):
            _prepare_runtime()
            pretrained,hashes = initialize(args.seed)
            if args.initialize_only:
                return
            if args.freeze_only:
                freeze(args.seed)
            elif args.finalize_only:
                finalize()
            elif args.verify_only:
                verify()
            else:
                for subject in (["S001"] if args.pilot else args.subjects or discover_subjects(ROOT/"Training set")):
                    run_subject(subject,args.seed,pretrained,pilot=args.pilot)
                print(f"WORKER DONE seed{args.seed}: no Run3 supervised labels accessed.",flush=True)
            assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in hashes.items())


if __name__=="__main__":
    main()
