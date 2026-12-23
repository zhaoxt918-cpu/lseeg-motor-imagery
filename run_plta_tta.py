"""Compare frozen seed42 A-band checkpoints with causal, label-free PLTA.

No source training is called. Labels leave the loader only for post-inference
scoring; evaluate.predict_trials never receives them. Settings are fixed before
the comparison and shared by both subjects, with no Run3-label-based selection.
"""

import argparse
import contextlib
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
import torch

from benchmark_training import state_fingerprint
from data_utils import extract_trials, load_run
from evaluate import PLTAConfig, ROOT, _save_json, predict_trials
from model import EEGNet
from preprocess import bandpass_filter, zscore_per_trial
from run_evaluation import Transcript


SUBJECTS = ("S011", "S001")
EXPECTED_BASELINE = {"S011": .375, "S001": .700}
SOURCE_DIRECTORY = ROOT / "reports" / "evaluation_protocol"


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_final_source(subject):
    """Read original 100-epoch final weights, never the best-validation state."""
    metadata = json.loads((SOURCE_DIRECTORY / f"{subject}_run3.json").read_text(encoding="utf-8"))
    record = next(run for run in metadata["runs"] if run["seed"] == 42)
    path = SOURCE_DIRECTORY / record["checkpoint"]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["subject"] != subject or checkpoint["epochs"] != 100:
        raise ValueError("Unexpected source checkpoint provenance.")
    model = EEGNet(**checkpoint["model_config"]).to("cuda")
    model.load_state_dict(checkpoint["last_state"], strict=True)
    model.eval()
    count = sum(value.numel() for value in model.parameters())
    if count != 2482:
        raise ValueError(f"Expected original 2482-parameter EEGNet, got {count}.")
    print(f"Source: {path.relative_to(ROOT)}, state=last_state, seed=42, epoch=100, params={count}")
    return model, path, record


def load_run3(subject):
    df, columns = load_run(ROOT / "Training set" / f"{subject}-003_eeg.csv")
    raw, labels, offsets = extract_trials(df, columns)
    X = zscore_per_trial(bandpass_filter(raw, low=8., high=30.))
    if X.shape != (10, 8, 1250) or not np.isfinite(X).all():
        raise ValueError(f"{subject}: unexpected Run3 EEG {X.shape} or nonfinite data.")
    print(f"Run3: X={X.shape}, finite=True; A-band=8-30Hz; no training data loaded")
    return X, labels, offsets


def score_after_inference(subject, labels, baseline, adapted):
    """This is the first point where predictions are combined with true labels."""
    before = baseline["probabilities"].argmax(axis=1)
    after = adapted["probabilities"].argmax(axis=1)
    wrong_to_right = np.flatnonzero((before != labels) & (after == labels)) + 1
    right_to_wrong = np.flatnonzero((before == labels) & (after != labels)) + 1
    summary = {"subject": subject, "seed": 42, "n_trials": len(labels),
               "baseline_ba": float(balanced_accuracy_score(labels, before)),
               "plta_ba": float(balanced_accuracy_score(labels, after)),
               "wrong_to_right": len(wrong_to_right), "right_to_wrong": len(right_to_wrong),
               "prediction_flips": int((before != after).sum()),
               "max_abs_probability_change": float(np.max(np.abs(adapted["probabilities"] - baseline["probabilities"]))),
               "steps": adapted["steps"], "all_finite": adapted["all_finite"]}
    summary["ba_difference"] = summary["plta_ba"] - summary["baseline_ba"]
    print(f"\n{subject} Run3 BA: baseline={summary['baseline_ba']:.8f}, PLTA={summary['plta_ba']:.8f}, "
          f"delta={summary['ba_difference']:+.8f}")
    print(f"True counts [0,1]={np.bincount(labels, minlength=2).tolist()}; "
          f"prediction counts: baseline={np.bincount(before, minlength=2).tolist()}, "
          f"PLTA={np.bincount(after, minlength=2).tolist()}")
    print(f"错变对 trial: {wrong_to_right.tolist()}; 对变错 trial: {right_to_wrong.tolist()}")
    rows = []
    for i, trace in enumerate(adapted["history"]):
        p, q = baseline["probabilities"][i], adapted["probabilities"][i]
        change = ("错变对" if before[i] != labels[i] and after[i] == labels[i] else
                  "对变错" if before[i] == labels[i] and after[i] != labels[i] else "不变")
        rows.append({"subject": subject, "trial": i + 1, "true_label": int(labels[i]),
                     "baseline_p0": float(p[0]), "baseline_p1": float(p[1]),
                     "online_pre_p0": trace["pre_p0"], "online_pre_p1": trace["pre_p1"],
                     "plta_p0": float(q[0]), "plta_p1": float(q[1]),
                     "baseline_prediction": int(before[i]), "plta_prediction": int(after[i]), "change": change})
    frame = pd.DataFrame(rows)
    print("\n逐 trial 概率：baseline=原模型；online_pre=前序适应后、本步更新前；plta=本步更新后")
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.8f}"))
    return summary, frame


def diagnose_bank(subject, summary, trace, predictions):
    weights = trace["confidence_weight"].to_numpy()
    counts = trace["bank_size"].tolist()
    notes = [f"FIFO 容量20，实际库大小={counts}；仅10个trial，整个过程未填满库。",
             f"当前样本置信度权重 min/median/max={weights.min():.6f}/{np.median(weights):.6f}/{weights.max():.6f}；"
             f"前5/后5均值={weights[:5].mean():.6f}/{weights[5:].mean():.6f}。",
             f"最后一步更新前库内预测0/1={int(trace.iloc[-1]['bank_predicted_0'])}/{int(trace.iloc[-1]['bank_predicted_1'])}；"
             f"库内平均 P(move)={trace.iloc[-1]['bank_marginal_p1']:.6f}。"]
    if subject == "S011" and summary["ba_difference"] < 0:
        harmed = predictions.loc[predictions["change"] == "对变错", "trial"].tolist()
        wrong = predictions["baseline_prediction"] != predictions["true_label"]
        wrong_weights = weights[wrong.to_numpy()]
        notes += [f"S011 BA下降，对变错trial={harmed}。",
                  "可能因素（机制解释，未做消融，不能据此认定因果）：小特征库早期统计不稳定，"
                  "以及置信度不能区分真实正确与错误，可能强化错误的高置信预测。",
                  f"原模型错误trial的校准权重={wrong_weights.tolist()}；真实标签只在此处事后关联。"]
    print("\n特征库与权重诊断：")
    for note in notes:
        print(note)
    return notes


def run_comparison(output):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no CPU fallback.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    protected = [ROOT / name for name in ("model.py", "preprocess.py", "data_utils.py")]
    source_hashes = {str(path): file_hash(path) for path in protected}
    config = PLTAConfig()
    print("GPU:", torch.cuda.get_device_name(0))
    print("PLTA-core 简化实现；不宣称逐公式复现原论文；无源训练、无标签调参。")
    print("固定推理配置:", json.dumps(asdict(config)))
    print("SGD(momentum=0, weight_decay=0); 1 step/trial; classifier only; model.eval(); BN/dropout frozen.")
    print("L = mean(w*H(p_bank)) - mean(w)*H(mean(p_bank)) + w_current*JS(p_clean,p_noisy).")
    print("bank_size=1 时关闭多样性项；w=1-H(相似邻居校准概率)/log(2)，停止梯度。")
    summaries, predictions, traces, records = [], [], [], {}
    for subject in SUBJECTS:
        print(f"\n{'=' * 24} {subject} {'=' * 24}")
        model, checkpoint_path, reference = load_final_source(subject)
        checkpoint_hash = file_hash(checkpoint_path)
        state_before = state_fingerprint(model.state_dict())
        X, y, offsets = load_run3(subject)
        # Only X enters inference. Labels are not available to either mode.
        baseline = predict_trials(model, X, mode="baseline")
        adapted = predict_trials(model, X, mode="plta", config=config)
        if not np.array_equal(baseline["probabilities"], adapted["baseline_probabilities"]):
            raise AssertionError("The two modes did not start from identical source predictions.")
        if state_before != state_fingerprint(model.state_dict()) or file_hash(checkpoint_path) != checkpoint_hash:
            raise AssertionError("Source model or checkpoint was changed.")
        summary, frame = score_after_inference(subject, y, baseline, adapted)
        if not np.isclose(summary["baseline_ba"], EXPECTED_BASELINE[subject], atol=1e-12, rtol=0):
            raise AssertionError(f"{subject}: baseline does not match the requested seed42 reference.")
        if not np.isclose(summary["baseline_ba"], reference["final_val_ba"], atol=1e-12, rtol=0):
            raise AssertionError("Saved source metadata mismatch.")
        trace = pd.DataFrame(adapted["history"])
        trace.insert(0, "subject", subject)
        if not np.isfinite(trace.select_dtypes(include=[np.number]).to_numpy()).all():
            raise FloatingPointError("Nonfinite adaptation trace.")
        if trace["steps"].sum() != len(X):
            raise AssertionError("Expected exactly one adaptation step per trial.")
        print("\n适应损失与特征库（diversity 从总损失中减去；总损失允许为负）：")
        columns = ["trial", "bank_size", "loss", "loss_information", "loss_conditional_entropy",
                   "loss_diversity", "loss_invariance", "confidence_weight", "grad_norm", "head_step_norm"]
        print(trace[columns].to_string(index=False, float_format=lambda v: f"{v:.10f}"))
        print("Changed state keys:", adapted["changed_state_keys"], "; source model/checkpoint unchanged=True")
        notes = diagnose_bank(subject, summary, trace, frame)
        summaries.append(summary)
        predictions.append(frame)
        traces.append(trace)
        records[subject] = {"checkpoint": str(checkpoint_path.relative_to(ROOT)), "checkpoint_sha256": checkpoint_hash,
                            "checkpoint_state": "last_state", "source_seed": 42, "source_epochs": 100,
                            "summary": summary, "changed_state_keys": adapted["changed_state_keys"],
                            "feature_dim": adapted["feature_dim"], "offsets": offsets, "notes": notes,
                            "source_unchanged": True}
    comparison = pd.DataFrame(summaries)
    comparison.to_csv(output / "comparison.csv", index=False, encoding="utf-8-sig")
    pd.concat(predictions, ignore_index=True).to_csv(output / "trial_predictions.csv", index=False, encoding="utf-8-sig")
    pd.concat(traces, ignore_index=True).to_csv(output / "adaptation_trace.csv", index=False, encoding="utf-8-sig")
    if any(file_hash(Path(path)) != value for path, value in source_hashes.items()):
        raise AssertionError("A protected source file was changed.")
    _save_json(output / "results.json", {"method": "PLTA-core simplified, classifier-only causal TTA",
                                        "paper": "https://doi.org/10.1016/j.asoc.2026.115150",
                                        "config": asdict(config), "source_training_called": False,
                                        "adaptation_label_argument": False, "subjects": records,
                                        "protected_source_sha256": source_hashes, "all_finite": True})
    print("\n最终对比：\n" + comparison.to_string(index=False, float_format=lambda v: f"{v:.8f}"))
    print("All loss/gradients/states/probabilities finite=True; source files and checkpoints unchanged=True.")
    print("Saved:", output)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "plta_tta")
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "console.txt").open("w", encoding="utf-8") as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout, handle)):
            run_comparison(output)


if __name__ == "__main__":
    main()
