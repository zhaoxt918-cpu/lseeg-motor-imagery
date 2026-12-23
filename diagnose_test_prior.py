"""No-training A/B/C x five-seed test predictions and Run3 quota diagnostics."""

import contextlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
import torch

from data_utils import load_run, extract_trials, extract_test_trials
from evaluate import ROOT, _save_json
from model import EEGNet
from preprocess import bandpass_filter, zscore_per_trial
from run_evaluation import Transcript
from test_load_all_subjects import discover_subjects


OUTPUT = ROOT / "reports" / "dl_input_ablation" / "prior_diagnostic"
BANDS = {"A": (8., 30.), "B": (4., 40.), "C": (8., 15.)}
SEEDS = (42, 43, 44, 45, 46)
DATA_URL = "https://www.kaggle.com/competitions/low-cost-motor-imagery-decoding-for-rehab/data"


@torch.inference_mode()
def probabilities(model, X):
    rows = []
    for start in range(0, len(X), 16):
        logits = model(torch.from_numpy(X[start:start + 16]).unsqueeze(1).to("cuda"))
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Nonfinite inference logits.")
        rows.extend(logits.softmax(-1)[:, 1].cpu().tolist())
    return np.asarray(rows, dtype=np.float64)


def quota_prediction(p, k):
    prediction = np.zeros(len(p), dtype=np.int64)
    prediction[np.argsort(-p, kind="stable")[:k]] = 1
    return prediction


def agreement(predictions):
    n = len(predictions)
    moves = predictions.sum(axis=0)
    pairs = (moves * (moves - 1) + (n - moves) * (n - moves - 1)) / (n * (n - 1))
    return {"pairwise_agreement": float(pairs.mean()), "unanimous_fraction": float(((moves == 0) | (moves == n)).mean()),
            "majority_agreement": float((np.maximum(moves, n - moves) / n).mean())}


def run():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    started = time.perf_counter()
    summaries, counts, scores, all_predictions = [], [], [], []
    for subject in discover_subjects(ROOT / "Training set"):
        if time.perf_counter() - started > 15 * 60:
            raise RuntimeError("No-training diagnostic time budget exceeded.")
        df, channels = load_run(ROOT / "Single subject test set" / f"{subject}_test.csv")
        raw_test = extract_test_trials(df, channels)
        df, channels = load_run(ROOT / "Training set" / f"{subject}-003_eeg.csv")
        raw_run3, truth, _ = extract_trials(df, channels)
        test_probabilities, run3_probabilities = [], []
        if len(raw_test) != 40 or len(truth) != 10:
            raise AssertionError("Unexpected test/Run3 trial count.")
        for band, (low, high) in BANDS.items():
            test = zscore_per_trial(bandpass_filter(raw_test, low, high))
            run3 = zscore_per_trial(bandpass_filter(raw_run3, low, high))
            for seed in SEEDS:
                path = ROOT / "reports" / "filter_band_experiment" / band / "checkpoints" / f"{subject}_{band}_run3_seed{seed}.pt"
                saved = torch.load(path, map_location="cpu", weights_only=True)
                model = EEGNet(**saved["model_config"]).to("cuda").eval()
                model.load_state_dict(saved["last_state"], strict=True)
                p_test, p_run3 = probabilities(model, test), probabilities(model, run3)
                test_probabilities.append(p_test)
                run3_probabilities.append(p_run3)
                counts.append({"subject": subject, "model": f"{band}_seed{seed}", "move_n": int((p_test > .5).sum()),
                               "test_n": len(p_test)})
                del model
        P = np.stack(test_probabilities)
        R = np.stack(run3_probabilities)
        prediction = (P > .5).astype(np.int64)
        all_predictions.append(prediction)
        summaries.append({"subject": subject, "test_n": 40, "mean_move_n_15": float(prediction.sum(axis=1).mean()),
                          "ensemble_move_n": int((P.mean(axis=0) > .5).sum()), "run3_true_move_n": int(truth.sum()),
                          "test_move_n_if_official_full_run_balanced": int(25 - truth.sum()), **agreement(prediction)})
        labels = [f"{band}_seed{seed}" for band in BANDS for seed in SEEDS] + ["ensemble15"]
        for name, p in zip(labels, [*R, R.mean(axis=0)]):
            for mode, predicted in (("argmax", (p > .5).astype(np.int64)),
                                    ("true_count_quota", quota_prediction(p, int(truth.sum()))),
                                    ("quota_5", quota_prediction(p, 5))):
                scores.append({"subject": subject, "model": name, "mode": mode, "true_move_n": int(truth.sum()),
                               "pred_move_n": int(predicted.sum()), "accuracy": float(accuracy_score(truth, predicted)),
                               "ba": float(balanced_accuracy_score(truth, predicted))})
        np.savez_compressed(OUTPUT / f"{subject}_probabilities.npz", test_p_move=P, run3_p_move=R, run3_truth=truth)
        print("TEST PRIOR", summaries[-1], flush=True)
    subjects = pd.DataFrame(summaries)
    subjects.to_csv(OUTPUT / "test_subject_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(counts).to_csv(OUTPUT / "test_model_counts.csv", index=False, encoding="utf-8-sig")
    score_frame = pd.DataFrame(scores)
    score_frame.to_csv(OUTPUT / "run3_threshold_controls.csv", index=False, encoding="utf-8-sig")
    combined = np.concatenate(all_predictions, axis=1)
    controls = score_frame.assign(group=np.where(score_frame["model"].eq("ensemble15"), "ensemble15", "individual15"))
    controls = controls.groupby(["group", "mode"])[["accuracy", "ba"]].mean().reset_index()
    controls.to_csv(OUTPUT / "threshold_summary.csv", index=False, encoding="utf-8-sig")
    details = {"official_data_url": DATA_URL, "official_full_run_n": 50, "official_full_run_class_counts": [25, 25],
               "official_test_fraction": .8, "official_test_40_direct_20_20_statement_found": False,
               "independent_sample_submission_found": False,
               "sample_status": "Local project and official 67-file explorer have no separate sample_submission; not read as ground truth.",
               "test_true_ratio_observed": False,
               "conditional_prior_assumption": "Official full Run3 is 25/25 and provided Run3(10)+test(40) exhaust it without overlap",
               "conditional_test_move_ratio": float(subjects["test_move_n_if_official_full_run_balanced"].sum() / 680),
               "predicted_move_ratio_mean_15": float(combined.mean()),
               "predicted_move_ratio_ensemble": float(subjects["ensemble_move_n"].sum() / 680),
               "n_test_trials": combined.shape[1], "models_per_subject": 15, "subject_checkpoints_loaded": len(counts),
               "agreement": agreement(combined), "threshold_summary": controls.to_dict("records"),
               "seconds": time.perf_counter() - started, "training_calls": 0}
    _save_json(OUTPUT / "results.json", details)
    print("\n每个被试预测move数与一致率\n" + subjects.to_string(index=False), flush=True)
    print("\nRun3阈值对照\n" + controls.to_string(index=False), flush=True)
    print("\n总体统计", details, flush=True)
    ensemble = controls.loc[controls["group"].eq("ensemble15")].set_index("mode")
    gain = ensemble.loc["true_count_quota", "accuracy"] - ensemble.loc["argmax", "accuracy"]
    sentence = (f"测试集真实标签不可见；按官方完整Run3均衡且两段互补的描述推得move占{details['conditional_test_move_ratio']:.2%}、"
                f"接近50/50，15模型平均预测move占{details['predicted_move_ratio_mean_15']:.2%}，"
                f"已知真实数量的配额对照在Run3上使15模型概率集成accuracy变化{gain*100:+.2f}个百分点，不能直接视为测试集收益。")
    (OUTPUT / "conclusion.txt").write_text(sentence + "\n", encoding="utf-8")
    print("\n结论：" + sentence, flush=True)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "console.log").open("w", encoding="utf-8", buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout, handle)):
            run()
