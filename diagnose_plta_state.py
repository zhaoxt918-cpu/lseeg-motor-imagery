"""Read-only source diagnostics for S011 PLTA internals and two controls.

Runtime overrides are confined to model copies and PLTAConfig instances. The
default and lr100 replay are checked against evaluate.predict_trials, including
every original trace field. No source training or source-file edits are made.
Labels are passed only to the final scoring function, after all three streams.
"""

from collections import deque
import contextlib
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
import torch
from torch import nn
from torch.nn import functional as F

from benchmark_training import state_fingerprint
from evaluate import (PLTAConfig, ROOT, _save_json, _tta_confidence, _tta_entropy,
                      _tta_finite, _tta_objective, predict_trials)
from run_evaluation import Transcript
from run_plta_tta import file_hash, load_final_source, load_run3


OUTPUT = ROOT / "reports" / "plta_state_diagnostics"


@torch.no_grad()
def bank_statistics(features):
    """Variance is across trials per feature, ddof=0; bank includes current."""
    mean = features.mean(dim=0)
    variance = features.var(dim=0, unbiased=False)
    return {"feature_mean_l2": mean.norm().item(), "feature_current_l2": features[-1].norm().item(),
            "feature_variance_mean": variance.mean().item(), "feature_variance_min": variance.min().item(),
            "feature_variance_max": variance.max().item(), "feature_variance_sum": variance.sum().item(),
            "feature_current_mean_cosine": F.cosine_similarity(features[-1:], mean[None], dim=1).item()}


def flattened_gradient(term, parameters):
    gradients = torch.autograd.grad(term, parameters, retain_graph=True)
    return torch.cat([value.detach().flatten() for value in gradients])


def loss_diagnostics(model, features, noisy, config):
    """Measure raw/weighted terms and component gradients without modifying .grad."""
    parameters = tuple(model.classifier.parameters())
    probabilities = model.classifier(features).softmax(dim=-1)
    noisy_probabilities = model.classifier(noisy).softmax(dim=-1)
    _, weights = _tta_confidence(features, probabilities, config)
    entropy = _tta_entropy(probabilities)
    marginal_entropy = _tta_entropy(probabilities.mean(dim=0))
    raw_diversity = marginal_entropy if len(features) > 1 else marginal_entropy * 0
    weighted_conditional = (weights * entropy).mean()
    weighted_diversity = weights.mean() * raw_diversity
    information = weighted_conditional - weighted_diversity
    current = probabilities[-1:]
    mixture = (current + noisy_probabilities) / 2
    js = (.5 * ((current * (current.clamp_min(1e-8).log() - mixture.clamp_min(1e-8).log())).sum()
                + (noisy_probabilities * (noisy_probabilities.clamp_min(1e-8).log()
                                         - mixture.clamp_min(1e-8).log())).sum())).clamp_min(0)
    perturbation = config.consistency_weight * weights[-1] * js
    conditional_grad = flattened_gradient(weighted_conditional, parameters)
    diversity_grad = flattened_gradient(weighted_diversity, parameters)
    information_grad = flattened_gradient(information, parameters)
    perturbation_grad = flattened_gradient(perturbation, parameters)
    _tta_finite((conditional_grad, diversity_grad, information_grad, perturbation_grad), "component gradients")
    return {"raw_conditional_entropy": entropy.mean().item(), "raw_diversity_entropy": raw_diversity.item(),
            "raw_information": (entropy.mean() - raw_diversity).item(),
            "weighted_information": information.item(), "raw_perturbation_js": js.item(),
            "confidence_weighted_perturbation": (weights[-1] * js).item(),
            "weighted_perturbation": perturbation.item(),
            "conditional_grad_norm": conditional_grad.norm().item(),
            "diversity_grad_norm": diversity_grad.norm().item(),
            "information_grad_norm": information_grad.norm().item(),
            "perturbation_grad_norm": perturbation_grad.norm().item()}


@torch.no_grad()
def update_running_statistics(model, values, trial):
    """One clean forward in BN train mode; inference then uses updated EMA stats.

    Dropout stays in eval. BN affine and convolution parameters remain frozen.
    No noisy forward updates statistics. Stored old bank features are retained,
    as in default PLTA, even though current BN statistics can change over time.
    """
    modules = [(name, module) for name, module in model.named_modules() if isinstance(module, nn.BatchNorm2d)]
    before = {name: (module.running_mean.clone(), module.running_var.clone(),
                     int(module.num_batches_tracked)) for name, module in modules}
    for _, module in modules:
        module.train()
    try:
        model.block2(model.block1(values))
    finally:
        model.eval()
    rows = []
    for name, module in modules:
        mean, variance, count = before[name]
        if int(module.num_batches_tracked) != count + 1:
            raise AssertionError("Expected one BN running-stat update per clean trial.")
        rows.append({"trial": trial, "layer": name, "momentum": module.momentum, "eps": module.eps,
                     "count_before": count, "count_after": int(module.num_batches_tracked),
                     "running_mean_delta_l2": (module.running_mean - mean).norm().item(),
                     "running_var_delta_l2": (module.running_var - variance).norm().item()})
    return rows


def diagnostic_replay(source, X, config, *, update_bn=False):
    """Causal unlabeled diagnostic replay; identical to default except BN control."""
    model = deepcopy(source).eval().requires_grad_(False)
    model.classifier.requires_grad_(True)
    device = next(model.parameters()).device
    initial = {name: value.detach().clone() for name, value in model.state_dict().items()}
    parameters = tuple(model.classifier.parameters())
    optimizer = torch.optim.SGD(parameters, lr=config.lr, momentum=0, weight_decay=0)
    generator = torch.Generator(device=device).manual_seed(config.seed)
    optimized_ids = {id(value) for group in optimizer.param_groups for value in group["params"]}
    optimized = {name: value.numel() for name, value in model.named_parameters() if id(value) in optimized_ids}
    if set(optimized) != {"classifier.weight", "classifier.bias"}:
        raise AssertionError("Unexpected optimizer parameters.")
    print("Optimizer parameters:", optimized, "total=", sum(optimized.values()))
    print("requires_grad=True:", [name for name, value in model.named_parameters() if value.requires_grad])
    print("SGD param groups:", [{key: value for key, value in group.items() if key != "params"}
                                for group in optimizer.param_groups])
    bank, rows, bn_rows, predictions = deque(maxlen=config.bank_size), [], [], []
    with torch.enable_grad():
        for index, trial in enumerate(X):
            values = torch.as_tensor(trial, device=device)[None, None]
            with torch.no_grad():
                prior_bn = model(values).softmax(-1)[0]
                if update_bn:
                    bn_rows.extend(update_running_statistics(model, values, index + 1))
                noise = torch.randn(values.shape, dtype=values.dtype, device=device, generator=generator)
                clean = model.block2(model.block1(values)).flatten(1)
                noisy = model.block2(model.block1(values + config.noise_std * noise)).flatten(1)
                pre_logits = model.classifier(clean)
                pre = pre_logits.softmax(-1)[0]
                before = [value.detach().clone() for value in parameters]
            bank.append(clean.detach().clone())
            features = torch.cat(list(bank), dim=0)
            stats = bank_statistics(features)
            optimizer.zero_grad(set_to_none=True)
            loss, details = _tta_objective(model, features, noisy, config)
            component_details = loss_diagnostics(model, features, noisy, config)
            np.testing.assert_allclose(component_details["weighted_information"], details["loss_information"], rtol=0, atol=1e-8)
            np.testing.assert_allclose(component_details["weighted_perturbation"],
                                       config.consistency_weight * details["loss_invariance"], rtol=0, atol=1e-8)
            loss.backward()
            gradients = [value.grad.detach().clone() for value in parameters]
            _tta_finite(gradients, "diagnostic gradients")
            grad_norm = torch.cat([value.flatten() for value in gradients]).norm().item()
            optimizer.step()
            _tta_finite(model.state_dict().values(), "diagnostic state")
            with torch.no_grad():
                post_logits = model.classifier(clean)
                post = post_logits.softmax(-1)[0]
                delta = [value - old for value, old in zip(parameters, before)]
                head_delta = torch.cat([value.flatten() for value in delta]).norm().item()
                for value, old, gradient in zip(parameters, before, gradients):
                    torch.testing.assert_close(value, old - config.lr * gradient, rtol=0, atol=3e-8)
                sgd_error = max((change + config.lr * gradient).abs().max().item()
                                for change, gradient in zip(delta, gradients))
            original_fields = {"trial": index + 1, "bank_size": len(bank),
                               "bank_first_trial": max(1, index + 2 - config.bank_size),
                               "bank_last_trial": index + 1, "steps": 1,
                               "pre_p0": pre[0].item(), "pre_p1": pre[1].item(),
                               "post_p0": post[0].item(), "post_p1": post[1].item(),
                               "grad_norm": grad_norm, "head_step_norm": head_delta, **details}
            rows.append({**original_fields, **stats, **component_details,
                         "weight_l2_before": before[0].norm().item(), "weight_l2_after": parameters[0].detach().norm().item(),
                         "weight_delta_l2": delta[0].norm().item(), "bias_delta_l2": delta[1].norm().item(),
                         "weight_grad_norm": gradients[0].norm().item(), "bias_grad_norm": gradients[1].norm().item(),
                         "relative_weight_update": (delta[0].norm() / before[0].norm()).item(),
                         "sgd_equation_max_error": sgd_error,
                         "pre_bn_p0": prior_bn[0].item(), "pre_bn_p1": prior_bn[1].item(),
                         "step_dp0": (post[0] - pre[0]).item(), "step_dp1": (post[1] - pre[1]).item(),
                         "bn_dp1": (pre[1] - prior_bn[1]).item(),
                         "pre_logit_margin": (pre_logits[0, 1] - pre_logits[0, 0]).item(),
                         "post_logit_margin": (post_logits[0, 1] - post_logits[0, 0]).item()})
            predictions.append(post.cpu().numpy())
    changed = [name for name, value in model.state_dict().items() if not torch.equal(value, initial[name])]
    allowed = {"classifier.weight", "classifier.bias"}
    bn_layers = [name for name, module in model.named_modules() if isinstance(module, nn.BatchNorm2d)]
    if update_bn:
        allowed |= {f"{name}.{buffer}" for name in bn_layers
                    for buffer in ("running_mean", "running_var", "num_batches_tracked")}
    if not set(changed).issubset(allowed):
        raise AssertionError(f"Unexpected state modifications: {set(changed) - allowed}")
    for name in bn_layers:
        actual = model.state_dict()[name + ".num_batches_tracked"]
        expected = initial[name + ".num_batches_tracked"] + (len(X) if update_bn else 0)
        if not torch.equal(actual, expected):
            raise AssertionError("Unexpected BN forward/update count.")
    frame = pd.DataFrame(rows)
    if not np.isfinite(frame.select_dtypes(include=[np.number]).to_numpy()).all():
        raise FloatingPointError("Nonfinite diagnostic output.")
    return {"probabilities": np.stack(predictions), "trace": frame, "bn_trace": pd.DataFrame(bn_rows),
            "changed_state_keys": changed, "optimized_parameters": optimized}


def verify_replay(source, X, config, replay):
    """Check diagnostic observation did not alter actual PLTA's trajectory."""
    actual = predict_trials(source, X, mode="plta", config=config)
    np.testing.assert_array_equal(replay["probabilities"], actual["probabilities"])
    frame = replay["trace"]
    for index, record in enumerate(actual["history"]):
        for key, value in record.items():
            if frame.iloc[index][key] != value:
                raise AssertionError(f"Replay diverged: trial={index + 1}, field={key}")
    if replay["changed_state_keys"] != actual["changed_state_keys"]:
        raise AssertionError("Replay modified different parameters.")
    return True


def print_trace(name, run):
    frame = run["trace"]
    print(f"\n{name}：更新前损失，raw=未加置信度权重；weighted=加权后")
    columns = ["trial", "bank_size", "raw_information", "weighted_information", "raw_perturbation_js",
               "confidence_weight", "weighted_perturbation", "loss"]
    print(frame[columns].to_string(index=False, float_format=lambda v: f"{v:.10e}"))
    print("\n信息项拆分与梯度：weighted IM = weighted conditional - weighted diversity")
    columns = ["trial", "raw_conditional_entropy", "raw_diversity_entropy", "loss_conditional_entropy", "loss_diversity",
               "bank_weight_mean", "conditional_grad_norm", "diversity_grad_norm", "information_grad_norm", "perturbation_grad_norm"]
    print(frame[columns].to_string(index=False, float_format=lambda v: f"{v:.10e}"))
    print("\n分类头权重矩阵的 L2 范数（bias另计）；head_step_norm包含weight和bias")
    columns = ["trial", "weight_l2_before", "weight_l2_after", "weight_delta_l2", "bias_delta_l2", "grad_norm",
               "head_step_norm", "relative_weight_update", "sgd_equation_max_error"]
    print(frame[columns].to_string(index=False, float_format=lambda v: f"{v:.10e}"))
    print("\n逐trial概率变化：pre_bn=本次BN更新前；pre=分类头更新前；post=分类头更新后")
    columns = ["trial", "pre_bn_p0", "pre_bn_p1", "pre_p0", "pre_p1", "post_p0", "post_p1", "bn_dp1", "step_dp0", "step_dp1"]
    print(frame[columns].to_string(index=False, float_format=lambda v: f"{v:.10f}"))
    print("\n特征库统计：含当前trial，624维；var沿trial轴、ddof=0，mean/min/max为624维方差的汇总")
    columns = ["trial", "bank_size", "feature_mean_l2", "feature_variance_mean", "feature_variance_min",
               "feature_variance_max", "feature_variance_sum", "feature_current_mean_cosine"]
    print(frame[columns].to_string(index=False, float_format=lambda v: f"{v:.10f}"))
    if len(run["bn_trace"]):
        print("\nBN running stats 更新记录（每层每trial一次）：")
        print(run["bn_trace"].to_string(index=False, float_format=lambda v: f"{v:.10f}"))
    print("Changed state keys:", run["changed_state_keys"])


def score_completed_streams(baseline, runs, y):
    """True labels first enter the diagnostic computation here, after inference."""
    reference = baseline.argmax(axis=1)
    baseline_ba = float(balanced_accuracy_score(y, reference))
    if baseline_ba != .375:
        raise AssertionError("S011 seed42 source BA must reproduce 0.375.")
    rows, predictions = [], []
    for name, run in runs.items():
        probability = run["probabilities"]
        predicted = probability.argmax(axis=1)
        trace = run["trace"]
        row = {"mode": name, "lr": .1 if name == "lr100" else .001,
               "bn_running_stats_update": name == "bn_stats", "baseline_ba": baseline_ba,
               "ba": float(balanced_accuracy_score(y, predicted)),
               "max_abs_probability_change_vs_source": float(np.abs(probability - baseline).max()),
               "max_abs_probability_change_one_step": float(trace[["step_dp0", "step_dp1"]].abs().to_numpy().max()),
               "prediction_flips_vs_source": int((predicted != reference).sum()),
               "wrong_to_right": int(((reference != y) & (predicted == y)).sum()),
               "right_to_wrong": int(((reference == y) & (predicted != y)).sum()),
               "predicted_0": int((predicted == 0).sum()), "predicted_1": int((predicted == 1).sum()),
               "all_finite": True}
        rows.append(row)
        for index in range(len(y)):
            predictions.append({"mode": name, "trial": index + 1, "true_label": int(y[index]),
                                "baseline_p0": float(baseline[index, 0]), "baseline_p1": float(baseline[index, 1]),
                                "post_p0": float(probability[index, 0]), "post_p1": float(probability[index, 1]),
                                "baseline_prediction": int(reference[index]), "prediction": int(predicted[index])})
    return pd.DataFrame(rows), pd.DataFrame(predictions)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "console.txt").open("w", encoding="utf-8") as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout, handle)):
            run_diagnostics()


def run_diagnostics():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    protected = [ROOT / name for name in ("evaluate.py", "data_utils.py", "preprocess.py", "model.py")]
    protected_hashes = {str(path): file_hash(path) for path in protected}
    source, checkpoint, _ = load_final_source("S011")
    checkpoint_hash = file_hash(checkpoint)
    initial_source = state_fingerprint(source.state_dict())
    X, y, _ = load_run3("S011")
    print("GPU:", torch.cuda.get_device_name(0))
    print("默认PLTA配置:", asdict(PLTAConfig()))
    print("每trial: 1次SGD step；momentum=0, weight_decay=0；无max-norm投影、无梯度裁剪、无scheduler。")
    print("外层损失系数: IM=1，PI=1；IM内部条件熵系数+1，多样性熵系数-1。")
    print("IM=mean(w_i*H(p_i))-mean(w_i)*H(mean(p_i))；PI=w_current*JS(p_clean,p_noise)。")
    print("w_i=1-H(邻居校准概率)/log(2)，停止梯度；bank=1时多样性项关闭。")
    print("特征库容量20，实际按trial从1增至10；特征624维，含当前trial，不刷新历史特征。")
    baseline = predict_trials(source, X, mode="baseline")["probabilities"]
    runs, checks = {}, {}
    for name, config, bn in (("default", PLTAConfig(), False),
                             ("lr100", replace(PLTAConfig(), lr=.1), False),
                             ("bn_stats", PLTAConfig(), True)):
        print(f"\n{'=' * 20} {name}: lr={config.lr}, BN stats update={bn} {'=' * 20}")
        if bn:
            print("每个干净trial临时启用3层BN的train状态并前向一次；随后eval计算clean/noisy特征与预测。")
            print("BN affine与卷积权重固定，Dropout关闭，分类头仍按默认一步更新。")
        run = diagnostic_replay(source, X, config, update_bn=bn)
        if not bn:
            checks[name + "_matches_actual_predict_trials_bitwise"] = verify_replay(source, X, config, run)
        print_trace(name, run)
        runs[name] = run
        run["trace"].to_csv(OUTPUT / f"{name}_trace.csv", index=False, encoding="utf-8-sig")
        if bn:
            run["bn_trace"].to_csv(OUTPUT / "bn_running_stats.csv", index=False, encoding="utf-8-sig")
    # All unlabeled updates have finished. Only now associate y with predictions.
    comparison, predictions = score_completed_streams(baseline, runs, y)
    comparison.to_csv(OUTPUT / "comparison.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(OUTPUT / "trial_predictions.csv", index=False, encoding="utf-8-sig")
    print("\n对照实验汇总（每组均从同一原始checkpoint重新开始）：")
    print(comparison.to_string(index=False, float_format=lambda v: f"{v:.10f}"))
    print("\n三组逐trial概率及真实标签（仅事后评分）：")
    print(predictions.to_string(index=False, float_format=lambda v: f"{v:.10f}"))
    default = runs["default"]["trace"]
    facts = {"source_min_abs_probability_distance_to_boundary": float(np.abs(baseline[:, 1] - .5).min()),
             "default_weight_grad_norm_minmax": [float(default["weight_grad_norm"].min()), float(default["weight_grad_norm"].max())],
             "default_head_grad_norm_minmax": [float(default["grad_norm"].min()), float(default["grad_norm"].max())],
             "default_head_step_norm_minmax": [float(default["head_step_norm"].min()), float(default["head_step_norm"].max())],
             "default_confidence_weight_minmax": [float(default["confidence_weight"].min()), float(default["confidence_weight"].max())],
             "default_bank_mean_weight_minmax": [float(default["bank_weight_mean"].min()), float(default["bank_weight_mean"].max())],
             "default_perturbation_grad_norm_minmax": [float(default["perturbation_grad_norm"].min()), float(default["perturbation_grad_norm"].max())],
             "default_information_grad_norm_minmax": [float(default["information_grad_norm"].min()), float(default["information_grad_norm"].max())]}
    print("\n测得的数值范围：", facts)
    checks.update(source_state_unchanged=initial_source == state_fingerprint(source.state_dict()),
                  source_checkpoint_unchanged=checkpoint_hash == file_hash(checkpoint),
                  protected_source_files_unchanged=all(file_hash(Path(path)) == value for path, value in protected_hashes.items()),
                  default_config_unchanged=PLTAConfig().lr == .001,
                  exactly_one_step_per_trial=all(run["trace"]["steps"].eq(1).all() for run in runs.values()),
                  all_numbers_finite=all(np.isfinite(run["trace"].select_dtypes(include=[np.number]).to_numpy()).all()
                                         for run in runs.values()))
    checks = {key: bool(value) for key, value in checks.items()}
    if not all(checks.values()):
        raise AssertionError(checks)
    print("\n验证：", checks)
    _save_json(OUTPUT / "results.json", {"subject": "S011", "source_seed": 42, "source_state": "last_state",
                                        "source_checkpoint_sha256": checkpoint_hash, "default_config": asdict(PLTAConfig()),
                                        "bn_protocol": "One clean BN-train forward per trial, then eval-mode features/predictions; affine frozen",
                                        "bn_stats_updates_per_layer": 10, "comparison": comparison.to_dict("records"),
                                        "facts": facts, "verification": checks, "protected_source_sha256": protected_hashes,
                                        "changed_state_keys": {name: run["changed_state_keys"] for name, run in runs.items()}})
    print("已保存:", OUTPUT)


if __name__ == "__main__":
    main()
