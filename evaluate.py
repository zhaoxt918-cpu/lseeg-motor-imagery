"""Reusable final-epoch evaluation and optional unlabeled PLTA-core inference.

Run3: Run1+Run2 train, Run3 evaluates; seeds control initialization, batch
orders and dropout. CV: KFold(shuffle=True, random_state=42), Run1+Run2 only,
training seed 42 for every fold. Fixed epoch budgets, without early stopping.
The existing verified training routine retains its optimizer and model defaults.
Importing this module does not load data, initialize CUDA, train, or write files.
predict_trials adds an isolated classifier-only online inference mode; existing
source training functions and their defaults are unchanged.
"""

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import inspect
import json
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import torch
from torch.nn import functional as F

from benchmark_training import BATCH_SIZE, LEARNING_RATE, load_data
from diagnose_training import seed_run, train_diagnostic
from model import EEGNet
from test_load_all_subjects import discover_subjects


ROOT = Path(__file__).resolve().parent
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
CV_SEED = 42


def protocol_config():
    """Describe the unchanged baseline; no training hyperparameter overrides."""
    return {"model": {name: value.default for name, value in inspect.signature(EEGNet).parameters.items()},
            "chans": 8, "optimizer": "Adam", "lr": LEARNING_RATE, "weight_decay": 0,
            "betas": [.9, .999], "eps": 1e-8, "batch_size": BATCH_SIZE,
            "loss": "CrossEntropyLoss", "class_weights": None, "scheduler": None,
            "early_stopping": False, "reported_state": "final_epoch", "AMP": False,
            "std_ddof": 1, "cv_split": "KFold(shuffle=True)", "cv_split_seed": CV_SEED,
            "cv_training_seed": CV_SEED, "cv_data": "Run1+Run2 only; Run3 excluded",
            "preprocessing": "per-trial 8-30 Hz bandpass, then per-trial/channel z-score"}


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _validate_seeds(seeds):
    seeds = tuple(seeds)
    if len(seeds) < 2:
        raise ValueError("At least two distinct seeds are required for sample standard deviation (ddof=1).")
    if any(isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2 ** 32 for seed in seeds):
        raise ValueError("Seeds must be integers in [0, 2**32).")
    seeds = tuple(int(seed) for seed in seeds)
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be distinct.")
    return seeds


def _prepare_runtime():
    expected_model = {"time_points": 1250, "num_classes": 2, "F1": 8, "D": 2,
                      "F2": 16, "kernel_length": 64, "dropout": .5}
    if BATCH_SIZE != 16 or LEARNING_RATE != 1e-3 or protocol_config()["model"] != expected_model:
        raise RuntimeError("Baseline defaults changed; refusing to silently change the frozen evaluation protocol.")
    adam_defaults = inspect.signature(torch.optim.Adam).parameters
    for name, expected in (("betas", (.9, .999)), ("eps", 1e-8), ("weight_decay", 0), ("amsgrad", False)):
        if adam_defaults[name].default != expected:
            raise RuntimeError(f"Adam {name} default changed from the frozen protocol.")
    if not torch.cuda.is_available():
        raise RuntimeError("Evaluation requires a CUDA GPU; CPU fallback is disabled.")
    torch.set_num_threads(min(4, torch.get_num_threads()))


def _output_directory(output_dir, epochs):
    directory = Path(output_dir) if output_dir is not None else ROOT / "reports" / "evaluation" / f"epochs{epochs}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory.resolve()


def _save_json(path, value):
    """Keep completed runs readable if execution is interrupted during a write."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _load_subject_data(subject_id, output_dir):
    subjects = discover_subjects(ROOT / "Training set")
    if subject_id not in subjects:
        raise ValueError(f"Unknown subject {subject_id!r}; actual subjects: {subjects}")
    data = load_data(subject_id, output_dir)
    for split, (X, y) in zip(("train", "Run3"), (data[:2], data[2:])):
        if X.ndim != 3 or X.shape[1:] != (8, 1250) or y.shape != (len(X),) or len(X) == 0:
            raise ValueError(f"{subject_id} {split}: expected nonempty (n,8,1250) and matching labels.")
        if X.dtype != np.float32 or y.dtype != np.int64 or not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError(f"{subject_id} {split}: expected finite float32 EEG and int64 labels.")
        if set(np.unique(y)) != {0, 1}:
            raise ValueError(f"{subject_id} {split}: binary BA requires both true classes 0 and 1.")
        print(f"{subject_id} {split}: X.shape={X.shape}, labels={np.bincount(y, minlength=2).tolist()}, isfinite=True", flush=True)
    return data


def _train_run(subject_id, data, seed, epochs, tag, output_dir):
    """Delegate to the previously verified baseline and verify the full budget."""
    seed_run(seed)
    model = EEGNet()
    state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    del model
    result = train_diagnostic(subject_id, data, epochs, tag, state, output_dir, seed=seed)
    losses = [record["train_loss"] for record in result["history"]]
    if len(losses) != epochs or not np.isfinite(losses).all() or not result["all_finite"]:
        raise FloatingPointError(f"{subject_id} {tag}: incomplete budget or non-finite loss.")
    if not np.isfinite(result["final_val_ba"]) or not 0 <= result["final_val_ba"] <= 1:
        raise FloatingPointError(f"{subject_id} {tag}: invalid final BA.")
    return result


def evaluate_subject(subject_id, seeds=DEFAULT_SEEDS, epochs=100, *, output_dir=None):
    """Train each seed from scratch; return seed_bas, mean/std/min/max and runs.

    seeds may contain any >=2 distinct seeds; the default immutable tuple holds
    42..46. std_ba is the sample standard deviation (ddof=1). All reported BAs
    use final weights, regardless of the saved best validation checkpoint.
    Artifacts default to reports/evaluation/epochs{epochs}; output_dir changes
    only the artifact location, never the data split or hyperparameters.
    """
    seeds, epochs = _validate_seeds(seeds), _positive_integer(epochs, "epochs")
    _prepare_runtime()
    output_dir = _output_directory(output_dir, epochs)
    data = _load_subject_data(subject_id, output_dir)
    result = {"subject": subject_id, "seeds": list(seeds), "epochs": epochs,
              "std_ddof": 1, "runs": [], "complete": False}
    for seed in seeds:
        print(f"\nRUN3 {subject_id}: seed={seed}, epochs={epochs}", flush=True)
        run = _train_run(subject_id, data, seed, epochs, f"run3_seed{seed}_{epochs}epochs", output_dir)
        result["runs"].append(run)
        _save_json(output_dir / f"{subject_id}_run3.json", result)
    scores = [run["final_val_ba"] for run in result["runs"]]
    result.update(seed_bas=scores, mean_ba=float(np.mean(scores)), std_ba=float(np.std(scores, ddof=1)),
                  min_ba=float(np.min(scores)), max_ba=float(np.max(scores)), complete=True,
                  all_losses_finite=all(run["all_finite"] for run in result["runs"]))
    _save_json(output_dir / f"{subject_id}_run3.json", result)
    print(f"{subject_id} seeds={list(seeds)}, final Run3 BAs={scores}; "
          f"mean={result['mean_ba']:.8f}, std(ddof=1)={result['std_ba']:.8f}, "
          f"min/max={result['min_ba']:.8f}/{result['max_ba']:.8f}", flush=True)
    return result


def evaluate_all_subjects(seeds=DEFAULT_SEEDS, epochs=100, *, output_dir=None):
    """Return subject, seed{seed}_ba, mean_ba, std_ba, min_ba, max_ba DataFrame."""
    seeds, epochs = _validate_seeds(seeds), _positive_integer(epochs, "epochs")
    _prepare_runtime()
    output_dir = _output_directory(output_dir, epochs)
    subjects = discover_subjects(ROOT / "Training set")
    if not subjects:
        raise ValueError("No training subjects found.")
    rows = []
    for number, subject in enumerate(subjects, 1):
        print(f"\nRUN3 SUBJECT {number}/{len(subjects)}: {subject}", flush=True)
        result = evaluate_subject(subject, seeds, epochs, output_dir=output_dir)
        rows.append({"subject": subject, **{f"seed{seed}_ba": score for seed, score in zip(seeds, result["seed_bas"])},
                     **{key: result[key] for key in ("mean_ba", "std_ba", "min_ba", "max_ba")}})
        pd.DataFrame(rows).to_csv(output_dir / "run3_seed_summary.csv", index=False, encoding="utf-8-sig")
    frame = pd.DataFrame(rows)
    means = frame["mean_ba"].to_numpy()
    print("\nALL SUBJECTS RUN3 SEED SUMMARY\n" + frame.to_string(index=False), flush=True)
    print(f"{len(subjects)} subjects mean_ba min/median/max: "
          f"{means.min():.8f}/{np.median(means):.8f}/{means.max():.8f}", flush=True)
    return frame


def evaluate_cv(subject_id, n_folds=5, epochs=100, *, output_dir=None):
    """Return fold_bas, mean_ba and fold details; each fold uses training seed42.

    KFold(shuffle=True, random_state=42) is retained from the requested random
    trial diagnostic. Only Run1+Run2 indices enter CV. Folds must contain both
    true labels so the returned metric always represents fixed two-class BA.
    """
    n_folds, epochs = _positive_integer(n_folds, "n_folds"), _positive_integer(epochs, "epochs")
    if n_folds < 2:
        raise ValueError("n_folds must be at least two.")
    _prepare_runtime()
    output_dir = _output_directory(output_dir, epochs)
    X, y, _, _ = _load_subject_data(subject_id, output_dir)
    if n_folds > len(y):
        raise ValueError("n_folds cannot exceed the number of training trials.")
    indices = list(KFold(n_splits=n_folds, shuffle=True, random_state=CV_SEED).split(np.arange(len(y))))
    # Validate the entire split before launching any training.
    for fold, (train, heldout) in enumerate(indices, 1):
        if set(np.unique(y[train])) != {0, 1} or set(np.unique(y[heldout])) != {0, 1}:
            raise ValueError(f"{subject_id} fold {fold}: each split must contain both true classes.")
    result = {"subject": subject_id, "n_folds": n_folds, "epochs": epochs,
              "split_seed": CV_SEED, "training_seed": CV_SEED, "folds": [], "complete": False}
    for fold, (train, heldout) in enumerate(indices, 1):
        print(f"\nCV {subject_id} fold {fold}/{n_folds}: train={len(train)}, heldout={len(heldout)}, "
              f"train_labels={np.bincount(y[train], minlength=2).tolist()}, "
              f"heldout_labels={np.bincount(y[heldout], minlength=2).tolist()}, epochs={epochs}; Run3 excluded", flush=True)
        data = X[train], y[train], X[heldout], y[heldout]
        run = _train_run(subject_id, data, CV_SEED, epochs, f"cv{n_folds}_fold{fold}_{epochs}epochs", output_dir)
        run.update(fold=fold, train_indices=train.tolist(), val_indices=heldout.tolist())
        result["folds"].append(run)
        _save_json(output_dir / f"{subject_id}_cv.json", result)
    scores = [run["final_val_ba"] for run in result["folds"]]
    result.update(fold_bas=scores, mean_ba=float(np.mean(scores)), complete=True,
                  all_losses_finite=all(run["all_finite"] for run in result["folds"]))
    _save_json(output_dir / f"{subject_id}_cv.json", result)
    print(f"{subject_id} {n_folds}-fold final BAs={scores}; CV mean={result['mean_ba']:.8f}", flush=True)
    return result


@dataclass(frozen=True)
class PLTAConfig:
    """Fixed inference-only settings; these never change source training.

    This implements the requested PLTA core, not an exact reproduction of all
    equations in Lin et al., doi:10.1016/j.asoc.2026.115150. A causal FIFO holds
    detached, flattened features. Only classifier weight/bias receive gradients;
    convolution, BN affine/running statistics and dropout remain frozen in eval.
    Noise std is in already z-scored EEG units. No labels or source data enter.
    """

    bank_size: int = 20
    lr: float = 1e-3
    noise_std: float = .01
    temperature: float = .1
    neighbor_mix: float = .5
    consistency_weight: float = 1.
    seed: int = 42

    def __post_init__(self):
        _positive_integer(self.bank_size, "bank_size")
        for name in ("lr", "noise_std", "temperature", "consistency_weight"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not np.isfinite(self.neighbor_mix) or not 0 <= self.neighbor_mix <= 1:
            raise ValueError("neighbor_mix must be in [0, 1].")
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral) or not 0 <= self.seed < 2 ** 32:
            raise ValueError("seed must be an integer in [0, 2**32).")


def _tta_finite(values, stage):
    if any(not bool(torch.isfinite(value).all()) for value in values):
        raise FloatingPointError(f"PLTA {stage}: NaN/Inf detected.")


def _tta_entropy(probabilities):
    return -(probabilities * probabilities.clamp_min(1e-8).log()).sum(dim=-1)


@torch.no_grad()
def _tta_confidence(features, probabilities, config):
    """Calibrate confidence using leave-self-out cosine-neighbor statistics.

    q_i = (1-mix)*p_i + mix*sum_j softmax(cos(f_i,f_j)/T)*p_j,
    w_i = 1-H(q_i)/log(2). Both are stop-gradient. Only the current FIFO is
    visible; no future features and no assumed target class proportions.
    """
    if len(features) == 1:
        calibrated = probabilities.detach()
    else:
        normalized = F.normalize(features, dim=1, eps=1e-12)
        similarities = normalized @ normalized.T / config.temperature
        similarities.fill_diagonal_(-torch.inf)
        neighbor = similarities.softmax(dim=1) @ probabilities.detach()
        calibrated = (1 - config.neighbor_mix) * probabilities.detach() + config.neighbor_mix * neighbor
    weights = (1 - _tta_entropy(calibrated) / np.log(2.)).clamp(0, 1)
    return calibrated, weights


def _tta_objective(model, bank_features, noisy_feature, config):
    """Confidence-weighted information maximization plus perturbation JS.

    L_IM = mean(w_i H(p_i)) - mean(w_i) H(mean(p_i)). The second term uses
    bank-wide class marginals to discourage class collapse. At bank size one
    it is disabled: otherwise the two entropy gradients cancel exactly.
    L_PI = w_current * JS(p_current, p_noisy); L = L_IM + lambda*L_PI.
    We do not normalize by sum(w): that would cancel confidence weighting for
    a single trial. Diversity discourages collapse but cannot guarantee it.
    """
    probabilities = model.classifier(bank_features).softmax(dim=-1)
    noisy = model.classifier(noisy_feature).softmax(dim=-1)
    _tta_finite((probabilities, noisy), "loss probabilities")
    calibrated, weights = _tta_confidence(bank_features, probabilities, config)
    entropy = _tta_entropy(probabilities)
    conditional = (weights * entropy).mean()
    marginal = probabilities.mean(dim=0)
    diversity = weights.mean() * _tta_entropy(marginal) if len(probabilities) > 1 else conditional.new_zeros(())
    current = probabilities[-1:]
    mixture = (current + noisy) / 2
    js = (.5 * ((current * (current.clamp_min(1e-8).log() - mixture.clamp_min(1e-8).log())).sum()
                + (noisy * (noisy.clamp_min(1e-8).log() - mixture.clamp_min(1e-8).log())).sum())).clamp_min(0)
    invariance = weights[-1] * js
    loss = conditional - diversity + config.consistency_weight * invariance
    _tta_finite((loss, weights, calibrated, conditional, diversity, invariance), "objective")
    details = {"loss": loss.item(), "loss_conditional_entropy": conditional.item(),
               "loss_diversity": diversity.item(), "loss_information": (conditional - diversity).item(),
               "loss_invariance": invariance.item(), "js_divergence": js.item(),
               "current_entropy": entropy[-1].item(), "confidence_weight": weights[-1].item(),
               "bank_weight_min": weights.min().item(), "bank_weight_max": weights.max().item(),
               "bank_weight_mean": weights.mean().item(), "bank_weight_sum": weights.sum().item(),
               "calibrated_p0": calibrated[-1, 0].item(), "calibrated_p1": calibrated[-1, 1].item(),
               "bank_marginal_p0": marginal[0].item(), "bank_marginal_p1": marginal[1].item(),
               "bank_predicted_0": int((probabilities.argmax(dim=1) == 0).sum()),
               "bank_predicted_1": int((probabilities.argmax(dim=1) == 1).sum()),
               "diversity_active": len(probabilities) > 1}
    return loss, details


@torch.no_grad()
def _tta_baseline(model, X, device):
    rows = []
    for trial in X:
        values = torch.as_tensor(trial, device=device)[None, None]
        logits = model(values)
        _tta_finite((logits,), "baseline logits")
        rows.append(logits.softmax(dim=-1).squeeze(0).cpu().numpy())
    return np.stack(rows) if rows else np.empty((0, 2), dtype=np.float32)


def predict_trials(model, X, *, mode="baseline", config=None):
    """Unlabeled inference: return probabilities and an optional PLTA audit trail.

    X: finite float32 (n,8,model.time_points), in chronological cue order, already
    bandpass-filtered and z-scored. There is deliberately no label argument.
    mode='baseline' performs no updates. mode='plta' first measures the untouched
    baseline, then starts a fresh FIFO/model copy and performs exactly one SGD
    step per trial BEFORE predicting that trial. Its baseline probabilities are
    reporting-only and never enter adaptation. Each call resets the session.

    The bank includes the current trial and at most bank_size-1 previous trials.
    Stored features are detached; historical predictions are recomputed by the
    current head. No future trial enters the objective. Input, source model,
    training/eval flags, requires_grad flags and checkpoint files stay unchanged.
    Inference/adaptation uses the source model's current device (CUDA in the
    experiment). Never wrap this function in torch.inference_mode().
    """
    if mode not in ("baseline", "plta"):
        raise ValueError("mode must be 'baseline' or 'plta'.")
    if not isinstance(model, EEGNet) or model.num_classes != 2:
        raise ValueError("Expected a binary EEGNet with its original classifier.")
    X = np.asarray(X)
    if X.ndim != 3 or tuple(X.shape[1:]) != (8, model.time_points) or X.dtype != np.float32:
        raise ValueError(f"Expected float32 (n,8,{model.time_points}) EEG.")
    if not np.isfinite(X).all():
        raise ValueError("EEG must be finite.")
    config = PLTAConfig() if config is None else config
    if not isinstance(config, PLTAConfig):
        raise TypeError("config must be PLTAConfig.")
    adapted = deepcopy(model).eval().requires_grad_(False)
    device = next(adapted.parameters()).device
    initial = {name: value.detach().clone() for name, value in adapted.state_dict().items()}
    _tta_finite(initial.values(), "source state")
    baseline = _tta_baseline(adapted, X, device)
    result = {"mode": mode, "baseline_probabilities": baseline,
              "probabilities": baseline.copy(), "history": [], "changed_state_keys": [],
              "feature_dim": adapted.flat_dim, "steps": 0, "all_finite": True,
              "config": asdict(config) if mode == "plta" else None}
    if mode == "baseline":
        return result
    if torch.is_inference_mode_enabled():
        raise RuntimeError("PLTA needs gradients; disable torch.inference_mode().")
    adapted.classifier.requires_grad_(True)
    optimizer = torch.optim.SGD(adapted.classifier.parameters(), lr=config.lr, momentum=0, weight_decay=0)
    generator = torch.Generator(device=device).manual_seed(config.seed)
    bank = deque(maxlen=config.bank_size)
    post_probabilities = []
    with torch.enable_grad():
        for index, trial in enumerate(X):
            values = torch.as_tensor(trial, device=device)[None, None]
            with torch.no_grad():
                noise = torch.randn(values.shape, dtype=values.dtype, device=device, generator=generator)
                clean_feature = adapted.block2(adapted.block1(values)).flatten(1)
                noisy_feature = adapted.block2(adapted.block1(values + config.noise_std * noise)).flatten(1)
                pre = adapted.classifier(clean_feature).softmax(dim=-1).squeeze(0)
            _tta_finite((clean_feature, noisy_feature, pre), "features")
            bank.append(clean_feature.detach().clone())
            features = torch.cat(list(bank), dim=0)
            before = [value.detach().clone() for value in adapted.classifier.parameters()]
            optimizer.zero_grad(set_to_none=True)
            loss, details = _tta_objective(adapted, features, noisy_feature, config)
            loss.backward()
            gradients = [value.grad for value in adapted.classifier.parameters()]
            if any(value is None for value in gradients):
                raise RuntimeError("PLTA classifier gradient is missing.")
            _tta_finite(gradients, "gradients")
            grad_norm = torch.cat([value.flatten() for value in gradients]).norm().item()
            optimizer.step()
            _tta_finite(adapted.state_dict().values(), "adapted state")
            with torch.no_grad():
                post = adapted.classifier(clean_feature).softmax(dim=-1).squeeze(0)
                update = torch.cat([(value - old).flatten() for value, old in
                                    zip(adapted.classifier.parameters(), before)]).norm()
            _tta_finite((post, update), "post-update probability and step norm")
            if not np.isfinite(grad_norm):
                raise FloatingPointError("PLTA gradient norm is nonfinite.")
            post_probabilities.append(post.cpu().numpy())
            result["history"].append({"trial": index + 1, "bank_size": len(bank),
                                      "bank_first_trial": max(1, index + 2 - config.bank_size),
                                      "bank_last_trial": index + 1, "steps": 1,
                                      "pre_p0": pre[0].item(), "pre_p1": pre[1].item(),
                                      "post_p0": post[0].item(), "post_p1": post[1].item(),
                                      "grad_norm": grad_norm, "head_step_norm": update.item(), **details})
    result["probabilities"] = np.stack(post_probabilities) if post_probabilities else baseline.copy()
    result["steps"] = len(result["history"])
    result["changed_state_keys"] = [name for name, value in adapted.state_dict().items()
                                    if not torch.equal(value, initial[name])]
    if any(not name.startswith("classifier.") for name in result["changed_state_keys"]):
        raise RuntimeError("PLTA modified a frozen layer or BatchNorm running statistics.")
    return result
