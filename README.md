# LSEEG — Single-subject motor imagery decoding

An AI-assisted research and competition project for the [Low Cost Motor Imagery Decoding for Rehab (Single Subject)](https://www.kaggle.com/competitions/low-cost-motor-imagery-decoding-for-rehab) task. This is a source-only snapshot of the project's November 2026 code review archive, not a claim of a fresh leaderboard submission.

## 中文简介

基于 Kaggle 单被试运动想象脑电分类任务，使用 EEGNet 及其对照架构，探索试次提取、滤波、同一被试跨 Run 验证和多视图集成。对外仅展示代码与方法，不公开原始数据或未核验成绩。

## Project structure
- `data_utils.py`, `preprocess.py`, `preprocess_v2.py`: cue-aligned trial extraction, filtering and normalization.
- `model.py`: eight-channel EEGNet inspired by [Lawhern et al.](https://arxiv.org/abs/1611.08024).
- `bench_dl_input.py`, `model_atcnet.py`, `model_conformer.py`, `model_fbcnet.py`: model and input experiments; compact variants, not identical reproductions of the original ATCNet, EEG Conformer or FBCNet.
- `run_cross_run_validation.py`: bidirectional within-subject Run 1 / Run 2 evaluation.
- `train_v6_ensemble.py`, `make_ensemble_submission.py`, `train_multiview.py`, `evaluate_multiview.py`: ensemble and multiview submission workflow.
- `test_*.py`: original tests. Some need the dataset and CUDA.

## Experiment workflow
The source archive's last candidate used two preprocessing views (4–40 Hz, −2 to +5 s; 8–30 Hz, 0 to +5 s), three random seeds per view, EEGNet probability averaging and online causal centering. This candidate was generated locally; no verified Kaggle upload or leaderboard result is asserted. The primary evaluation question is new runs of the same participant, not leave-one-subject-out evaluation.

Obtain the competition data from its official page and comply with its terms. Extract the authorized input folders as `Training set/` and `Single subject test set/` at the project root. The original dependency list is preserved in `requirements.txt` (Python 3.12, CUDA 12.8; check availability for your system before installing).

From the repository root, with data and the appropriate environment:
```bash
python rerun_v6_audit.py --phase inputs
python train_v6_ensemble.py --phase source
python train_v6_ensemble.py --phase cv
python make_ensemble_submission.py
python train_multiview.py
python evaluate_multiview.py
```
The original multiview workflow depends on the earlier ensemble artifacts generated locally. It does not transmit predictions automatically. Raw recordings, private reports, model weights, cached results and submission files are intentionally excluded.

## Reproducibility
This public-source packaging preserves the original Python code and checks syntax; 10 original cue-alignment and preprocessing unit tests passed on synthetic data (`python -m unittest test_data_utils test_preprocess_v2`). Full GPU training and competition scoring have not been rerun as part of packaging. The project uses AI-assisted development. Architecture references remain in the relevant files.
