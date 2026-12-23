"""Frozen settings shared by unlabeled pretraining and matched fine-tuning."""

from dataclasses import asdict

from evaluate import ROOT
from preprocess_v2 import InputVariant


OUTPUT = ROOT / "reports/ssl_pretrain"
INPUT = InputVariant(2., car=True, forward=True, initial_state="steady")
VERSION = "EEGNet_SimCLR_A_fixedV6_paired_lr_seed42_v1"
GROUPS = ("random", "ssl")


def encoder_path(seed):
    return OUTPUT / ("encoder.pt" if seed == 42 else f"encoder_seed{seed}.pt")


def protocol(seed):
    return {"version": VERSION, "seed": seed, "input": asdict(INPUT),
            "pretraining": {"data": "Training set Run1+Run2+Run3, all17 subjects, no test CSV",
                            "labels": False, "encoder_features": 624, "encoder_parameters": 1232,
                            "projection": [624, 256, 128], "projection_activation": "ReLU",
                            "epochs": 200, "batch_size": 128, "drop_last": False,
                            "optimizer": "Adam", "lr": .001, "weight_decay": .0001,
                            "loss": "symmetric NT-Xent", "temperature": .5,
                            "subbands": [[8,15], [12,20], [20,30]],
                            "subband_filter": "forward6 Butterworth, per-trial/channel steady init",
                            "augment_order": ["uniform subband", "noise", "time mask", "channel dropout"],
                            "time_mask_segments": 10, "segment_length_inclusive": [40,60],
                            "channel_dropout_inclusive": [1,2], "noise_sigma": .1,
                            "post_augmentation_zscore": False},
            "fine_tuning": {"epochs": 100, "batch_size": 16, "optimizer": "Adam", "weight_decay": 0.,
                            "encoder_lr": .0001, "head_lr": .001, "loss": "CrossEntropyLoss",
                            "both_groups_same_lr": True, "early_stopping": False,
                            "scheduler": None, "AMP": False, "augmentation": False,
                            "classifier_parameters": 2482, "source_training": "own Run1+Run2 only",
                            "folds": "existing KFold(5,shuffle=True,random_state=42), Run1+Run2 only",
                            "head_initialization": "same fresh seed-specific random weights for both groups",
                            "max_norm_spatial": 1., "max_norm_head": .25},
            "decision": {"metric": "mean subject CV accuracy paired gain, ssl minus random",
                         "keep_at_least": .02, "stop_below": .01, "borderline_seed": 43,
                         "Run3_used": False},
            "evaluation_scope": "transductive unlabeled pretraining includes CV heldout and Run3 inputs; no labels"}
