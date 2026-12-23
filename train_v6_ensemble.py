"""Standard V6 EEGNet seeds43-46: full source models and genuine heldout CV."""

import argparse
import contextlib
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

import numpy as np
import torch
from torch.utils.data import DataLoader

from benchmark_training import ReplaySampler, state_fingerprint
from bench_dl_input import FixedHeadWindowEEGNet, array_hash, dataset, load_training, score
from diagnose_training import cv_folds, epoch_orders, seed_run
from evaluate import ROOT, _prepare_runtime, _save_json
from preprocess_v2 import InputVariant, preprocess_variant
from run_evaluation import Transcript
from test_load_all_subjects import discover_subjects
from test_model import train_one_epoch


OUTPUT = ROOT / "reports/ensemble_submit"
INPUT = InputVariant(2.,car=True,forward=True,initial_state="steady")
SEEDS = (42,43,44,45,46)
OLD = ROOT / "reports/v6_input_audit/reruns"
VERSION = "V6_standard_lr001_wd0_five_seed_ensemble_causal_history_v1"
PROTECTED = ("model.py","preprocess.py","data_utils.py","preprocess_v2.py","bench_dl_input.py",
             "benchmark_training.py","diagnose_training.py","test_model.py","train_v6_ensemble.py","ensemble_utils.py")


def protocol():
    return {"version":VERSION,"input":asdict(INPUT),"seeds":list(SEEDS),"parameters":2482,"head_features":624,
            "optimizer":"Adam","lr":.001,"all_parameters_same_lr":True,"weight_decay":0.,
            "batch_size":16,"epochs":100,"early_stopping":False,"scheduler":None,"AMP":False,
            "initialization":"random, no SSL weights","class_weights":None,"quota_correction":False,
            "max_norm_spatial":1.,"max_norm_classifier":.25,"source_data":"own Run1+Run2 only",
            "CV":"original KFold(5,shuffle=True,random_state=42), matched folds across seeds",
            "CV_used_for_selection":False,"seed_ensemble":"equal mean of all5 softmax vectors",
            "online":{"warmup_trials":5,"history":"original ensemble probabilities of strictly earlier trials",
                      "center":"current two-class vector minus prior mean vector, then argmax",
                      "reset":"each subject and each session", "guard_metric":"17-subject mean Run3 accuracy",
                      "disable_if_drop_greater_than":.02},"upload":False}


def initialize():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/"runs").mkdir(parents=True,exist_ok=True)
    (OUTPUT/"checkpoints").mkdir(parents=True,exist_ok=True)
    hashes = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in PROTECTED}
    frozen = {"protocol":protocol(),"protected_sha256":hashes}
    path = OUTPUT/"configuration.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))==frozen
    else:
        staging = path.with_name("configuration_"+uuid.uuid4().hex+".json")
        _save_json(staging,frozen)
        staging.replace(path)
    print("FROZEN STANDARD CONFIG",frozen,flush=True)
    return hashes


def entry_path(subject,seed):
    return OUTPUT/"runs"/f"{subject}_seed{seed}.json"


def read_entry(subject,seed):
    return json.loads(entry_path(subject,seed).read_text(encoding="utf-8"))


def checkpoint_check(run,seed):
    assert run["seed"]==seed and run["epochs"]==100 and run["weight_decay"]==0
    assert [h["epoch"] for h in run["history"]]==list(range(1,101))
    assert np.isfinite([h["train_loss"] for h in run["history"]]).all()
    saved = torch.load(run["checkpoint"],map_location="cpu",weights_only=True)
    assert saved["seed"]==seed and saved["epochs"]==100 and saved["weight_decay"]==0
    assert all(bool(torch.isfinite(v).all()) for v in saved["last_state"].values())
    count = sum(v.numel() for k,v in saved["last_state"].items()
                if not k.endswith(("running_mean","running_var","num_batches_tracked")))
    assert count==2482 and saved["last_state"]["classifier.weight"].shape==(2,624)
    if seed==42:
        assert saved["version"]=="v6_audit_per_trial_first_sample_steady_zi_v1" and saved["label"]=="V6"
    else:
        assert saved["version"]==VERSION and saved["lr"]==.001 and saved["optimizer_groups"]==1
    return saved


def register_seed42(subject,X,y,csv_hashes):
    original = json.loads((OLD/"input_confirmation"/f"{subject}_V6.json").read_text(encoding="utf-8"))
    config = original["fingerprint"]["config"]
    assert config["inputs"]["V6"]==asdict(INPUT)
    assert config["lr"]==.001 and config["weight_decay"]==0 and config["epochs"]==100
    assert config["batch_size"]==16 and config["early_stopping"] is False
    assert original["fingerprint"]["X"]==array_hash(X) and original["fingerprint"]["y"]==array_hash(y)
    assert original["fingerprint"]["csv_hashes"]==csv_hashes
    result = {"subject":subject,"seed":42,"protocol":protocol(),
              "fingerprint":{"X":array_hash(X),"y":array_hash(y),"csv_sha256":csv_hashes},
              "folds":original["folds"],"source":original["source"],"reused":True,
              "source_complete":True,"cv_complete":True}
    for run in [*result["folds"],result["source"]]:
        run["checkpoint"]=str((OLD/run["checkpoint"]).resolve())
        run["reused"]=True
        checkpoint_check(run,42)
    path=entry_path(subject,42)
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))==result
    else:
        _save_json(path,result)
    print(f"REUSED {subject} seed42: standard V6 source+5 CV models verified; no SSL/wd.01 weights.",flush=True)


def train_case(subject,seed,tag,X,y,validation):
    seed_run(seed)
    model=FixedHeadWindowEEGNet().cuda()
    assert sum(p.numel() for p in model.parameters())==2482 and model.classifier.in_features==624
    sampler=ReplaySampler(epoch_orders(len(y),100,seed=seed))
    loader=DataLoader(dataset(X,y),batch_size=16,sampler=sampler,num_workers=0,pin_memory=True)
    heldout=dataset(*validation) if validation is not None else None
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.)
    assert len(optimizer.param_groups)==1 and optimizer.param_groups[0]["lr"]==.001
    initial=state_fingerprint(model.state_dict())
    print(f"TRAIN {subject} seed{seed} {tag}: {X.shape}, labels={np.bincount(y,minlength=2).tolist()}, "
          f"all-parameter lr=.001, wd=0, epochs100",flush=True)
    seed_run(seed)
    torch.cuda.synchronize()
    started,history=time.perf_counter(),[]
    for epoch in range(1,101):
        sampler.epoch=epoch-1
        loss=train_one_epoch(model,loader,optimizer,torch.device("cuda:0"))
        record={"epoch":epoch,"train_loss":loss}
        if heldout is not None:
            metrics=score(model,heldout)
            record.update(val_accuracy=metrics["accuracy"],val_ba=metrics["ba"])
        history.append(record)
        if epoch%20==0:
            print(f"{subject} seed{seed} {tag} epoch {epoch}/100: loss={loss:.8f}, "
                  +(f"CV accuracy={metrics['accuracy']:.6f}" if heldout is not None else "Run3/test not used")
                  +", finite=True",flush=True)
    torch.cuda.synchronize()
    path=OUTPUT/"checkpoints"/f"{subject}_seed{seed}_{tag}.pt"
    torch.save({"last_state":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                "version":VERSION,"subject":subject,"seed":seed,"tag":tag,"epochs":100,
                "weight_decay":0.,"lr":.001,"optimizer_groups":1,"parameter_count":2482},path)
    result={"checkpoint":str(path.resolve()),"seed":seed,"epochs":100,"weight_decay":0.,"lr":.001,
            "optimizer_groups":1,"initial_state_sha256":initial,"history":history,"train_n":len(y),
            "parameter_count":2482,"seconds":time.perf_counter()-started,"reused":False,"all_losses_finite":True}
    if heldout is not None:
        result["final_metrics"]=metrics
    del model,optimizer,loader
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run_subject(subject,phase):
    _,raw,y,provenance=load_training(subject)
    X=preprocess_variant(raw,INPUT)
    csv_hashes=[p["csv_sha256"] for p in provenance]
    register_seed42(subject,X,y,csv_hashes)
    fingerprint={"X":array_hash(X),"y":array_hash(y),"csv_sha256":csv_hashes}
    for seed in SEEDS[1:]:
        path=entry_path(subject,seed)
        entry={"subject":subject,"seed":seed,"protocol":protocol(),"fingerprint":fingerprint,
               "source":None,"folds":[],"reused":False}
        if path.exists():
            entry=read_entry(subject,seed)
            assert entry["fingerprint"]==fingerprint and entry["protocol"]==protocol()
        if phase=="source":
            if entry["source"] is None:
                entry["source"]=train_case(subject,seed,"source",X,y,None)
            entry["source_complete"]=True
            _save_json(path,entry)
        else:
            if entry["source"] is None:
                raise RuntimeError("Complete full source models before the CV-only record phase.")
            for fold,(train,val) in enumerate(cv_folds(len(y)),1):
                if len(entry["folds"])>=fold:
                    continue
                result=train_case(subject,seed,f"cv{fold}",X[train],y[train],(X[val],y[val]))
                result.update(train_indices=train.tolist(),val_indices=val.tolist())
                entry["folds"].append(result)
                _save_json(path,entry)
            entry["cv_complete"]=True
            _save_json(path,entry)
        print(f"COMPLETE {phase} {subject} seed{seed}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("source","cv"),default="source")
    parser.add_argument("--subjects",nargs="+")
    parser.add_argument("--initialize-only",action="store_true")
    args=parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/"console.log").open("a",encoding="utf-8",buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout,handle)),contextlib.redirect_stderr(Transcript(sys.stderr,handle)):
            _prepare_runtime()
            hashes=initialize()
            print("RUNTIME",sys.executable,torch.__version__,torch.cuda.get_device_name(0),flush=True)
            if args.initialize_only:
                return
            for subject in args.subjects or discover_subjects(ROOT/"Training set"):
                run_subject(subject,args.phase)
            assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in hashes.items())
            print(f"WORKER DONE {args.phase}; source models never used Run3 labels.",flush=True)


if __name__=="__main__":
    main()
