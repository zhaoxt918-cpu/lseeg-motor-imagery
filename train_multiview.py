"""Fixed three-view, three-seed experiment; reuse only byte-matched view A."""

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
from multiview_utils import VIEWS, preprocess_view
from run_evaluation import Transcript
from test_load_all_subjects import discover_subjects
from test_model import train_one_epoch


OUTPUT=ROOT/"reports/multiview_ensemble"
SEEDS=(42,43,44)
VERSION="fixedV6_multiview_ABC_3seed_CV_primary_v1"
PROTECTED=("model.py","preprocess.py","data_utils.py","preprocess_v2.py","bench_dl_input.py",
           "benchmark_training.py","diagnose_training.py","test_model.py","multiview_utils.py","train_multiview.py")


def protocol():
    return {"version":VERSION,"views":{k:asdict(v) for k,v in VIEWS.items()},"seeds":list(SEEDS),
            "CAR":True,"bandpass":"forward6 Butterworth, per-trial/channel first-sample steady zi",
            "zscore":"per-trial/channel, ddof0, epsilon1e-8, float32 quantization before zscore",
            "notch":False,"detrend":False,"parameters":2482,"head_features":624,
            "optimizer":"Adam","lr":.001,"all_parameters_same_lr":True,"weight_decay":0.,
            "batch_size":16,"epochs":100,"early_stopping":False,"scheduler":None,"AMP":False,
            "reported_state":"final_epoch","SSL":False,"TTA":False,"max_norm_spatial":1.,"max_norm_head":.25,
            "folds":"KFold(5,shuffle=True,random_state=42), own Run1+Run2 only",
            "seed_ensemble":"equal mean of3 softmax vectors within each view",
            "view_ensemble":"equal mean of view-level probability vectors",
            "primary_metric":"17-subject mean OOF CV accuracy",
            "selection":{"ABC_at_least":.78,"two_view_if_ABC_above":.75,"stop_at_most":.75,
                         "pair":"max mean CV of AB/AC/BC; equivalent to drop least contributor",
                         "pair_tie_order":["AB","AC","BC"],"stop_if_selected_pair_at_most":.75},
            "online":"always keep causal_center: first5 raw, then subtract original past probability mean",
            "Run3_used_for_selection":False,"test_used_for_selection":False,
            "test_move_ratio_target":[.48,.53],"test_move_ratio_tuning":False,"upload":False}


def initialize():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/"runs").mkdir(parents=True,exist_ok=True)
    (OUTPUT/"checkpoints").mkdir(parents=True,exist_ok=True)
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in PROTECTED}
    record={"protocol":protocol(),"protected_sha256":hashes}
    path=OUTPUT/"configuration.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))==record
    else:
        staging=path.with_name("configuration_"+uuid.uuid4().hex+".json")
        _save_json(staging,record)
        staging.replace(path)
    print("FROZEN MULTIVIEW PROTOCOL",record,flush=True)
    return hashes


def entry_path(subject,view,seed):
    return OUTPUT/"runs"/f"{subject}_{view}_seed{seed}.json"


def read_entry(subject,view,seed):
    return json.loads(entry_path(subject,view,seed).read_text(encoding="utf-8"))


def check_run(run,view,seed):
    assert run["seed"]==seed and run["epochs"]==100 and run["weight_decay"]==0
    assert [h["epoch"] for h in run["history"]]==list(range(1,101))
    assert np.isfinite([h["train_loss"] for h in run["history"]]).all()
    saved=torch.load(run["checkpoint"],map_location="cpu",weights_only=True)
    assert saved["seed"]==seed and saved["epochs"]==100 and saved["weight_decay"]==0
    count=sum(v.numel() for k,v in saved["last_state"].items()
              if not k.endswith(("running_mean","running_var","num_batches_tracked")))
    assert count==2482 and saved["last_state"]["classifier.weight"].shape==(2,624)
    assert all(bool(torch.isfinite(v).all()) for v in saved["last_state"].values())
    if view=="A":
        expected=("v6_audit_per_trial_first_sample_steady_zi_v1" if seed==42
                  else "V6_standard_lr001_wd0_five_seed_ensemble_causal_history_v1")
        assert saved["version"]==expected
    else:
        assert saved["version"]==VERSION and saved["view"]==view and saved["points"]==VIEWS[view].points
        assert saved["lr"]==.001 and saved["optimizer_groups"]==1
    return saved


def reuse_A(subject,X,y,csv_hashes):
    for seed in SEEDS:
        old=json.loads((ROOT/"reports/ensemble_submit/runs"/f"{subject}_seed{seed}.json").read_text(encoding="utf-8"))
        assert old["fingerprint"]=={"X":array_hash(X),"y":array_hash(y),"csv_sha256":csv_hashes}
        config=old["protocol"]
        assert config["lr"]==.001 and config["weight_decay"]==0 and config["batch_size"]==16
        assert old["source_complete"] and old["cv_complete"]
        entry={"subject":subject,"view":"A","seed":seed,"protocol":protocol(),"fingerprint":old["fingerprint"],
               "shape":list(X.shape),"folds":old["folds"],"source":old["source"],"complete":True,"reused":True}
        for run in [*entry["folds"],entry["source"]]:
            check_run(run,"A",seed)
        path=entry_path(subject,"A",seed)
        if path.exists():
            assert json.loads(path.read_text(encoding="utf-8"))==entry
        else:
            _save_json(path,entry)
    print(f"REUSED {subject} A: all3 seeds x(5CV+source), inputs/labels/protocol/checkpoints verified.",flush=True)


def train_case(subject,view,seed,tag,X,y,validation):
    seed_run(seed)
    model=FixedHeadWindowEEGNet().cuda()
    assert sum(p.numel() for p in model.parameters())==2482 and model.classifier.in_features==624
    initial=state_fingerprint(model.state_dict())
    sampler=ReplaySampler(epoch_orders(len(y),100,seed=seed))
    loader=DataLoader(dataset(X,y),batch_size=16,sampler=sampler,num_workers=0,pin_memory=True)
    heldout=dataset(*validation) if validation is not None else None
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.)
    assert len(optimizer.param_groups)==1
    print(f"TRAIN {subject} {view} seed{seed} {tag}: X={X.shape}, labels={np.bincount(y,minlength=2).tolist()}, "
          f"band={VIEWS[view].low}–{VIEWS[view].high}, raw_start={-VIEWS[view].pre_sec}s, finite=True",flush=True)
    seed_run(seed)
    torch.cuda.synchronize()
    started,history=time.perf_counter(),[]
    for epoch in range(1,101):
        sampler.epoch=epoch-1
        loss=train_one_epoch(model,loader,optimizer,torch.device("cuda:0"))
        item={"epoch":epoch,"train_loss":loss}
        if heldout is not None:
            result=score(model,heldout)
            item.update(val_accuracy=result["accuracy"],val_ba=result["ba"])
        history.append(item)
        if epoch%20==0:
            print(f"{subject} {view} seed{seed} {tag} epoch {epoch}/100: loss={loss:.8f}, "
                  +(f"CV accuracy={result['accuracy']:.6f}" if heldout is not None else "Run3/test not accessed")
                  +", finite=True",flush=True)
    torch.cuda.synchronize()
    path=OUTPUT/"checkpoints"/f"{subject}_{view}_seed{seed}_{tag}.pt"
    torch.save({"last_state":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                "version":VERSION,"view":view,"points":X.shape[-1],"subject":subject,"seed":seed,"tag":tag,
                "epochs":100,"lr":.001,"weight_decay":0.,"optimizer_groups":1,"parameter_count":2482},path)
    record={"checkpoint":str(path.resolve()),"view":view,"seed":seed,"epochs":100,"lr":.001,"weight_decay":0.,
            "parameter_count":2482,"train_n":len(y),"initial_state_sha256":initial,"history":history,
            "seconds":time.perf_counter()-started,"reused":False,"all_losses_finite":True}
    if heldout is not None:
        record["final_metrics"]=result
    del model,optimizer,loader
    gc.collect()
    torch.cuda.empty_cache()
    return record


def run_subject(subject,*,pilot=False):
    short,long,y,provenance=load_training(subject)
    csv_hashes=[p["csv_sha256"] for p in provenance]
    reuse_A(subject,preprocess_view(long,"A"),y,csv_hashes)
    for view in ("B","C"):
        X=preprocess_view(long if view=="B" else short,view)
        fingerprint={"X":array_hash(X),"y":array_hash(y),"csv_sha256":csv_hashes}
        for seed in ((42,) if pilot else SEEDS):
            path=entry_path(subject,view,seed)
            entry={"subject":subject,"view":view,"seed":seed,"protocol":protocol(),"fingerprint":fingerprint,
                   "shape":list(X.shape),"folds":[],"source":None,"reused":False}
            if path.exists():
                entry=read_entry(subject,view,seed)
                assert entry["fingerprint"]==fingerprint and entry["protocol"]==protocol()
            for fold,(train,val) in enumerate(cv_folds(len(y)),1):
                if pilot and fold>1:
                    break
                if len(entry["folds"])>=fold:
                    continue
                result=train_case(subject,view,seed,f"cv{fold}",X[train],y[train],(X[val],y[val]))
                result.update(train_indices=train.tolist(),val_indices=val.tolist())
                entry["folds"].append(result)
                _save_json(path,entry)
            if pilot:
                print(f"PILOT {view}: first fold100epochs finite; {entry['folds'][0]['seconds']:.3f}s",flush=True)
                continue
            if entry["source"] is None:
                entry["source"]=train_case(subject,view,seed,"source",X,y,None)
            entry["complete"]=True
            _save_json(path,entry)
            print(f"COMPLETE {subject} {view} seed{seed}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects",nargs="+")
    parser.add_argument("--initialize-only",action="store_true")
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/"console.log").open("a",encoding="utf-8",buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout,handle)),contextlib.redirect_stderr(Transcript(sys.stderr,handle)):
            _prepare_runtime()
            hashes=initialize()
            print("RUNTIME",sys.executable,torch.__version__,torch.cuda.get_device_name(0),flush=True)
            if args.initialize_only:
                return
            for subject in (["S001"] if args.pilot else args.subjects or discover_subjects(ROOT/"Training set")):
                run_subject(subject,pilot=args.pilot)
            assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==value for name,value in hashes.items())
            print("WORKER DONE: Run3/test not read by training; final-epoch weights only.",flush=True)


if __name__=="__main__":
    main()
