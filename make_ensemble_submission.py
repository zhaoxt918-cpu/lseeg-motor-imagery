"""Report-only evaluation, causal probability centering, and local CSV export.

No network/upload API is called. The unmodified five-seed source ensemble is
always exported; only the user's explicit global Run3 accuracy guard decides
whether an additional online-normalized submission is exported.
"""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
import torch

from bench_dl_input import FixedHeadWindowEEGNet, array_hash
from benchmark_training import state_fingerprint
from data_utils import load_run
from diagnose_training import cv_folds, seed_run
from ensemble_utils import causal_center, predict_probabilities, submission_frame, validate_submission
from evaluate import ROOT, _prepare_runtime, _save_json
from preprocess_v2 import extract_cue_windows, preprocess_variant
from run_cross_run_validation import markdown_table
from run_evaluation import Transcript
from test_load_all_subjects import discover_subjects
from train_v6_ensemble import INPUT, OUTPUT, SEEDS, checkpoint_check, protocol, read_entry


EVALUATION_URL="https://www.kaggle.com/competitions/low-cost-motor-imagery-decoding-for-rehab/overview/evaluation"
DISCUSSION_URL="https://www.kaggle.com/competitions/low-cost-motor-imagery-decoding-for-rehab/discussion/750209"


def subjects():
    training=discover_subjects(ROOT/"Training set")
    testing=sorted(path.name.split("_")[0] for path in (ROOT/"Single subject test set").glob("S*_test.csv"))
    assert training==testing and len(testing)==17
    return testing


def metrics(truth,prediction):
    return {"accuracy":float(accuracy_score(truth,prediction)),"ba":float(balanced_accuracy_score(truth,prediction))}


def collect_predictions():
    (OUTPUT/"predictions").mkdir(parents=True,exist_ok=True)
    for subject in subjects():
        entries=[read_entry(subject,seed) for seed in SEEDS]
        assert all(e.get("source_complete") for e in entries)
        model_hashes=[hashlib.sha256(Path(e["source"]["checkpoint"]).read_bytes()).hexdigest() for e in entries]
        meta_path=OUTPUT/"predictions"/f"{subject}.json"
        archive=OUTPUT/"predictions"/f"{subject}.npz"
        if meta_path.exists():
            saved=json.loads(meta_path.read_text(encoding="utf-8"))
            assert saved["source_model_sha256"]==model_hashes and archive.exists()
            continue
        test_file=ROOT/"Single subject test set"/f"{subject}_test.csv"
        df,columns=load_run(test_file)
        raw_test,y_test,rows=extract_cue_windows(df,columns,2.,unlabeled=True)
        assert y_test is None and len(rows)==40 and all(r["start"]-r["cue"]==-500 for r in rows)
        assert np.all(np.diff([r["cue"] for r in rows])>0)
        X_test=preprocess_variant(raw_test,INPUT)
        run3_file=ROOT/"Training set"/f"{subject}-003_eeg.csv"
        df,columns=load_run(run3_file)
        raw_run3,y,run3_rows=extract_cue_windows(df,columns,2.)
        X_run3=preprocess_variant(raw_run3,INPUT)
        assert X_test.shape==(40,8,1750) and X_run3.shape==(10,8,1750)
        test_p,run3_p=[],[]
        for seed,entry in zip(SEEDS,entries,strict=True):
            saved=checkpoint_check(entry["source"],seed)
            model=FixedHeadWindowEEGNet().cuda().eval()
            model.load_state_dict(saved["last_state"],strict=True)
            test_p.append(predict_probabilities(model,X_test))
            run3_p.append(predict_probabilities(model,X_run3))
            del model
        np.savez_compressed(archive,test_probabilities=np.stack(test_p),run3_probabilities=np.stack(run3_p),run3_truth=y)
        _save_json(meta_path,{"subject":subject,"seeds":list(SEEDS),"source_model_sha256":model_hashes,
                   "test_file":test_file.name,"test_csv_sha256":hashlib.sha256(test_file.read_bytes()).hexdigest(),
                   "test_X_sha256":array_hash(X_test),"test_y":None,"test_rows":rows,"run3_rows":run3_rows,
                   "Run3_csv_sha256":hashlib.sha256(run3_file.read_bytes()).hexdigest(),"run3_X_sha256":array_hash(X_run3),
                   "inference":"eval/inference_mode; no gradient/optimizer/BN updates","protocol":protocol()})
        print(f"PREDICTED {subject}: seeds5, test40 unlabeled, Run3=10, finite=True; all source weights frozen.",flush=True)


def cv_predictions(subject):
    entries=[read_entry(subject,seed) for seed in SEEDS]
    if not all(e.get("cv_complete") for e in entries):
        return None
    n=entries[0]["source"]["train_n"]
    probabilities=np.empty((5,n,2),dtype=np.float64)
    truth=np.full(n,-1,dtype=np.int64)
    for i,entry in enumerate(entries):
        coverage=np.zeros(n,dtype=np.int64)
        for run,(train,val) in zip(entry["folds"],cv_folds(n),strict=True):
            assert run["train_indices"]==train.tolist() and run["val_indices"]==val.tolist()
            labels=np.asarray(run["final_metrics"]["truth"],dtype=np.int64)
            if i==0:
                truth[val]=labels
            else:
                np.testing.assert_array_equal(truth[val],labels)
            p=np.asarray(run["final_metrics"]["p_move"],dtype=np.float64)
            probabilities[i,val]=np.column_stack((1-p,p))
            coverage[val]+=1
        assert np.all(coverage==1)
    assert (truth>=0).all() and np.isfinite(probabilities).all()
    return truth,probabilities


def build_outputs(require_cv=False):
    seed_rows,online_rows,distribution,mapping,diagnostics=[],[],[],[],[]
    plain_labels,online_labels={},{}
    all_cv=True
    for subject_index,subject in enumerate(subjects()):
        cached=np.load(OUTPUT/"predictions"/f"{subject}.npz")
        P=cached["test_probabilities"]
        R=cached["run3_probabilities"]
        y=cached["run3_truth"]
        test_ensemble=P.mean(0)
        run3_ensemble=R.mean(0)
        plain=test_ensemble.argmax(1)
        online,centered,threshold=causal_center(test_ensemble)
        run3_plain=run3_ensemble.argmax(1)
        run3_online,run3_scores,run3_threshold=causal_center(run3_ensemble)
        plain_labels[subject],online_labels[subject]=plain,online
        before,after=metrics(y,run3_plain),metrics(y,run3_online)
        online_rows.append({"subject":subject,"before_accuracy":before["accuracy"],"after_accuracy":after["accuracy"],
                            "delta_accuracy":after["accuracy"]-before["accuracy"],"before_ba":before["ba"],
                            "after_ba":after["ba"],"delta_ba":after["ba"]-before["ba"],
                            "prediction_flips":int((run3_plain!=run3_online).sum())})
        cv=cv_predictions(subject)
        if cv is None:
            all_cv=False
        for i,name in enumerate([*(f"seed{s}" for s in SEEDS),"ensemble5"]):
            probabilities=R[i] if i<5 else run3_ensemble
            value=metrics(y,probabilities.argmax(1))
            test_pred=P[i].argmax(1) if i<5 else plain
            row={"subject":subject,"model":name,"run3_accuracy":value["accuracy"],"run3_ba":value["ba"],
                 "ensemble_minus_model_accuracy":before["accuracy"]-value["accuracy"],
                 "ensemble_minus_model_ba":before["ba"]-value["ba"],"test_move_n":int(test_pred.sum()),
                 "test_move_ratio":float(test_pred.mean()),"cv_accuracy":None,"cv_ba":None}
            if cv is not None:
                cy,cp=cv
                cv_value=metrics(cy,(cp[i] if i<5 else cp.mean(0)).argmax(1))
                row.update(cv_accuracy=cv_value["accuracy"],cv_ba=cv_value["ba"])
            seed_rows.append(row)
        mean_single_move=float(P.argmax(2).mean())
        distribution.append({"subject":subject,"n":40,"ensemble_move_n":int(plain.sum()),"ensemble_move_ratio":float(plain.mean()),
                             "mean_single_move_ratio":mean_single_move,"online_move_n":int(online.sum()),
                             "online_move_ratio":float(online.mean()),"ensemble_minus_half_pp":float((plain.mean()-.5)*100)})
        meta=json.loads((OUTPUT/"predictions"/f"{subject}.json").read_text(encoding="utf-8"))
        for i,row in enumerate(meta["test_rows"]):
            ID=subject_index*40+i
            mapping.append({"ID":ID,"subject":subject,"trial":i+1,"file":meta["test_file"],**row})
            diagnostics.append({"split":"test","subject":subject,"trial":i+1,"ID":ID,"p_rest":test_ensemble[i,0],
                                "p_move":test_ensemble[i,1],"online_move_threshold":threshold[i],
                                "centered_rest_score":centered[i,0],"centered_move_score":centered[i,1],
                                "ensemble_prediction":int(plain[i]),"online_prediction":int(online[i]),"truth":None})
        for i in range(10):
            diagnostics.append({"split":"Run3","subject":subject,"trial":i+1,"ID":None,
                                "p_rest":run3_ensemble[i,0],"p_move":run3_ensemble[i,1],
                                "online_move_threshold":run3_threshold[i],"centered_rest_score":run3_scores[i,0],
                                "centered_move_score":run3_scores[i,1],"ensemble_prediction":int(run3_plain[i]),
                                "online_prediction":int(run3_online[i]),"truth":int(y[i])})
        print("SUBJECT ENSEMBLE",subject,"Run3",before,"online",after,"test moves",int(plain.sum()),"/40",flush=True)
    if require_cv and not all_cv:
        raise RuntimeError("Genuine five-seed CV is incomplete; source-model training predictions are not CV.")
    seed_frame=pd.DataFrame(seed_rows)
    online_frame=pd.DataFrame(online_rows)
    move_frame=pd.DataFrame(distribution)
    online_delta=float(online_frame.delta_accuracy.mean())
    enabled=online_delta >= -.02-1e-12
    submission_frame(plain_labels).to_csv(OUTPUT/"submission_ensemble.csv",index=False,encoding="utf-8",lineterminator="\n")
    if enabled:
        submission_frame(online_labels).to_csv(OUTPUT/"submission_online.csv",index=False,encoding="utf-8",lineterminator="\n")
    else:
        assert not (OUTPUT/"submission_online.csv").exists(),"Stale online CSV must not be mistaken for enabled output."
    for name,frame in (("seed_summary",seed_frame),("online_run3",online_frame),("test_prediction_distribution",move_frame),
                       ("submission_map",pd.DataFrame(mapping)),("online_trial_diagnostics",pd.DataFrame(diagnostics))):
        frame.to_csv(OUTPUT/f"{name}.csv",index=False,encoding="utf-8-sig")
    decision={"enabled":enabled,"guard_metric":"17-subject mean Run3 accuracy","online_accuracy_change":online_delta,
              "online_ba_change":float(online_frame.delta_ba.mean()),"disable_if_drop_greater_than":.02,
              "first5_unchanged":True,"history_excludes_current_and_future":True,"CV_complete":all_cv,
              "submission_rows":680,"source_models_new":68,"source_models_reused_seed42":17,
              "additional_CV_models_new":340 if all_cv else None,"CV_models_reused_seed42":85,
              "ensemble_test_move_ratio":float(move_frame.ensemble_move_n.sum()/680),
              "online_test_move_ratio":float(move_frame.online_move_n.sum()/680),
              "mean5_single_test_move_ratio":float(move_frame.mean_single_move_ratio.mean()),
              "uploaded":False,"public_LB_score":None}
    _save_json(OUTPUT/"online_decision.json",decision)
    write_report(seed_frame,online_frame,move_frame,decision)
    print("ONLINE GUARD AND OUTPUTS",decision,flush=True)


def write_report(seed_frame,online_frame,move_frame,decision):
    summary=seed_frame.groupby("model",sort=False)[["run3_accuracy","run3_ba","cv_accuracy","cv_ba"]].mean().reset_index()
    summary.to_csv(OUTPUT/"metric_summary.csv",index=False,encoding="utf-8-sig")
    accuracy=seed_frame.pivot(index="subject",columns="model",values="run3_accuracy").reindex(columns=[*(f"seed{s}" for s in SEEDS),"ensemble5"])
    ba=seed_frame.pivot(index="subject",columns="model",values="run3_ba").reindex(columns=accuracy.columns)
    ensemble=summary.set_index("model").loc["ensemble5"]
    mean_single=summary.query("model!='ensemble5'")[["run3_accuracy","run3_ba"]].mean()
    online_status=("启用额外在线提交文件" if decision["enabled"] else "在线归一化下降超过2点，禁用，只生成纯集成提交文件")
    lines=["# V6 五种子集成与因果在线归一化提交", "", online_status+"。", "",
           "## 源模型与集成", "",markdown_table(summary), "",
           "17被试等权平均。CV与Run3仅记录，不用于删种子、挑checkpoint或放弃源模型。"
           "在线版本仅执行用户显式指定的Run3 accuracy下降超过2个百分点保护条件。", "",
           f"集成相对5个单模型均值：Run3 accuracy变化{100*(ensemble.run3_accuracy-mean_single.run3_accuracy):+.4f}点，"
           f"BA变化{100*(ensemble.run3_ba-mean_single.run3_ba):+.4f}点。", "",
           "### 逐被试Run3 accuracy", "",markdown_table(accuracy.reset_index()), "",
           "### 逐被试Run3 balanced accuracy", "",markdown_table(ba.reset_index()), "",
           "每个被试、每个单模型与集成的accuracy/BA差值均保存在seed_summary.csv的"
           "ensemble_minus_model_accuracy和ensemble_minus_model_ba列，正数表示集成较该种子更好。", "",
           "## 标准配置与检查点来源", "",
           "V6修复输入：cue前2秒到cue后5秒、8通道1750点，CAR、8–30Hz前向6阶Butterworth，"
           "每trial每通道首样本steady初值，随后z-score，无陷波/去趋势。EEGNet TimePool版2482参数，分类头624维。", "",
           "五种子42/43/44/45/46，所有参数统一Adam lr=1e-3、wd=0、batch16、100epoch，无早停，"
           "取最终epoch；无SSL初始化、无class weight/配额校正/scheduler/AMP。沿用原空间max-norm=1、head max-norm=0.25。"
           "没有沿用SSL实验encoder lr=1e-4，也没有沿用架构比较wd=0.01。", "",
           "17个seed42源模型及85个seed42折模型来自已核实的V6修复审计；补训68个新源模型。"
           "每个源模型只使用自己的Run1+2全部标签，S006为75条、S007为50条，其他通常100条。"
           "预测时5个softmax向量等权平均，严格使用全部5个种子。", "",
           "## 真实五种子CV记录", "",
           ("另补训340个折内模型：17被试×4新种子×5折。全部种子沿用同一KFold(5,shuffle=True,random_state=42)，"
            "每trial的五种子概率只来自都未见过该trial标签的对应折模型，拼回OOF后计算accuracy/BA。"
            "总计425个CV模型，绝不以完整源模型在训练集上的预测冒充CV。CV只记录，不筛选提交。"
            if decision["CV_complete"] else "真实五种子CV正在补齐；上表CV留空，不用完整源模型训练集预测填补。"), "",
           "## 因果在线归一化", "",
           "每被试/每session单独重置：第1–5条直接使用原始集成概率argmax；第t≥6条使用"
           "`score_t = p_t - mean(p_1,...,p_(t-1))`，再argmax。均值使用之前所有条的原始集成概率，"
           "先预测当前条，再把当前原始概率加入历史。不会读取未来trial、真实标签或其他被试历史。"
           "中心化后的值是score，可为负数，不冒充新softmax概率。模型全程eval/inference_mode，不更新权重或BN状态。", "",
           "Run3也按10条的原始顺序独立模拟，前5条不变。", "",markdown_table(online_frame), "",
           f"17被试Run3 accuracy平均变化 **{decision['online_accuracy_change']*100:+.4f}点**，"
           f"BA平均变化{decision['online_ba_change']*100:+.4f}点。启用保护条件预先固定以比赛accuracy为准，"
           "不按各被试分别选版本。**"+online_status+"。**", "",
           "Run3共170条中有85条应用中心化；测试680条中有595条应用中心化，其余均为各session的前5条。", "",
           "## 测试预测分布与提交顺序", "",markdown_table(move_frame), "",
           f"纯集成预测move占{decision['ensemble_test_move_ratio']:.4%}，相对50%偏移"
           f"{(decision['ensemble_test_move_ratio']-.5)*100:+.4f}个百分点；5个单模型平均预测move占"
           f"{decision['mean5_single_test_move_ratio']:.4%}。在线诊断版本move占{decision['online_test_move_ratio']:.4%}。"
           f"在线版相对50%的偏移为{(decision['online_test_move_ratio']-.5)*100:+.4f}个百分点。"
           "这些是预测比例，测试真实比例不可见；没有强制均衡。此前54.18%是旧A/B/C的15个模型平均预测比例，"
           "本轮配置不同，仅作历史参照。", "",
           "ID按S001、S002、…、S020中实际存在的17被试升序，每被试40条且按CSV cue_start先后排列；"
           "缺S008/S013/S015不造提交项，ID连续0–679。测试从cue_start−500到cue_start+1250提取1750点，"
           "与训练V6标签cue锚点对齐。输出仅ID,TARGET两列，TARGET严格为rest/move，UTF-8无BOM、不带DataFrame索引。", "",
           "## 官方页面与public LB状态", "",
           f"[官方Evaluation及提交顺序]({EVALUATION_URL})已在浏览器核实，官方用classification accuracy评分，"
           "并要求按被试及epoch顺序提交680项。官方概述说明可使用统一规则的运行时自适应归一化。"
           f"用户给出的[discussion750209]({DISCUSSION_URL})本次访问返回未找到，未宣称已核实该帖的具体回复。", "",
           "**仅生成本地文件，没有上传、没有消耗提交额度；public LB尚未验证、没有可报告分数。**"
           "由用户确认后手动上传。上传所得public LB应单独记录，不能把本地CV或Run3分数当作LB分数。", ""]
    if (OUTPUT/"verification.json").exists():
        check=json.loads((OUTPUT/"verification.json").read_text(encoding="utf-8"))
        lines.extend(["## 完整性", "",f"核对{check['unique_model_checkpoints']}个唯一模型检查点，"
                      f"共{check['finite_epoch_losses']}个有限epoch loss；其中新训408个、复用标准seed42共102个。"
                      "输入/标签/折分一致，所有保存参数及BN状态有限。因果函数所有前缀与完整序列结果相同，"
                      "实际提交逐ID与概率缓存及trial映射核对一致，680行、唯一连续ID、合法标签。", ""])
    lines.extend(["[纯集成提交](./submission_ensemble.csv)"+(" · [因果在线提交](./submission_online.csv)" if decision["enabled"] else ""), "",
                  "[逐种子与差值](./seed_summary.csv) · [预测分布](./test_prediction_distribution.csv) · "
                  "[在线逐trial诊断](./online_trial_diagnostics.csv) · [ID映射](./submission_map.csv) · [控制台](./console.log)", ""])
    (OUTPUT/"report.md").write_text("\n".join(lines),encoding="utf-8")


def verify():
    model_paths=set()
    loss_count=0
    guard_changes=[]
    initial_hashes={}
    for seed in SEEDS:
        seed_run(seed)
        initial_hashes[seed]=state_fingerprint(FixedHeadWindowEEGNet().state_dict())
    assert len(set(initial_hashes.values()))==5
    for subject in subjects():
        pair=[read_entry(subject,seed) for seed in SEEDS]
        assert all(e["fingerprint"]==pair[0]["fingerprint"] for e in pair)
        cv=cv_predictions(subject)
        assert cv is not None
        for seed,entry in zip(SEEDS,pair,strict=True):
            n=entry["source"]["train_n"]
            assert n==(75 if subject=="S006" else 50 if subject=="S007" else 100)
            for index,run in enumerate([entry["source"],*entry["folds"]]):
                saved=checkpoint_check(run,seed)
                assert saved["tag"]==("source" if index==0 else f"cv{index}")
                assert run["initial_state_sha256"]==initial_hashes[seed]
                if index:
                    assert run["train_n"]==len(run["train_indices"])
                    assert set(run["train_indices"]).isdisjoint(run["val_indices"])
                assert run["checkpoint"] not in model_paths
                model_paths.add(run["checkpoint"])
                loss_count+=len(run["history"])
        cached=np.load(OUTPUT/"predictions"/f"{subject}.npz")
        assert cached["test_probabilities"].shape==(5,40,2)
        assert cached["run3_probabilities"].shape==(5,10,2)
        run3_mean=cached["run3_probabilities"].mean(0)
        guard_changes.append(float(accuracy_score(cached["run3_truth"],causal_center(run3_mean)[0])
                                   -accuracy_score(cached["run3_truth"],run3_mean.argmax(1))))
        for key in ("test_probabilities","run3_probabilities"):
            assert np.isfinite(cached[key]).all()
            assert np.allclose(cached[key].sum(2),1.,atol=1e-6,rtol=0)
            mean=cached[key].mean(0)
            full=causal_center(mean)
            for end in range(1,len(mean)+1):
                prefix=causal_center(mean[:end])
                for a,b in zip(full,prefix,strict=True):
                    np.testing.assert_array_equal(a[:end],b)
            np.testing.assert_array_equal(full[0][:5],mean[:5].argmax(1))
    assert len(model_paths)==510 and loss_count==51000
    decision=json.loads((OUTPUT/"online_decision.json").read_text(encoding="utf-8"))
    assert abs(float(np.mean(guard_changes))-decision["online_accuracy_change"])<1e-12
    assert decision["enabled"]==bool(np.mean(guard_changes)>=-.02-1e-12)
    seed_table=pd.read_csv(OUTPUT/"seed_summary.csv")
    assert len(seed_table)==102 and seed_table[["cv_accuracy","cv_ba"]].notna().all().all()
    mapping=pd.read_csv(OUTPUT/"submission_map.csv")
    np.testing.assert_array_equal(mapping.ID.to_numpy(),np.arange(680))
    for i,subject in enumerate(subjects()):
        block=mapping.iloc[i*40:(i+1)*40]
        assert block.subject.eq(subject).all() and block.file.eq(subject+"_test.csv").all()
        assert block.start.sub(block.cue).eq(-500).all() and np.all(np.diff(block.cue)>0)
    frame=pd.read_csv(OUTPUT/"submission_ensemble.csv")
    validate_submission(frame)
    assert (OUTPUT/"submission_ensemble.csv").read_bytes().startswith(b"ID,TARGET\n")
    expected={s:np.load(OUTPUT/"predictions"/f"{s}.npz")["test_probabilities"].mean(0).argmax(1) for s in subjects()}
    pd.testing.assert_frame_equal(frame,submission_frame(expected))
    if decision["enabled"]:
        online_frame=pd.read_csv(OUTPUT/"submission_online.csv")
        validate_submission(online_frame)
        assert (OUTPUT/"submission_online.csv").read_bytes().startswith(b"ID,TARGET\n")
        expected_online={s:causal_center(np.load(OUTPUT/"predictions"/f"{s}.npz")["test_probabilities"].mean(0))[0] for s in subjects()}
        pd.testing.assert_frame_equal(online_frame,submission_frame(expected_online))
    config=json.loads((OUTPUT/"configuration.json").read_text(encoding="utf-8"))
    assert config["protocol"]==protocol()
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in config["protected_sha256"].items())
    result={"unique_model_checkpoints":510,"finite_epoch_losses":51000,"new_models":408,"reused_models":102,
            "new_source_models":68,"new_CV_models":340,"source_training_standard_lr":.001,"weight_decay":0.,
            "SSL_weights_used":False,"all_saved_weights_finite":True,"all_causal_prefixes_verified":True,
            "five_initializations_distinct_and_seed_effective":True,
            "submission_rows":680,"ID_range":[0,679],"TARGET_values":["rest","move"],
            "online_submission_enabled":decision["enabled"],"uploaded":False,"public_LB_score":None}
    _save_json(OUTPUT/"verification.json",result)
    write_report(pd.read_csv(OUTPUT/"seed_summary.csv"),pd.read_csv(OUTPUT/"online_run3.csv"),
                 pd.read_csv(OUTPUT/"test_prediction_distribution.csv"),decision)
    print("VERIFICATION",result,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict-only",action="store_true")
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/"console.log").open("a",encoding="utf-8",buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout,handle)),contextlib.redirect_stderr(Transcript(sys.stderr,handle)):
            _prepare_runtime()
            if args.verify_only:
                verify()
            else:
                collect_predictions()
                build_outputs(require_cv=not args.predict_only)


if __name__=="__main__":
    main()
