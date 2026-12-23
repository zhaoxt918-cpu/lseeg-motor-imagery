"""OOF-only global view selection, diversity records, and causal CSV export."""

import argparse
import contextlib
from itertools import combinations
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
import torch

from benchmark_training import state_fingerprint
from bench_dl_input import FixedHeadWindowEEGNet, array_hash
from data_utils import load_run
from diagnose_training import cv_folds, seed_run
from ensemble_utils import causal_center, submission_frame, validate_submission
from evaluate import ROOT, _prepare_runtime, _save_json
from multiview_utils import COMBINATIONS, VIEWS, pearson, preprocess_view, select_views
from preprocess_v2 import extract_cue_windows
from run_cross_run_validation import markdown_table
from run_evaluation import Transcript
from test_load_all_subjects import discover_subjects
from train_multiview import OUTPUT, SEEDS, VERSION, check_run, protocol, read_entry


def subjects():
    return discover_subjects(ROOT/"Training set")


def metric(y,p):
    pred=np.asarray(p).argmax(1)
    return {"accuracy":float(accuracy_score(y,pred)),"ba":float(balanced_accuracy_score(y,pred))}


def load_cv(subject,view):
    entries=[read_entry(subject,view,s) for s in SEEDS]
    assert all(e.get("complete") and len(e["folds"])==5 and e["source"] is not None for e in entries)
    assert all(e["fingerprint"]==entries[0]["fingerprint"] for e in entries)
    n=entries[0]["source"]["train_n"]
    truth=np.full(n,-1,dtype=np.int64)
    P=np.empty((3,n,2),dtype=np.float64)
    for i,entry in enumerate(entries):
        coverage=np.zeros(n,dtype=np.int64)
        for run,(train,val) in zip(entry["folds"],cv_folds(n),strict=True):
            assert run["train_indices"]==train.tolist() and run["val_indices"]==val.tolist()
            y=np.asarray(run["final_metrics"]["truth"],dtype=np.int64)
            if i==0:
                truth[val]=y
            else:
                np.testing.assert_array_equal(truth[val],y)
            p=np.asarray(run["final_metrics"]["p_move"],dtype=np.float64)
            P[i,val]=np.column_stack((1-p,p))
            coverage[val]+=1
        assert (coverage==1).all()
    assert (truth>=0).all() and np.isfinite(P).all()
    return truth,P


def freeze_cv():
    (OUTPUT/"predictions").mkdir(parents=True,exist_ok=True)
    view_rows,integration_rows,correlations=[],[],[]
    pooled={v:[] for v in VIEWS}
    for subject in subjects():
        views={}
        reference=None
        archive={}
        for view in VIEWS:
            y,P=load_cv(subject,view)
            if reference is not None:
                np.testing.assert_array_equal(reference,y)
            reference=y
            views[view]=P.mean(0)
            archive[view]=P
            pooled[view].append(views[view][:,1])
            for name,prob in [*((f"seed{s}",P[i]) for i,s in enumerate(SEEDS)),("ensemble3",views[view])]:
                result=metric(y,prob)
                view_rows.append({"subject":subject,"view":view,"model":name,
                                  "cv_accuracy":result["accuracy"],"cv_ba":result["ba"]})
        np.savez_compressed(OUTPUT/"predictions"/f"{subject}_cv.npz",truth=reference,**archive)
        for combo in COMBINATIONS:
            result=metric(reference,np.stack([views[v] for v in combo]).mean(0))
            integration_rows.append({"subject":subject,"views":combo,"cv_accuracy":result["accuracy"],"cv_ba":result["ba"]})
        for first,second in combinations(VIEWS,2):
            correlations.append({"subject":subject,"pair":first+second,"n":len(reference),
                                 "pearson_p_move":pearson(views[first][:,1],views[second][:,1]),
                                 "prediction_disagreement":float(np.mean(views[first].argmax(1)!=views[second].argmax(1)))})
    cv_views=pd.DataFrame(view_rows)
    cv_integrations=pd.DataFrame(integration_rows)
    cv_views.to_csv(OUTPUT/"view_cv.csv",index=False,encoding="utf-8-sig")
    cv_integrations.to_csv(OUTPUT/"integration_cv.csv",index=False,encoding="utf-8-sig")
    means=cv_integrations.groupby("views").cv_accuracy.mean().to_dict()
    selection=select_views(means)
    selection["all_cv_means"]=means
    selection["protocol"]=protocol()
    path=OUTPUT/"CV_selection_before_Run3_test.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))==selection
    else:
        _save_json(path,selection)
    correlations=pd.DataFrame(correlations)
    correlations.to_csv(OUTPUT/"view_correlations.csv",index=False,encoding="utf-8-sig")
    rows=[]
    for first,second in combinations(VIEWS,2):
        pair=first+second
        frame=correlations.query("pair==@pair")
        rows.append({"pair":pair,"pooled_pearson_p_move":pearson(np.concatenate(pooled[first]),np.concatenate(pooled[second])),
                     "subject_pearson_mean":frame.pearson_p_move.mean(),"subject_pearson_median":frame.pearson_p_move.median(),
                     "undefined_subject_correlations":int(frame.pearson_p_move.isna().sum()),
                     "subject_disagreement_mean":frame.prediction_disagreement.mean()})
    pd.DataFrame(rows).to_csv(OUTPUT/"correlation_summary.csv",index=False,encoding="utf-8-sig")
    print("FROZEN CV SELECTION BEFORE RUN3/TEST",selection,flush=True)
    print("CV SUMMARY\n"+cv_integrations.groupby("views")[["cv_accuracy","cv_ba"]].agg(["median","mean"]).to_string(),flush=True)
    return selection,cv_views,cv_integrations


@torch.inference_mode()
def predict(model,X):
    assert X.dtype==np.float32 and X.shape[1] ==8 and X.shape[-1] in (1250,1750) and np.isfinite(X).all()
    model.eval()
    before=state_fingerprint(model.state_dict())
    result=[]
    for start in range(0,len(X),16):
        logits=model(torch.from_numpy(X[start:start+16]).unsqueeze(1).cuda())
        assert bool(torch.isfinite(logits).all())
        result.append(logits.softmax(1).cpu().numpy().astype(np.float64))
    assert before==state_fingerprint(model.state_dict())
    P=np.concatenate(result)
    assert np.isfinite(P).all() and np.allclose(P.sum(1),1.,atol=1e-6,rtol=0)
    return P


def load_windows(path,unlabeled):
    df,cols=load_run(path)
    long,y,rows=extract_cue_windows(df,cols,2.,unlabeled=unlabeled)
    short,ys,short_rows=extract_cue_windows(df,cols,0.,unlabeled=unlabeled)
    np.testing.assert_array_equal(long[...,500:],short)
    if unlabeled:
        assert y is None and ys is None and len(long)==40
    else:
        np.testing.assert_array_equal(y,ys)
        assert len(long)==10
    assert [r["cue"] for r in rows]==[r["cue"] for r in short_rows]
    return {"long":long,"short":short},y,{"A":rows,"B":rows,"C":short_rows}


def collect_predictions():
    for subject in subjects():
        path=OUTPUT/"predictions"/f"{subject}_source.npz"
        meta_path=OUTPUT/"predictions"/f"{subject}_source.json"
        if path.exists() and meta_path.exists():
            continue
        raw_test,_,test_rows=load_windows(ROOT/"Single subject test set"/f"{subject}_test.csv",True)
        raw_run3,y,run3_rows=load_windows(ROOT/"Training set"/f"{subject}-003_eeg.csv",False)
        values={"truth":y}
        hashes={}
        A_parent=np.load(ROOT/"reports/ensemble_submit/predictions"/f"{subject}.npz")
        A_meta=json.loads((ROOT/"reports/ensemble_submit/predictions"/f"{subject}.json").read_text(encoding="utf-8"))
        for view in VIEWS:
            X_test=preprocess_view(raw_test["short" if view=="C" else "long"],view)
            X_run3=preprocess_view(raw_run3["short" if view=="C" else "long"],view)
            if view=="A":
                assert array_hash(X_test)==A_meta["test_X_sha256"] and array_hash(X_run3)==A_meta["run3_X_sha256"]
                np.testing.assert_array_equal(A_parent["run3_truth"],y)
                assert A_meta["seeds"][:3]==list(SEEDS)
                values["A_test"]=A_parent["test_probabilities"][:3]
                values["A_run3"]=A_parent["run3_probabilities"][:3]
            else:
                test_probs,run3_probs=[],[]
            view_hashes=[]
            for i,seed in enumerate(SEEDS):
                entry=read_entry(subject,view,seed)
                checkpoint=Path(entry["source"]["checkpoint"])
                digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                view_hashes.append(digest)
                if view=="A":
                    assert digest==A_meta["source_model_sha256"][i]
                    continue
                saved=check_run(entry["source"],view,seed)
                model=FixedHeadWindowEEGNet().cuda()
                model.load_state_dict(saved["last_state"],strict=True)
                test_probs.append(predict(model,X_test))
                run3_probs.append(predict(model,X_run3))
                del model
            if view!="A":
                values[view+"_test"]=np.stack(test_probs)
                values[view+"_run3"]=np.stack(run3_probs)
            hashes[view]=view_hashes
        np.savez_compressed(path,**values)
        _save_json(meta_path,{"subject":subject,"seeds":list(SEEDS),"source_model_sha256":hashes,
                   "test_rows":test_rows,"Run3_rows":run3_rows,"test_targets":None,
                   "A_source_probabilities_reused":True,"inference_updates":False})
        print(f"RECORDED {subject}: all3 views x3 seeds, Run3=10, test=40, frozen source weights.",flush=True)


def build_results(selection,cv_views,cv_integrations):
    view_rows,integration_rows,distribution=[],[],[]
    selected_predictions={}
    for subject in subjects():
        cached=np.load(OUTPUT/"predictions"/f"{subject}_source.npz")
        y=cached["truth"]
        for view in VIEWS:
            for i,model in enumerate([*(f"seed{s}" for s in SEEDS),"ensemble3"]):
                R=cached[view+"_run3"][i] if i<3 else cached[view+"_run3"].mean(0)
                T=cached[view+"_test"][i] if i<3 else cached[view+"_test"].mean(0)
                result=metric(y,R)
                cv=cv_views.query("subject==@subject and view==@view and model==@model").iloc[0]
                view_rows.append({**cv.to_dict(),"run3_accuracy":result["accuracy"],"run3_ba":result["ba"],
                                  "test_move_ratio":float(T.argmax(1).mean()),"points":VIEWS[view].points})
        for combo in COMBINATIONS:
            R=np.stack([cached[v+"_run3"].mean(0) for v in combo]).mean(0)
            T=np.stack([cached[v+"_test"].mean(0) for v in combo]).mean(0)
            original=metric(y,R)
            run3_online,_,_=causal_center(R)
            online_metric={"accuracy":float(accuracy_score(y,run3_online)),"ba":float(balanced_accuracy_score(y,run3_online))}
            test_online,_,_=causal_center(T)
            cv=cv_integrations.query("subject==@subject and views==@combo").iloc[0]
            row={**cv.to_dict(),"run3_accuracy":original["accuracy"],"run3_ba":original["ba"],
                 "run3_online_accuracy":online_metric["accuracy"],"run3_online_ba":online_metric["ba"],
                 "test_move_n":int(T.argmax(1).sum()),"test_online_move_n":int(test_online.sum()),
                 "selected":combo==selection["selected"]}
            integration_rows.append(row)
            if combo==selection["selected"]:
                selected_predictions[subject]=test_online
                distribution.append({"subject":subject,"selected_views":combo,"test_n":40,
                                     "raw_move_n":row["test_move_n"],"online_move_n":row["test_online_move_n"],
                                     "online_move_ratio":float(test_online.mean())})
            print("INTEGRATION",subject,combo,"CV",row["cv_accuracy"],"Run3",row["run3_accuracy"],
                  "onlineRun3",row["run3_online_accuracy"],"test_online_move_n",row["test_online_move_n"],flush=True)
    view_frame=pd.DataFrame(view_rows)
    integration_frame=pd.DataFrame(integration_rows)
    view_frame.to_csv(OUTPUT/"view_results.csv",index=False,encoding="utf-8-sig")
    integration_frame.to_csv(OUTPUT/"integration_results.csv",index=False,encoding="utf-8-sig")
    summary=integration_frame.groupby("views").agg(cv_accuracy_median=("cv_accuracy","median"),cv_accuracy_mean=("cv_accuracy","mean"),
        cv_ba_median=("cv_ba","median"),cv_ba_mean=("cv_ba","mean"),run3_accuracy_mean=("run3_accuracy","mean"),
        run3_ba_mean=("run3_ba","mean"),run3_online_accuracy_mean=("run3_online_accuracy","mean"),
        run3_online_ba_mean=("run3_online_ba","mean"),
        test_move_n=("test_move_n","sum"),test_online_move_n=("test_online_move_n","sum")).reindex(COMBINATIONS)
    summary["test_move_ratio"]=summary.test_move_n/680
    summary["test_online_move_ratio"]=summary.test_online_move_n/680
    summary.to_csv(OUTPUT/"integration_summary.csv",encoding="utf-8-sig")
    status={"selection":selection["selected"],"CV_target_met":selection["target_met"],"submission_created":False,
            "uploaded":False,"public_LB_score":None,"move_ratio_target":[.48,.53],"distribution_tuned":False}
    if selection["selected"] is not None:
        frame=submission_frame(selected_predictions)
        frame.to_csv(OUTPUT/"submission_v2.csv",index=False,encoding="utf-8",lineterminator="\n")
        ratio=float((frame.TARGET=="move").mean())
        status.update(submission_created=True,rows=680,move_ratio=ratio,move_ratio_target_met=bool(.48<=ratio<=.53))
        pd.DataFrame(distribution).to_csv(OUTPUT/"test_prediction_distribution.csv",index=False,encoding="utf-8-sig")
    else:
        assert not (OUTPUT/"submission_v2.csv").exists(),"Do not leave an ineligible stale submission."
        status["ABC_diagnostic_online_move_ratio"]=float(summary.loc["ABC","test_online_move_ratio"])
    _save_json(OUTPUT/"submission_status.json",status)
    write_report(view_frame,integration_frame,summary,selection,status)


def write_report(view_frame,integration_frame,summary,selection,status):
    corr=pd.read_csv(OUTPUT/"correlation_summary.csv")
    per_view=view_frame.groupby(["view","model"]).agg(cv_accuracy_median=("cv_accuracy","median"),
             cv_accuracy_mean=("cv_accuracy","mean"),cv_ba_median=("cv_ba","median"),cv_ba_mean=("cv_ba","mean"),
             run3_accuracy_mean=("run3_accuracy","mean"),run3_ba_mean=("run3_ba","mean")).reset_index()
    per_view.to_csv(OUTPUT/"view_summary.csv",index=False,encoding="utf-8-sig")
    contrib=pd.DataFrame([{"view":v,"marginal_cv_gain":selection["contributions"][v],
                           "marginal_gain_pp":100*selection["contributions"][v]} for v in VIEWS])
    narrow=integration_frame.pivot(index="subject",columns="views",values="cv_accuracy").reindex(columns=COMBINATIONS)
    cv_columns=["cv_accuracy_median","cv_accuracy_mean","cv_ba_median","cv_ba_mean"]
    lines=["# 固定三视图 EEGNet 集成", "",selection["verdict"], "",
           "## CV主结果", "",markdown_table(summary[cv_columns].reset_index()), "",
           "每被试每seed使用相同5折的最终epoch OOF概率；视图内3种子等权平均，然后视图间等权平均。"
           "先在各被试自己的Run1+2 OOF上计算accuracy/BA，再对17被试等权取median/mean。"
           "本轮主判据是CV accuracy mean，非pooled试次数加权结果。"
           "CV与前轮同口径，使用未中心化的OOF概率集成；因果在线归一化单独记录在Run3/测试上。", "",
           "用户提供前次public LB：在线版0.72、纯集成0.69；前次A五种子CV mean=0.7402。"
           "本轮A只用42/43/44三个种子，新的组合不是把前次五种子A与其他三种子视图混用。"
           "本轮没有上传，未把旧LB当作新提交的分数。", "",
           "## 单视图、单种子与视图内集成", "",markdown_table(per_view), "",
           "完整逐被试、逐视图、逐种子及视图内三种子集成见view_results.csv。", "",
           "## 视图多样性", "",markdown_table(corr), "",
           "相关性计算对象为各视图三种子平均后的OOF p(move)。pooled列合并全部1625个OOF trial；"
           "subject列先各被试独立计算Pearson，再给17被试的mean/median。"
           "同时报告硬预测不一致率；常量概率时相关性留空并计数，不填成0。逐被试数据保存在view_correlations.csv。", "",
           "## 贡献与预先固定的选择", "",markdown_table(contrib), "",
           "视图贡献定义为CV mean(ABC)−CV mean(去掉该视图)。三视图若处于0.75–0.78，"
           "去掉贡献最小的视图，等价于从AB/AC/BC中保留CV mean最高的一对；同分固定AB、AC、BC顺序。"
           "该选择对全部被试统一，不逐被试挑视图，不调连续权重。", "",
           "ABC≥0.78保留三视图并生成提交；0.75<ABC<0.78只保留贡献最大的两视图。"
           "若所选两视图仍≤0.75则停止、不生成提交；若仍在0.75–0.78则生成候选并明确目标尚未达到。"
           "ABC≤0.75按预设判据停止，不加视图，下一步方向为外部数据预训练。"
           "本任务只完成固定矩阵，不自动开始新的外部数据实验。", "",
           "**"+selection["verdict"]+"**", "", "CV≥0.78目标是否达到："+str(selection["target_met"])+"。", "",
           "全部CV选择已在读取本轮Run3/测试预测之前保存；Run3与测试move比例不参与选视图、选seed或调参。", "",
           "## 逐被试CV accuracy", "",markdown_table(narrow.reset_index()), "",
           "## 输入与公平性", "",
           "A：8–30Hz、cue前2秒至cue后5秒1750点；B：4–40Hz、同一1750点窗口；"
           "C：8–30Hz、cue后0至5秒1250点。三个视图都先从原始EEG取对应窗口，再CAR、"
           "逐trial/通道前向6阶Butterworth并以本trial首样本steady初始化，float32后逐trial/通道z-score。"
           "没有陷波、多项式去趋势、跨trial滤波状态或time特征。C不是裁剪已经滤波/标准化后的A。", "",
           "网络均为同一TimePool版EEGNet，分类头624维、2482参数；1250点走原avg_pool8，"
           "1750点走adaptive_avg_pool到39。所有参数Adam lr=1e-3、wd=0、batch16、100epoch、"
           "无早停、最终epoch权重；无SSL/TTA/AMP/scheduler/class weight/配额校正。"
           "三seed为42/43/44，KFold(5,shuffle=True,random_state=42)仅在各被试Run1+2内划分，"
           "各视图的标签、折分和每epoch样本顺序相同。", "",
           "A复用306个已核实模型（255CV+51全量源模型），B/C新训612个（510CV+102源模型）。"
           "S006按75条、S007按50条，其他100条。源模型只使用本被试自己的全部Run1+2标签。"
           "Run3仅在CV选择冻结后记录，不作否决。", "",
           "## 因果在线归一化与预测分布", "",
           "保留前次因果规则：每被试、每session的前5个trial直接argmax；第6个起当前集成概率"
           "减去之前所有trial的原始集成概率均值后argmax。先预测再加入当前概率，不读取当前以后的trial，"
           "不使用标签，不更新模型参数或BN状态。本轮不再应用旧Run3下降2点的否决条件。", ""]
    lines.extend(["### Run3参考记录", "",markdown_table(summary[["run3_accuracy_mean","run3_ba_mean",
                  "run3_online_accuracy_mean","run3_online_ba_mean"]].reset_index()), "",
                  "### 各组合测试预测比例", "",markdown_table(summary[["test_move_ratio","test_online_move_ratio"]].reset_index()), ""])
    if selection["selected"] is not None:
        selected=selection["selected"]
        previous=pd.read_csv(ROOT/"reports/ensemble_submit/metric_summary.csv").set_index("model").loc["ensemble5","cv_accuracy"]
        lines.extend([f"所选{selected} CV mean={summary.loc[selected,'cv_accuracy_mean']:.6f}，"
                      f"相对本轮A三种子变化{100*(summary.loc[selected,'cv_accuracy_mean']-summary.loc['A','cv_accuracy_mean']):+.4f}点，"
                      f"相对前次A五种子变化{100*(summary.loc[selected,'cv_accuracy_mean']-previous):+.4f}点。"
                      "两种基线的种子数不同，分别列示。", ""])
    if status["submission_created"]:
        lines.extend(["选定视图："+status["selection"]+"。提交预测move比例为"
                      f"**{status['move_ratio']:.4%}**，48–53%目标是否满足：{status['move_ratio_target_met']}。"
                      "没有为进入目标区间调整阈值、配额或视图权重。", "",
                      markdown_table(pd.read_csv(OUTPUT/"test_prediction_distribution.csv")), "",
                      "已生成[submission_v2.csv](./submission_v2.csv)：680行、ID连续0–679、TARGET为rest/move，"
                      "按实际17被试升序及每文件cue_start顺序排列。**没有自动上传，尚无本轮public LB分数。**", ""])
    else:
        lines.extend(["按预先固定CV停止条件，没有生成submission_v2.csv。"
                      f"ABC在线预测move比例仅作诊断记录：{status['ABC_diagnostic_online_move_ratio']:.4%}。"
                      "没有根据测试预测比例回头改选视图或调参。", ""])
    if (OUTPUT/"verification.json").exists():
        check=json.loads((OUTPUT/"verification.json").read_text(encoding="utf-8"))
        lines.extend(["## 完整性", "",f"独立核对{check['unique_checkpoints']}个唯一模型、"
                      f"{check['finite_epoch_losses']}个有限epoch loss；新训612个、复用306个。"
                      "参数量2482、分类头624、全部100epoch、所有保存权重与BN状态有限。"
                      "A输入逐位一致，B/C只改频段/原始窗口，所有视图标签/折分一致；"
                      "原有模型、数据提取与预处理默认源码保持不变。", ""])
    lines.extend(["[逐视图结果](./view_results.csv) · [各组合逐被试结果](./integration_results.csv) · "
                  "[组合汇总](./integration_summary.csv) · [视图相关性](./correlation_summary.csv) · "
                  "[CV选择冻结记录](./CV_selection_before_Run3_test.json) · [控制台](./console.log)", ""])
    (OUTPUT/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print("INTEGRATION SUMMARY\n"+summary.to_string(),flush=True)
    print("FINAL SELECTION",selection["selected"],selection["verdict"],status,flush=True)


def verify():
    selection=json.loads((OUTPUT/"CV_selection_before_Run3_test.json").read_text(encoding="utf-8"))
    status=json.loads((OUTPUT/"submission_status.json").read_text(encoding="utf-8"))
    paths=set()
    losses=0
    expected_initial={}
    for seed in SEEDS:
        seed_run(seed)
        expected_initial[seed]=state_fingerprint(FixedHeadWindowEEGNet().state_dict())
    assert len(set(expected_initial.values()))==3
    for subject in subjects():
        label_hashes=set()
        for view in VIEWS:
            for seed in SEEDS:
                entry=read_entry(subject,view,seed)
                assert entry["complete"] and entry["protocol"]==protocol()
                label_hashes.add(entry["fingerprint"]["y"])
                n=entry["source"]["train_n"]
                assert n==(75 if subject=="S006" else 50 if subject=="S007" else 100)
                assert entry["shape"]==[n,8,VIEWS[view].points]
                for fold,(train,val) in zip(entry["folds"],cv_folds(n),strict=True):
                    assert fold["train_indices"]==train.tolist() and fold["val_indices"]==val.tolist()
                    assert len(set(fold["final_metrics"]["truth"]))==2
                for index,run in enumerate([entry["source"],*entry["folds"]]):
                    saved=check_run(run,view,seed)
                    assert saved["tag"]==("source" if index==0 else f"cv{index}")
                    assert run["initial_state_sha256"]==expected_initial[seed]
                    assert run["checkpoint"] not in paths
                    paths.add(run["checkpoint"])
                    losses+=len(run["history"])
        assert len(label_hashes)==1
    assert len(paths)==918 and losses==91800
    summary=pd.read_csv(OUTPUT/"integration_summary.csv").set_index("views")
    expected=select_views(summary.cv_accuracy_mean.to_dict())
    assert expected["selected"]==selection["selected"] and expected["target_met"]==selection["target_met"]
    if selection["selected"] is not None:
        predicted={}
        for subject in subjects():
            cached=np.load(OUTPUT/"predictions"/f"{subject}_source.npz")
            P=np.stack([cached[v+"_test"].mean(0) for v in selection["selected"]]).mean(0)
            full=causal_center(P)
            for end in range(1,41):
                prefix=causal_center(P[:end])
                for a,b in zip(full,prefix,strict=True):
                    np.testing.assert_array_equal(a[:end],b)
            predicted[subject]=full[0]
        frame=pd.read_csv(OUTPUT/"submission_v2.csv")
        validate_submission(frame)
        pd.testing.assert_frame_equal(frame,submission_frame(predicted))
        assert (OUTPUT/"submission_v2.csv").read_bytes().startswith(b"ID,TARGET\n")
    else:
        assert not (OUTPUT/"submission_v2.csv").exists()
    config=json.loads((OUTPUT/"configuration.json").read_text(encoding="utf-8"))
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in config["protected_sha256"].items())
    previous=json.loads((ROOT/"reports/ensemble_submit/configuration.json").read_text(encoding="utf-8"))
    for name in ("model.py","preprocess.py","preprocess_v2.py","data_utils.py","bench_dl_input.py","test_model.py","ensemble_utils.py"):
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==previous["protected_sha256"][name]
    result={"unique_checkpoints":918,"finite_epoch_losses":91800,"new_models":612,"reused_A_models":306,
            "all_saved_states_finite":True,"all_models_parameters":2482,"all_heads_features":624,
            "same_original_folds_and_labels":True,"CV_only_global_selection":True,"Run3_used_for_selection":False,
            "test_move_ratio_tuned":False,"selected":selection["selected"],"submission_created":status["submission_created"],
            "uploaded":False}
    _save_json(OUTPUT/"verification.json",result)
    print("VERIFIED",result,flush=True)
    write_report(pd.read_csv(OUTPUT/"view_results.csv"),pd.read_csv(OUTPUT/"integration_results.csv"),summary,selection,status)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/"console.log").open("a",encoding="utf-8",buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout,handle)),contextlib.redirect_stderr(Transcript(sys.stderr,handle)):
            _prepare_runtime()
            if args.verify_only:
                verify()
            else:
                selection,views,integrations=freeze_cv()
                collect_predictions()
                build_results(selection,views,integrations)


if __name__=="__main__":
    main()
