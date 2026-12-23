"""Only the frequency band and raw cue window differ between the three views."""

from dataclasses import dataclass

import numpy as np

from preprocess import zscore_per_trial
from preprocess_v2 import common_average_reference, forward_bandpass


@dataclass(frozen=True)
class View:
    low: float
    high: float
    pre_sec: float

    @property
    def points(self):
        return int((5+self.pre_sec)*250)


VIEWS={"A":View(8.,30.,2.),"B":View(4.,40.,2.),"C":View(8.,30.,0.)}
COMBINATIONS=("A","B","C","AB","AC","BC","ABC")


def preprocess_view(raw,view):
    spec=VIEWS[view]
    if raw.ndim!=3 or raw.shape[1:]!=(8,spec.points):
        raise ValueError(f"{view} requires raw (n,8,{spec.points}) EEG.")
    values=common_average_reference(raw)
    values=forward_bandpass(values,spec.low,spec.high,fs=250,order=6,initial_state="steady")
    result=zscore_per_trial(values.astype(np.float32))
    assert result.shape==raw.shape and result.dtype==np.float32 and np.isfinite(result).all()
    return result


def select_views(cv_means):
    """Global CV-only selection, with fixed boundary/tie conventions."""
    score=float(cv_means["ABC"])
    contributions={v:score-float(cv_means["".join(x for x in "ABC" if x!=v)]) for v in "ABC"}
    if score>=.78-1e-12:
        selected="ABC"
        verdict="三视图CV mean达到0.78，保留ABC并生成因果在线提交。"
    elif score>.75+1e-12:
        selected=max(("AB","AC","BC"),key=lambda key:float(cv_means[key]))
        if float(cv_means[selected])<=.75+1e-12:
            verdict="三视图处于0.75–0.78，但贡献最大两视图重集成仍≤0.75；停止本轮，不生成提交。"
            selected=None
        else:
            verdict="三视图处于0.75–0.78，保留贡献最大的"+selected+"两视图并生成因果在线候选提交。"
    else:
        selected=None
        verdict="三视图CV mean≤0.75，按预设判据判定本轮多视图无效，停止加视图；下一步转外部数据预训练。"
    return {"selected":selected,"ABC_cv_mean":score,"contributions":contributions,
            "target_met":bool(selected is not None and cv_means[selected]>=.78-1e-12),"verdict":verdict,
            "selection_metric":"17-subject mean OOF CV accuracy","Run3_used":False,"test_used":False,
            "two_view_definition":"max mean CV pair, equivalent to dropping the smallest marginal contributor",
            "tie_order":["AB","AC","BC"],"move_ratio_target_used_for_selection":False}


def pearson(first,second):
    if np.std(first)==0 or np.std(second)==0:
        return None
    return float(np.corrcoef(first,second)[0,1])
