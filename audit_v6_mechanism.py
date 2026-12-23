"""Quantify the deterministic DC startup component, without training."""

import json

import numpy as np
import pandas as pd

from audit_v6_input import OUTPUT
from data_utils import load_run
from evaluate import ROOT, _save_json
from preprocess_v2 import common_average_reference, extract_cue_windows, forward_bandpass


def main():
    df, cols = load_run(ROOT / "Training set/S001-001_eeg.csv")
    raw, _, _ = extract_cue_windows(df, cols, 2.)
    car = common_average_reference(raw[:1])
    zero = forward_bandpass(car)
    steady = forward_bandpass(car, initial_state="steady")
    dc_response = forward_bandpass(np.broadcast_to(car[..., :1], car.shape))
    item = {"zero_filter_rms": float(np.sqrt(np.mean(zero ** 2))),
            "dc_response_rms": float(np.sqrt(np.mean(dc_response ** 2))),
            "steady_filter_rms": float(np.sqrt(np.mean(steady ** 2))),
            "zero_vs_dc_response_pearson": float(np.corrcoef(zero.ravel(), dc_response.ravel())[0, 1]),
            "zero_equals_steady_plus_DC_max_abs_error": float(np.max(np.abs(zero - steady - dc_response))),
            "dc_response_to_zero_energy_ratio": float(np.sum(dc_response ** 2) / np.sum(zero ** 2))}
    _save_json(OUTPUT / "DC_startup_decomposition.json", item)
    evidence = json.loads((OUTPUT / "audit_evidence.json").read_text(encoding="utf-8"))
    # Missing reference means no correlation was computed, not correlation=1.
    for record in evidence["records"]:
        if record["step"] == 3 and "pearson_vs_V2" in record:
            record["pearson_vs_V2"] = None
    _save_json(OUTPUT / "audit_evidence.json", evidence)
    pd.DataFrame(evidence["records"]).to_csv(OUTPUT / "audit_steps.csv", index=False, encoding="utf-8-sig")
    print("DC STARTUP DECOMPOSITION", item)
    with (OUTPUT / "console.log").open("a", encoding="utf-8") as handle:
        handle.write("\nSTEP3 display clarification: Pearson fields without a supplied V2 reference are uncomputed; CSV/JSON use null.\n")
        handle.write("DC STARTUP DECOMPOSITION " + json.dumps(item) + "\n")


if __name__ == "__main__":
    main()
