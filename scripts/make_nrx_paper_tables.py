"""The paper's tables, written from the result files as LaTeX tabulars into paper_ieee/tables/ (the floats and captions
stay in the section files):

    required_snr.tex      required SNR at 10% TBLER with 16-QAM, without and with power control, for all receivers
                          (the Large NRX retrained with 2, 3, and 8 iterations and the released one with 8), the
                          ablation with the current TB only, and the memory and filter in front of K-Best
    further_datasets.tex  TBLER at a fixed SNR on the two further datasets
    impairments.tex       required SNR with 16-QAM under power control with impairments
    latency.tex           median TensorRT latency on the A100

    python scripts/make_nrx_paper_tables.py             # write the tables
    python scripts/make_nrx_paper_tables.py --check     # exit 1 if a file is out of date

scripts/nrx_paper_recheck.py compares every cell with values it recomputes itself from the raw result files.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nrx_paper_numbers import (ROOT, CORE, classical, further, phase_jumps,  # noqa: E402
                               required_snr)

ROBUSTNESS = ROOT/"experiments/20261122_robustness/results"
IT = "$N_{\\mathrm{it}}=%d$"
NAMES = {"baseline_lslin_lmmse": "LS + LMMSE", "baseline_lmmse_kbest": "LMMSE + K-Best",
         "baseline_perf_csi_kbest": "Perf.-CSI + K-Best", "neural_rx_k2_trained": "Large NRX retrained, "+IT % 2,
         "neural_rx_k3_trained": "Large NRX retrained, "+IT % 3, "neural_rx_k8_trained": "Large NRX retrained, "+IT % 8,
         "frozen_cold_k8": "Released Large NRX, "+IT % 8, "pilot_memory": "Proposed NRX",
         "pilot_memory_emptied": "\\quad no memory", "pilot_memory_current_tb": "\\quad current TB only",
         "filter_kbest": "K-Best, memory and filter", "wiener_kbest": "K-Best, multi-slot LMMSE"}
SETTINGS = ("no_power_control", "power_control")
CONDITIONS = "UMi & Change & Gaps"


def number(value, digits=2):
    text = f"{value:.{digits}f}"
    return f"$-${text[1:]}" if text.startswith("-") else text


def row(label, values, digits=2):
    return " & ".join([label]+[number(v, digits) if v is not None else "--" for v in values])+" \\\\"


def required_snr_table():
    table = required_snr()[0]
    extra = classical()
    current = json.loads((ROOT/"experiments/20261118_test_evaluation/results/current_tb.json").read_text())
    value = {(s, c, m): table[s][c][m] for s in SETTINGS for c in CORE for m in table[s][c]}
    for s in SETTINGS:
        for c in CORE:
            value[s, c, "filter_kbest"] = extra[s][c]["filter_kbest_db"]
            value[s, c, "wiener_kbest"] = extra[s][c]["wiener_kbest_db"]
            value[s, c, "pilot_memory_current_tb"] = current[s][c]["required_snr_db"]["pilot_memory_current_tb"]
    groups = (("baseline_lslin_lmmse", "baseline_lmmse_kbest", "baseline_perf_csi_kbest"),
              ("neural_rx_k2_trained", "neural_rx_k3_trained", "neural_rx_k8_trained", "frozen_cold_k8"),
              ("pilot_memory", "pilot_memory_emptied", "pilot_memory_current_tb"), ("filter_kbest", "wiener_kbest"))
    lines = ["\\begin{tabular}{@{}l@{\\hspace{4pt}}rrr@{\\hspace{6pt}}rrr@{}}", "\\toprule",
             " & \\multicolumn{3}{c}{Without power control} & \\multicolumn{3}{c}{With power control} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}", f"Receiver & {CONDITIONS} & {CONDITIONS} \\\\"]
    for group in groups:
        lines.append("\\midrule")
        lines += [row(NAMES[m], [value[s, c, m] for s in SETTINGS for c in CORE]) for m in group]
    return lines+["\\bottomrule", "\\end{tabular}"]


def impairments_table():
    """Required SNR with 16-QAM under power control, in two blocks of a one-column table: without impairment and with
    a phase jump at every power step, then with a frequency offset and with TDD."""
    robust = json.loads((ROBUSTNESS/"summary.json").read_text())
    jumps = json.loads((ROOT/"experiments/20261118_test_evaluation/results/phase_jumps.json").read_text())
    pc = required_snr()[0]["power_control"]
    assert phase_jumps()                                     # the same file nrx_paper_numbers.py reads
    value = {"No impairment": lambda c, m: pc[c][m], "Phase jumps": lambda c, m: jumps[c]["required_snr_db"][m],
             "Frequency offset": lambda c, m: robust["cfo"][c]["required_snr_db"][m],
             "TDD": lambda c, m: robust["tdd_dddsu"][c]["required_snr_db"][m]}
    lines = ["\\begin{tabular}{@{}l@{\\hspace{4pt}}rrr@{\\hspace{6pt}}rrr@{}}", "\\toprule"]
    for first, second in (("No impairment", "Phase jumps"), ("Frequency offset", "TDD")):
        if first != "No impairment":
            lines.append("\\midrule")
        lines += [f" & \\multicolumn{{3}}{{c}}{{{first}}} & \\multicolumn{{3}}{{c}}{{{second}}} \\\\",
                  "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}", f"Receiver & {CONDITIONS} & {CONDITIONS} \\\\", "\\midrule"]
        lines += [row(NAMES[m], [value[k](c, m) for k in (first, second) for c in CORE])
                  for m in ("neural_rx_k2_trained", "pilot_memory", "pilot_memory_emptied")]
    return lines+["\\bottomrule", "\\end{tabular}"]


FURTHER_NAMES = {"historical_tdl_b100": "TDL-B100", "historical_tdl_c300": "TDL-C300", "natural_umi": "UMi",
                 "natural_uma": "UMa", "controlled_topology_change": "Channel change",
                 "schedule_gap_reentry": "Scheduling gaps", "close_los": "Close LOS UEs", "near_far": "Near-far UEs",
                 "ray_traced_munich": "Munich, ray-traced"}


def further_table():
    report = further()
    snr = json.loads((ROOT/"experiments/20261118_further_datasets/results/v2/protocol.json").read_text())
    import numpy as np
    points = np.load(ROOT/"experiments/20261118_further_datasets/results/v2/errors.npz")["snr_db"][:, 0]
    order = list(report["v2"])
    assert all(np.load(ROOT/"experiments/20261118_further_datasets/results/seed86/errors.npz")["snr_db"][:, 0]
               == points[:len(report["seed86"])]), "the datasets use different SNR points"
    assert snr["condition_order"][:len(order)] == order
    sub = "Rel. & Retr. & Prop. & No m."
    lines = ["\\begin{tabular}{@{}l@{\\hspace{4pt}}r@{\\hspace{6pt}}rrrr@{\\hspace{8pt}}rrrr@{}}", "\\toprule",
             " & SNR & \\multicolumn{4}{c}{Dataset 1} & \\multicolumn{4}{c}{Dataset 2} \\\\",
             "\\cmidrule(lr){3-6}\\cmidrule(l){7-10}", f"Condition & [dB] & {sub} & {sub} \\\\", "\\midrule"]
    for index, name in enumerate(order):
        values = []
        for dataset in ("v2", "seed86"):
            r = report[dataset].get(name)
            values += [100*r[k] if r else None for k in ("released_k8", "large_k8", "proposed", "no_memory")]
        lines.append(" & ".join([FURTHER_NAMES[name], f"{points[index]:.0f}"]
                                + [number(v, 1) if v is not None else "--" for v in values])
                     + " \\\\")
    return lines+["\\bottomrule", "\\end{tabular}"]


def latency_table():
    from nrx_paper_numbers import latency
    t = latency()
    values = [t[k] for k in ("large_k2_ms", "large_k3_ms", "large_k8_ms", "proposed_ms", "before_slot_ms",
                             "proposed_and_fit_ms", "proposed_overlapped_ms")]
    return ["\\begin{tabular}{@{}rrr@{\\hspace{10pt}}rrrr@{}}", "\\toprule",
            "\\multicolumn{3}{c}{Large NRX, $N_{\\mathrm{it}}$} & \\multicolumn{4}{c}{Proposed NRX} \\\\",
            "\\cmidrule(r){1-3}\\cmidrule(l){4-7}", "2 & 3 & 8 & Slot & Before & Sequential & Parallel \\\\", "\\midrule",
            " & ".join(number(v) for v in values)+" \\\\", "\\bottomrule", "\\end{tabular}"]


TABLES = {"required_snr": required_snr_table, "further_datasets": further_table, "impairments": impairments_table,
          "latency": latency_table}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    folder = ROOT/"paper_ieee/tables"
    folder.mkdir(exist_ok=True)
    stale = []
    for name, make in TABLES.items():
        content = "% written by scripts/make_nrx_paper_tables.py; do not edit\n" + "\n".join(make()) + "\n"
        path = folder/f"{name}.tex"
        if args.check:
            if not path.exists() or path.read_text() != content:
                stale.append(name)
        else:
            path.write_text(content)
    if args.check:
        print("tables out of date:", stale or "none")
        raise SystemExit(1 if stale else 0)


if __name__ == "__main__":
    main()
