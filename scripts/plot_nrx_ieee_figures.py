"""Figures of the paper (paper_ieee/figures): the architecture (Fig. 1), the TBLER curves (Fig. 2), the memory gain vs.
Doppler (Fig. 3), and the modulation summary (Fig. 4).

modulations_summary: required SNR at 10% TBLER of the stateless NRXs relative to the proposed NRX, for QPSK (MCS 9),
16-QAM (MCS 14) and 64-QAM (MCS 19), without and with power control, one marker per test condition. 16-QAM from the
16-QAM evaluation (plot_nrx_paper_figures.load_summary), QPSK and 64-QAM from experiments/20261121_modulations.

    python scripts/plot_nrx_ieee_figures.py
"""
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
from plot_nrx_paper_figures import CURVES, PINK, ROOT, TRAINED, architecture, load_summary, memory_gain, tbler_curves  # noqa: E402

OUT = ROOT/"paper_ieee/figures"
MODULATIONS = ROOT/"experiments/20261121_modulations/results"
CONDITIONS = ("natural_umi", "controlled_topology_change", "schedule_gap_reentry")
# Each receiver keeps its color of Fig. 2 (retrained Large NRXs brown, the released one orange) and gets its own marker
# shape; the labels are short, so that the legend takes two rows (the caption says that both are the Large NRX).
IT = "$N_{\\mathrm{it}}=%d$"
SHAPES = {"pilot_memory_emptied": ("v", "full", "Proposed, no memory"), "neural_rx_k2_trained": ("^", "full", "Retrained, "+IT % 2),
          "neural_rx_k3_trained": ("D", "none", "Retrained, "+IT % 3), "neural_rx_k8_trained": ("o", "full", "Retrained, "+IT % 8),
          "frozen_cold_k8": ("s", "none", "Released, "+IT % 8)}
MARKERS = {m: (CURVES[m][1]["color"], marker, fill, label) for m, (marker, fill, label) in SHAPES.items()}


def required_snr():
    """[setting][modulation][condition][receiver] -> required SNR in dB."""
    summary = load_summary()
    table = {s: {"16-QAM": {c: {r: summary[s][c][r]["snr_at_10pct_db"] for r in (*MARKERS, "pilot_memory")}
                            for c in CONDITIONS}} for s in ("no_power_control", "power_control")}
    for label, name in (("nrx_large_qpsk", "QPSK"), ("nrx_large_64qam", "64-QAM")):
        rows = json.loads((MODULATIONS/label/"summary.json").read_text())
        for setting, key in (("no_power_control", "sweep"), ("power_control", "power_control")):
            table[setting][name] = {c: rows[key][c]["required_snr_db"] for c in CONDITIONS}
    return table


def modulations_summary():
    table = required_snr()
    order = ("QPSK", "16-QAM", "64-QAM")
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.45), sharey=True)
    for ax, (setting, title) in zip(axes, (("no_power_control", "(a) Without power control"),
                                           ("power_control", "(b) With power control"))):
        ax.axhline(0, color=PINK, linestyle="--", linewidth=1.05)
        for index, modulation in enumerate(order):
            for offset, (receiver, (color, marker, fill, _)) in zip((-.3, -.15, 0, .15, .3), MARKERS.items(), strict=True):
                values = [table[setting][modulation][c][receiver]-table[setting][modulation][c]["pilot_memory"]
                          for c in CONDITIONS]
                ax.plot([index+offset]*len(values), values, linestyle="none", marker=marker, markersize=3.6,
                        color=color, fillstyle=fill, markeredgewidth=.8)
        ax.set_xticks(range(len(order)), order)
        ax.set_xlim(-.55, len(order)-.45)
        ax.set_title(title, fontsize=7.5, pad=2)
        ax.grid(True, axis="y", linewidth=.3, color="#bbbbbb")
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7, length=2, pad=1.5)
    axes[0].set_ylabel("Required SNR above\nproposed NRX [dB]", fontsize=7.5, labelpad=2)
    handles = [plt.Line2D([], [], linestyle="none", marker=m, color=c, fillstyle=f, markersize=3.6, markeredgewidth=.8,
                          label=label) for c, m, f, label in MARKERS.values()]
    handles.append(plt.Line2D([], [], color=PINK, linestyle="--", linewidth=1.05, label="Proposed NRX"))
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=6.5, frameon=True, fancybox=False,
               edgecolor="black", borderpad=.3, columnspacing=1, handlelength=1.8, bbox_to_anchor=(.53, -.02))
    fig.subplots_adjust(wspace=.08)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT/"modulations_summary.pdf", bbox_inches="tight", pad_inches=.01)
    fig.savefig(OUT/"modulations_summary.png", bbox_inches="tight", pad_inches=.01, dpi=220)
    return table


if __name__ == "__main__":
    architecture()
    tbler_curves(load_summary(), size=(7, 1.9), out=OUT)
    required = json.loads((TRAINED/"doppler.json").read_text())["required_effective_snr_db"]
    memory_gain({g: required["pilot_memory_emptied"][g]-required["pilot_memory"][g] for g in ("0-50", "50-175", "175-400")}, out=OUT)
    table = modulations_summary()
    for setting, rows in table.items():
        for modulation, conditions in rows.items():
            print(setting, modulation, {c: {r: round(v-conditions[c]["pilot_memory"], 2) for r, v in values.items()
                                            if r != "pilot_memory"} for c, values in conditions.items()})
