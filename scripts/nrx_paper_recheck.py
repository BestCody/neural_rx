"""Second pass: recompute the paper's evaluation values from the raw per-sequence files with code that is separate
from scripts/nrx_paper_numbers.py, and compare them with the text of paper_ieee/*.tex.

Every check is either a number that must appear in the text as printed (expect) or a statement that must appear
verbatim and that the recomputed data must support (claim). Exit code 1 if anything is missing or does not hold.

    python scripts/nrx_paper_recheck.py
"""
import glob
import json
import math
import re

import numpy as np

SW = 'experiments/20261104_tbler_sweep/results'                       # released Large NRX, classical receivers
NEW = 'experiments/20261118_test_evaluation/results'                  # proposed NRX, retrained Large NRXs
PC = 'experiments/20261112_early_retransmission/results/receivers_pc'  # stored receivers with power control
TRT = 'experiments/20261114_tensorrt_latency/results'
OURS = ('pilot_memory', 'pilot_memory_emptied', 'neural_rx_k2_trained')
EXTRA = ('pilot_memory_current_tb', 'filter_kbest', 'wiener_kbest')            # same folder as OURS
RETRAINED = ('neural_rx_k3_trained', 'neural_rx_k8_trained')                    # same folder as OURS
LARGE = 'experiments/20261128_large_nrx_training/results/nrx_large'             # training of the retrained eight iterations
STORED = ('baseline_lslin_lmmse', 'baseline_lmmse_kbest', 'baseline_perf_csi_kbest', 'frozen_cold_k2', 'frozen_cold_k3',
          'frozen_cold_k8')
CORE = ['natural_umi', 'controlled_topology_change', 'schedule_gap_reentry']
PAPER = 'paper_ieee'
tex = re.sub(r'\\input\{([^}]+)\}', lambda m: open(f'{PAPER}/{m.group(1)}.tex', encoding='utf8').read(),
             open(f'{PAPER}/main.tex', encoding='utf8').read())
tex = re.sub(r'(?m)(?<!\\)%.*$', '', tex)
text = re.sub(r'\s+', ' ', tex)
bad = checked = 0


def expect(string, label):
    global bad, checked
    checked += 1
    if string not in text:
        bad += 1; print('MISSING', label, '|', string)


def claim(phrase, holds, label):
    """A statement: it must appear verbatim, and the recomputed data must support it."""
    global bad, checked
    checked += 2
    if phrase not in text:
        bad += 1; print('MISSING', label, '|', phrase)
    if not holds:
        bad += 1; print('CLAIM FAILS', label)


def directories(setting, method):
    if setting == 'phase':                       # power control with a phase jump at every power step
        assert method in OURS
        return [f'{NEW}/power_control_phase']
    if setting == 'pc':
        return [f'{NEW}/power_control' if method in OURS+EXTRA+RETRAINED else PC]
    return [f'{NEW if method in OURS+EXTRA+RETRAINED else SW}/{d}' for d in ('sweep', 'sweep_high')]


def errors(setting, cond, method):
    """Failures and blocks per SNR point over TBs 17-64 of active UEs."""
    table = {}
    for position, directory in enumerate(directories(setting, method)):
        files = sorted(glob.glob(f'{directory}/{cond}/{method}/episode_*.npz'))
        assert len(files) == 32, (setting, cond, method, len(files))
        for path in files:
            with np.load(path) as data:
                mask = data['active'][16:].astype(bool)
                failed = data['errors'][:, 16:]
                for k, snr in enumerate(data['snr_db']):
                    entry = table.setdefault(float(snr), {}).setdefault(position, [0, 0])
                    entry[0] += int((failed[k] & mask).sum()); entry[1] += int(mask.sum())
    snrs = sorted(table)
    return snrs, [table[x][min(table[x])][0]/table[x][min(table[x])][1] for x in snrs]


def crossing(snrs, rates, target=.1):
    # monotone envelope by pooled adjacent violators, then log-TBLER interpolation
    levels = []
    for r in rates:
        levels.append([r, 1])
        while len(levels) > 1 and levels[-2][0] < levels[-1][0]:
            v2, n2 = levels.pop(); v1, n1 = levels.pop()
            levels.append([(v1*n1+v2*n2)/(n1+n2), n1+n2])
    fit = [v for v, n in levels for _ in range(n)]
    for i in range(len(fit)-1):
        if fit[i] >= target >= fit[i+1]:
            if fit[i] == fit[i+1]:
                return (snrs[i]+snrs[i+1])/2
            f = ((math.log(target)-math.log(fit[i]))/(math.log(fit[i+1])-math.log(fit[i])) if fit[i+1] > 0
                 else (fit[i]-target)/(fit[i]-fit[i+1]))
            return snrs[i]+f*(snrs[i+1]-snrs[i])
    return None


def span(values):
    values = sorted(round(v, 2) for v in values)
    return f'{values[0]:.2f} to {values[-1]:.2f}'


# ---------------------------------------------------------------------------------------------- required SNR
required = {s: {c: {m: round(crossing(*errors(s, c, m)), 2) for m in (*OURS, *RETRAINED, *STORED)} for c in CORE}
            for s in ('no', 'pc')}
def gap(s, a, b):
    return [round(required[s][c][a]-required[s][c][b], 2) for c in CORE]


lead, three = gap('no', 'neural_rx_k2_trained', 'pilot_memory'), gap('no', 'neural_rx_k3_trained', 'pilot_memory')
behind = gap('no', 'pilot_memory', 'neural_rx_k8_trained')
memory, no_memory = gap('no', 'pilot_memory_emptied', 'pilot_memory'), gap('no', 'neural_rx_k2_trained', 'pilot_memory_emptied')
cut = gap('no', 'neural_rx_k2_trained', 'neural_rx_k8_trained')        # the retrained Large NRX from eight to two iterations
# The workshop text states the results qualitatively, as Cammerer et al. and Wiesmayr et al. do (user, 2026-11-27);
# Table 1 to 5 carry the values. Each qualitative word is tied to a threshold here.
claim('Cutting the retrained Large NRX from $N_{\\mathrm{it}}=8$ to $N_{\\mathrm{it}}=2$ significantly raises the required SNR in all '
      'three conditions', min(cut) > .5, 'iteration cut')
claim('the pilot memory and the channel filter, clearly outperforms it and recovers more than half of this loss',
      min(lead) > .3 and all(a > .5*b for a, b in zip(lead, cut)), 'lead over retrained')
claim('It also outperforms the retrained Large NRX with $N_{\\mathrm{it}}=3$ in all three conditions, but remains behind the one with '
      '$N_{\\mathrm{it}}=8$, most after scheduling gaps', min(three) > 0 and min(behind) > 0 and max(behind) == behind[2],
      'three and eight iterations')
claim('The pilot memory and the channel filter thus substitute for more than one CGNN iteration',
      min(three+gap('pc', 'neural_rx_k3_trained', 'pilot_memory')) > 0, 'more than one iteration')
released = {f'neural_rx_k{n}_trained': [required[s][c][f'frozen_cold_k{n}']-required[s][c][f'neural_rx_k{n}_trained']
                                         for s in ('no', 'pc') for c in CORE] for n in (2, 3)}
claim('Retraining on our sequences lowers the required SNR of the released Large NRX with $N_{\\mathrm{it}}=2$ and $N_{\\mathrm{it}}=3$ '
      f'by {span(released["neural_rx_k2_trained"])}\\,dB and {span(released["neural_rx_k3_trained"])}\\,dB, respectively, '
      'with and without power control', min(released['neural_rx_k2_trained']+released['neural_rx_k3_trained']) > 0, 'retraining gains')
def steepness(setting, method):
    """Fall of TBLER per dB between the two SNR points around 10%, per condition."""
    result = []
    for c in CORE:
        snrs, rates = errors(setting, c, method)
        i = next(k for k in range(len(rates)-1) if rates[k] >= .1 >= rates[k+1])
        result.append((rates[i]-rates[i+1])/(snrs[i+1]-snrs[i]))
    return result
claim('Small TBLER differences thus appear as large differences in required SNR',
      max(steepness('no', 'pilot_memory')) < min(steepness('pc', 'pilot_memory'))/2, 'flat curves without power control')
claim('The proposed NRX outperforms LS + LMMSE in all three conditions', min(gap('no', 'baseline_lslin_lmmse', 'pilot_memory')) > 0, 'LS + LMMSE')
kbest = gap('no', 'pilot_memory', 'baseline_lmmse_kbest')
claim('remains ahead of it for UMi and channel change, whereas the proposed NRX is ahead for scheduling gaps',
      kbest[0] > .1 and kbest[1] > .1 and kbest[2] < -.1, 'LMMSE + K-Best')
claim('Perf.-CSI + K-Best remains ahead of all other receivers',
      all(required[s][c]['baseline_perf_csi_kbest'] < required[s][c][m] for s in required for c in CORE
          for m in required[s][c] if m != 'baseline_perf_csi_kbest'), 'perfect CSI')
claim('which significantly reduces the required SNR in all three conditions. Without its memory, the proposed NRX performs at most '
      'slightly worse than the retrained Large NRX', min(memory) > .5 and 0 < max(-v for v in no_memory) <= .25, 'memory gain')
pc_lead, pc_three, pc_behind, pc_memory = (gap('pc', 'neural_rx_k2_trained', 'pilot_memory'), gap('pc', 'neural_rx_k3_trained', 'pilot_memory'),
                                           gap('pc', 'pilot_memory', 'neural_rx_k8_trained'), gap('pc', 'pilot_memory_emptied', 'pilot_memory'))
claim('the proposed NRX clearly outperforms the retrained Large NRX with $N_{\\mathrm{it}}=2$, outperforms the one with '
      '$N_{\\mathrm{it}}=3$, performs close to the one with $N_{\\mathrm{it}}=8$',
      min(pc_lead) > .3 and min(pc_three) > 0 and max(pc_behind) <= .3, 'power control')
claim('outperforms LMMSE + K-Best in all three conditions', min(gap('pc', 'baseline_lmmse_kbest', 'pilot_memory')) > 0,
      'power control: LMMSE + K-Best')
claim('The memory again yields a significant gain.', min(pc_memory) > .5, 'power control: memory')
phase_required = {c: {m: round(crossing(*errors('phase', c, m)), 2) for m in OURS} for c in CORE}
phase_memory = [round(phase_required[c]['pilot_memory_emptied']-phase_required[c]['pilot_memory'], 2) for c in CORE]
phase_lead = [round(phase_required[c]['neural_rx_k2_trained']-phase_required[c]['pilot_memory'], 2) for c in CORE]
claim('With a uniformly random phase jump at every power step (Table~\\ref{tab:'
      + 'impairments}' + '), the memory keeps almost all of its gain', all(a >= b-.05 for a, b in zip(phase_memory, pc_memory)), 'phase jumps: memory')
claim('it requires neither power consistency nor phase continuity across the stored slots',
      min(pc_memory) > .5 and min(phase_memory) > .5 and min(phase_lead) > .4, 'related work: power and phase')
claim('the cut to two iterations clearly raises the signal-to-noise ratio (SNR) required for a transport block error rate (TBLER) of 10\\%, '
      'even when the NRX is retrained for two iterations',
      min(gap(s, 'neural_rx_k2_trained', 'neural_rx_k8_trained')[i] for s in ('no', 'pc') for i in range(3)) > .5, 'introduction')
large = json.load(open(f'{LARGE}/recipe.json'))
claim('We also retrain the Large NRX with all eight iterations as in the first stage, but without a teacher and with '
      'its multi-loss, averaged over the readouts after every iteration, which also yields a retrained Large NRX with '
      '$N_{\\mathrm{it}}=3$; its best checkpoint is reached after $%d\\cdot 10^{3}$ steps' % (json.load(open(f'{LARGE}/finished.json'))['update']//1000),
      large['cgnn_iterations'] == 8 and large['multiloss'] is True and large['distillation_weight'] == 0
      and json.load(open(f'{LARGE}/finished.json'))['update'] % 1000 == 0, 'training: eight iterations')

# ------------------------------------------- ablation with the current TB only; the filter with a classical receiver
for s in required:
    for c in CORE:
        for m in EXTRA:
            required[s][c][m] = round(crossing(*errors(s, c, m)), 2)
# the filter over the current TB only, with weights fitted on the memory (fixed 2026-11-28: it used to predict nothing)
from_fit = [required[st][c]['pilot_memory_emptied']-required[st][c]['pilot_memory_current_tb'] for st in ('no', 'pc') for c in CORE]
from_slots = [required[st][c]['pilot_memory_current_tb']-required[st][c]['pilot_memory'] for st in ('no', 'pc') for c in CORE]
claim('This filter already yields most of the memory gain (Table~\\ref{tab:required}, current TB only)',
      all(f > s_ for f, s_ in zip(from_fit, from_slots)), 'current TB only')
claim('and the estimates of earlier slots add the rest', min(from_slots) > 0, 'earlier slots add the rest')
filter_gain = gap('no', 'baseline_lmmse_kbest', 'filter_kbest')
over_wiener, wiener_gain = gap('no', 'wiener_kbest', 'filter_kbest'), gap('no', 'baseline_lmmse_kbest', 'wiener_kbest')
claim('they reduce its required SNR in all three conditions without power control (Table~\\ref{tab:required})', min(filter_gain) > 0, 'filter with K-Best')
claim('performs close to the channel filter for UMi and scheduling gaps but falls clearly behind it for channel change, even behind LMMSE + K-Best',
      max(over_wiener[0], over_wiener[2]) < .1 and over_wiener[1] > .5 and wiener_gain[1] < -.3, 'classical multi-slot estimator')

# ------------------------------------------------------------------------- effective SNR and Doppler groups (UMi)
def effective(cond, method, group=None, edges=np.arange(-10., 30.5, 1.)):
    fails, blocks = np.zeros(len(edges)-1), np.zeros(len(edges)-1)
    for first, directory in enumerate(directories('no', method)):
        for path in sorted(glob.glob(f'{directory}/{cond}/{method}/episode_*.npz')):
            index = int(path[-9:-4])
            if group is not None and index % 3 != group:
                continue
            with np.load(path) as data, np.load(f'{SW}/{"sweep_high" if first else "sweep"}/{cond}/candidate_persistent/episode_{index:05d}.npz') as ref:
                assert np.array_equal(data['fingerprint'], ref['fingerprint'])
                mask = ref['active'][16:].astype(bool)
                power = 10*np.log10(ref['channel_power'][16:])
                for k in range(first, len(data['snr_db'])):     # the shared point is counted once
                    bins = np.floor(data['snr_db'][k]+power-edges[0]).astype(int)
                    ok = mask & (bins >= 0) & (bins < len(fails))
                    np.add.at(fails, bins[ok], data['errors'][k, 16:][ok]); np.add.at(blocks, bins[ok], 1)
    rates = fails/np.maximum(blocks, 1)
    # weighted pooled adjacent violators
    levels = []
    for r, n in zip(rates, np.maximum(blocks, 1)):
        levels.append([r, n, 1])
        while len(levels) > 1 and levels[-2][0] < levels[-1][0]:
            v2, n2, c2 = levels.pop(); v1, n1, c1 = levels.pop()
            levels.append([(v1*n1+v2*n2)/(n1+n2), n1+n2, c1+c2])
    fit = [v for v, _, c in levels for _ in range(c)]
    centers = edges[:-1]+.5
    for i in range(len(fit)-1):
        if fit[i] >= .1 >= fit[i+1] and fit[i] != fit[i+1]:
            f = (math.log(.1)-math.log(fit[i]))/(math.log(fit[i+1])-math.log(fit[i])) if fit[i+1] > 0 else (fit[i]-.1)/(fit[i]-fit[i+1])
            return centers[i]+f
    return None


doppler = {g: {m: effective('natural_umi', m, g, np.arange(-6., 14.)) for m in OURS} for g in range(3)}
gains = [doppler[g]['pilot_memory_emptied']-doppler[g]['pilot_memory'] for g in range(3)]
expect('as Fig.~\\ref{fig:doppler} shows for UMi in the effective SNR', 'Doppler gain')
claim('The gain of the memory grows with the Doppler shift', gains[0] < gains[1] < gains[2], 'Doppler order')

# ------------------------------------------------------------------------------------- TBs and training length
counts = []
for cond in CORE:
    files = sorted(glob.glob(f'{NEW}/sweep/{cond}/pilot_memory/episode_*.npz'))
    assert len(files) == 32
    counts.append(sum(int(np.load(path)['active'][16:].sum()) for path in files))
expect(f'over {min(counts):,} to {max(counts):,} TBs per condition and SNR point'.replace(',', '{,}'), 'TBs per SNR point')

# --------------------------------------------------------------------------------------------------- latency
aw = np.load(f'{TRT}/fused_a100_samples.npz')
ms = {k: float(np.median(aw[f'events_{k}'])) for k in ('large_k2', 'large_k3', 'large_k8', 'proposed', 'fit_only',
                                                        'proposed_and_fit', 'proposed_overlapped')}
claim('median of 2{,}000 runs on an NVIDIA A100 GPU', 'A100' in json.load(open(f'{TRT}/fused_a100.json'))['gpu']
      and all(len(aw[f'events_{k}']) == 2000 for k in ms), 'GPU and number of runs')
claim('with TensorRT~10.3 in FP16', json.load(open(f'{TRT}/fused_a100.json'))['tensorrt'].startswith('10.3.'), 'TensorRT version')
claim('Each further CGNN iteration adds about 0.3\\,ms, so $N_{\\mathrm{it}}=2$ meets the 1\\,ms budget, which $N_{\\mathrm{it}}=3$ exceeds.',
      .25 <= (ms['large_k8']-ms['large_k2'])/6 < .35 and ms['large_k2'] < 1 < ms['large_k3'], 'iteration time')
claim('The proposed NRX takes only slightly longer than the Large NRX with $N_{\\mathrm{it}}=2$',
      0 < ms['proposed']-ms['large_k2'] < .05 and ms['proposed'] < 1, 'time of the proposed NRX')
claim('the GPU work per slot stays below 1\\,ms, whether this computation runs after the slot or in parallel with it',
      max(ms['proposed'], ms['proposed_and_fit'], ms['proposed_overlapped']) < 1, 'budget including the fit')
expect('only depend on earlier slots and are computed before the slot arrives', 'time before the slot')
for phrase in ('meets the 1\\,ms real-time budget, which the three-iteration NRX exceeds',       # abstract
               'show that it remains real-time capable, unlike the three-iteration NRX',           # contributions
               'it remains real-time capable, unlike the three-iteration NRX'):                    # conclusion
    claim(phrase, ms['proposed'] < 1 < ms['large_k3'], 'real time')

# --------------------------------------------------------------------------------------------- robustness (Modal)
ROB = 'experiments/20261122_robustness/results'
robust = json.load(open(f'{ROB}/summary.json'))
for test in ('cfo', 'tdd_dddsu'):
    assert all(not v['incomplete'] and len(v['required_snr_db']) >= 3 for v in robust[test].values()), test
cfo, tdd = robust['cfo'].values(), robust['tdd_dddsu'].values()
loss = lambda v, r: v['required_snr_db'][r]-v['reference_snr_db'][r]
expect('Except in the impairment tests, each UE keeps its phase continuous across slots, as for DMRS bundling,', 'assumptions: robustness tests')
claim('With a frequency offset of $\\pm 0.1$\\,ppm per UE, the most 3GPP allows',
      'CFO_PPM = 0.1' in open('experiments/20261122_robustness/banks.py').read(), 'CFO: offset')
claim('the proposed NRX loses even less than the retrained Large NRX',
      all(loss(v, 'pilot_memory') < .1 and .13 <= loss(v, 'neural_rx_k2_trained') <= .18 for v in cfo), 'CFO: losses')
claim('as the channel filter tracks the rotation',
      all(v['pilot_memory_memory_gain_db'] > v['reference_memory_gain_db'] for v in cfo), 'CFO: memory gain grows')
expect('With the TDD pattern DDDSU, i.e., one uplink slot every 2.5\\,ms,', 'TDD: pattern')
claim('the memory keeps most of its gain',
      all(v['pilot_memory_memory_gain_db'] > .7*v['reference_memory_gain_db'] for v in tdd), 'TDD: memory share')
claim('and the proposed NRX still clearly outperforms the retrained Large NRX',
      all(v['pilot_memory_lead_over_retrained_db'] >= .4 for v in tdd), 'TDD: lead over retrained')
expect('Future work includes measured data.', 'future work')


# --------------------------------------------------------------------------------------------- QPSK and 64-QAM
MOD = 'experiments/20261121_modulations/results'
mods = {label: json.load(open(f'{MOD}/{label}/summary.json')) for label in ('nrx_large_qpsk', 'nrx_large_64qam')}


def snr(label, setting, condition, receiver):
    value = mods[label][setting][condition]
    assert not value['incomplete'], (label, setting, condition)
    return value['required_snr_db'][receiver]


cells = [(label, s, c) for label in mods for s in ('sweep', 'power_control') for c in CORE]
gains = [snr(*k, 'pilot_memory_emptied')-snr(*k, 'pilot_memory') for k in cells]
claim('the proposed NRX outperforms the retrained Large NRX with $N_{\\mathrm{it}}=2$ and $N_{\\mathrm{it}}=3$ in all cases, with and '
      'without power control',
      all(snr(*k, 'pilot_memory') < min(snr(*k, 'neural_rx_k2_trained'), snr(*k, 'neural_rx_k3_trained')) for k in cells),
      'modulations: retrained two and three iterations')
qpsk = [k for k in cells if k[0] == 'nrx_large_qpsk']
eight = {k: snr(*k, 'pilot_memory')-snr(*k, 'neural_rx_k8_trained') for k in cells}         # > 0: behind it
eight.update({('16-QAM', st, c): v for st, values in (('sweep', behind), ('power_control', pc_behind))
              for c, v in zip(CORE, values)})
claim('With power control, it performs close to the retrained one with $N_{\\mathrm{it}}=8$ for all three modulations and outperforms '
      'it with QPSK', max(v for k, v in eight.items() if k[1] == 'power_control') <= .3
      and all(eight[k] < 0 for k in qpsk if k[1] == 'power_control'), 'modulations: eight iterations with power control')
claim('without power control, it falls behind it with 16-QAM and 64-QAM, most after scheduling gaps',
      all(min(eight[m, 'sweep', c] for c in CORE) > 0 and max(CORE, key=lambda c: eight[m, 'sweep', c]) == 'schedule_gap_reentry'
          for m in ('16-QAM', 'nrx_large_64qam')), 'modulations: eight iterations without power control')

# ------------------------------------------------------------------- abstract, modulation summary, conclusion
mod_lead = [snr(*k, 'neural_rx_k2_trained')-snr(*k, 'pilot_memory') for k in cells]
mod_three = [snr(*k, 'neural_rx_k3_trained')-snr(*k, 'pilot_memory') for k in cells]
all_lead, all_three = lead+pc_lead+mod_lead, three+pc_three+mod_three
pc_eight = max(v for k, v in eight.items() if k[1] == 'power_control')
claim('requires more than 0.5\\,dB less SNR than a stateless two-iteration NRX and outperforms a three-iteration NRX in all cases, '
      'with and without power control', min(all_lead) > .5 and min(all_three) > 0,
      'abstract: two and three iterations')
claim('with power control, it stays within 0.3\\,dB of the eight-iteration NRX, all retrained on the same data', pc_eight <= .3,
      'abstract: eight iterations')
claim('it clearly outperforms a stateless two-iteration NRX and outperforms a three-iteration NRX, both retrained on the same data, '
      'and with power control, it performs close to the eight-iteration NRX',
      min(all_lead) > .3 and min(all_three) > 0 and pc_eight <= .3, 'introduction: stateless NRXs')
# share of the cut from eight to two iterations (retrained) that the proposed NRX recovers, per modulation, setting, condition
share = {k: (snr(*k, 'neural_rx_k2_trained')-snr(*k, 'pilot_memory'))/(snr(*k, 'neural_rx_k2_trained')-snr(*k, 'neural_rx_k8_trained'))
         for k in cells}
share.update({('16-QAM', st, c): (required[s][c]['neural_rx_k2_trained']-required[s][c]['pilot_memory'])
              / (required[s][c]['neural_rx_k2_trained']-required[s][c]['neural_rx_k8_trained'])
              for s, st in (('no', 'sweep'), ('pc', 'power_control')) for c in CORE})
claim('With two iterations, it recovers much of the accuracy that the cut from eight iterations costs, and with power control most of it',
      min(share.values()) > .4 and min(v for k, v in share.items() if k[1] == 'power_control') > .5, 'introduction: share of the cut')
claim('It keeps most of its memory gain with phase jumps, frequency offsets, and TDD uplink slots',
      min(a/b for a, b in zip(phase_memory, pc_memory)) > .9
      and all(v['pilot_memory_memory_gain_db'] > .5*v['reference_memory_gain_db'] for t in ('cfo', 'tdd_dddsu')
              for v in robust[t].values()), 'IEEE abstract: robustness')
claim('For QPSK (MCS 9) and 64-QAM (MCS 19), we train and evaluate all NRXs in the same way, starting from the released '
      'weights for each MCS',
      all(json.load(open(f'{MOD}/{label}/stage1/recipe.json'))['initializer_checkpoint'] == f'models/pretrained/{label}_weights'
          for label in mods), 'IEEE: modulations, setup')
claim('The memory again yields a significant gain, and the proposed NRX outperforms the retrained Large NRX', min(gains) > .5,
      'IEEE: modulations, memory')
claim('With two CGNN iterations and QPSK, 16-QAM, or 64-QAM, it outperforms stateless NRXs with up to three iterations retrained on '
      'the same data, with and without power control, and with power control, it performs close to the eight-iteration NRX',
      min(all_lead) > 0 and min(all_three) > 0 and pc_eight <= .3, 'conclusion')
expect('MU-MIMO with QPSK, 16-QAM, and 64-QAM over sequences', 'IEEE: introduction')
expect('\\includegraphics[width=\\columnwidth]{figures/modulations_summary.pdf}', 'IEEE: modulation figure')

# --------------------------------------------------------------------------------------------- further datasets
FURTHER = {'first': 'experiments/20261118_further_datasets/results/v2/errors.npz',
           'second': 'experiments/20261118_further_datasets/results/seed86/errors.npz'}
if all(glob.glob(path) for path in FURTHER.values()) and 'further datasets at a fixed SNR' in text:
    names = ['historical_tdl_b100', 'historical_tdl_c300', 'natural_umi', 'natural_uma', 'controlled_topology_change',
             'schedule_gap_reentry', 'close_los', 'near_far', 'ray_traced_munich']
    rates, blocks = {}, {}
    for ds, path in FURTHER.items():
        data = np.load(path)
        # the Large NRX retrained with eight iterations, on the same episodes (evaluate_retrained.py)
        retrained = np.load(path.replace('/errors.npz', '_retrained_k8/errors.npz'))
        assert np.array_equal(retrained['episode_fingerprint'], data['episode_fingerprint'])
        for c, name in enumerate(names[:data['active'].shape[0]]):
            mask = data['active'][c, :, 16:]
            blocks[ds, name] = int(mask.sum())
            for m in ('candidate_persistent', 'candidate_reset', 'frozen_cold_k8'):
                rates[ds, name, m] = (data[f'errors_{m}'][c, 0, :, 16:] & mask).sum()/mask.sum()
            rates[ds, name, 'retrained_k8'] = (retrained['errors_frozen_cold_k8'][c, 0, :, 16:] & mask).sum()/mask.sum()
    cases = sorted({k[:2] for k in rates})
    lower = [k for k in cases if rates[k+('candidate_persistent',)] < rates[k+('candidate_reset',)]]
    behind = [k for k in cases if rates[k+('retrained_k8',)] < rates[k+('candidate_persistent',)]]
    ahead = [k for k in cases if rates[k+('candidate_persistent',)] < rates[k+('retrained_k8',)]]
    claim('The memory lowers TBLER in all cases but one', len(lower) == len(cases)-1, 'further datasets: memory')
    claim('outperforms the retrained Large NRX with $N_{\\mathrm{it}}=8$ for the TDL-C300 channels on both datasets and for the UMa '
          'channels on the second',
          set(ahead) == {('first', 'historical_tdl_c300'), ('second', 'historical_tdl_c300'), ('second', 'natural_uma')},
          'further datasets: which cases')
    claim('which it does not without its memory',
          all(rates[k+('retrained_k8',)] < rates[k+('candidate_reset',)] for k in ahead),
          'further datasets: behind without the memory')
    claim('remains ahead in most other cases',
          len(behind) > (len(cases)-len(ahead))/2, 'further datasets: eight iterations ahead')
    relative = sorted(behind, key=lambda k: rates[k+('candidate_persistent',)]/rates[k+('retrained_k8',)], reverse=True)
    claim('most clearly for closely spaced LOS and near-far UEs', all(k[1] in ('close_los', 'near_far') for k in relative[:3]),
          'further datasets: largest deficits')
else:
    print('further datasets: not checked (results or paragraph missing)')

# ------------------------------------------------------------------------------------------------------ tables
# Every cell of the tables that scripts/make_nrx_paper_tables.py writes, against the values recomputed above.
def table(name):
    """Rows of <paper>/tables/<name>.tex as (label, cells); None if the paper does not use the table."""
    if f'\\input{{tables/{name}}}' not in tex:
        return None
    rows = []
    for line in open(f'{PAPER}/tables/{name}.tex', encoding='utf8'):
        if '&' in line and '\\multicolumn' not in line:
            cells = [c.strip() for c in line.strip().removesuffix('\\\\').split('&')]
            rows.append((cells[0], cells[1:]))
    return rows


def cell(value, digits=2):
    text = f'{value:.{digits}f}'
    return '$-$'+text[1:] if text.startswith('-') else text


def compare_rows(name, expected, digits=2, lead=0):
    """expected: (label, values) in table order; values None for '--'; the first `lead` values are strings that the
    first cells must equal (e.g. the SNR column of Table II)."""
    global bad, checked
    rows = table(name)
    if rows is None:
        return
    value = re.compile(r'(\$-\$)?\d+\.\d+|--')
    body = [r for r in rows if len(r[1]) > lead and all(value.fullmatch(c) for c in r[1][lead:])]
    checked += 1
    if [label for label, _ in body] != [label for label, _ in expected]:
        bad += 1; print('TABLE ROWS', name, [label for label, _ in body], [label for label, _ in expected]); return
    for (label, cells), (_, values) in zip(body, expected):
        wanted = [v if k < lead else '--' if v is None else cell(v, digits) for k, v in enumerate(values)]
        checked += 1
        if cells != wanted:
            bad += 1; print('TABLE CELLS', name, label, cells, wanted)


LABEL = {'baseline_lslin_lmmse': 'LS + LMMSE', 'baseline_lmmse_kbest': 'LMMSE + K-Best', 'baseline_perf_csi_kbest': 'Perf.-CSI + K-Best',
         'neural_rx_k2_trained': 'Large NRX retrained, $N_{\\mathrm{it}}=2$', 'neural_rx_k3_trained': 'Large NRX retrained, $N_{\\mathrm{it}}=3$',
         'neural_rx_k8_trained': 'Large NRX retrained, $N_{\\mathrm{it}}=8$', 'frozen_cold_k8': 'Released Large NRX, $N_{\\mathrm{it}}=8$',
         'pilot_memory': 'Proposed NRX', 'pilot_memory_emptied': '\\quad no memory', 'pilot_memory_current_tb': '\\quad current TB only',
         'filter_kbest': 'K-Best, memory and filter', 'wiener_kbest': 'K-Best, multi-slot LMMSE'}
order = ('baseline_lslin_lmmse', 'baseline_lmmse_kbest', 'baseline_perf_csi_kbest', 'neural_rx_k2_trained', 'neural_rx_k3_trained',
         'neural_rx_k8_trained', 'frozen_cold_k8', 'pilot_memory', 'pilot_memory_emptied', 'pilot_memory_current_tb', 'filter_kbest', 'wiener_kbest')
compare_rows('required_snr', [(LABEL[m], [required[s][c][m] for s in ('no', 'pc') for c in CORE]) for m in order])
impaired = (([required['pc'][c] for c in CORE], [phase_required[c] for c in CORE]),       # first block: none, phase jumps
            ([robust['cfo'][c]['required_snr_db'] for c in CORE], [robust['tdd_dddsu'][c]['required_snr_db'] for c in CORE]))
compare_rows('impairments', [(LABEL[m], [r[m] for r in first+second]) for first, second in impaired
                             for m in ('neural_rx_k2_trained', 'pilot_memory', 'pilot_memory_emptied')])
compare_rows('latency', [(cell(ms['large_k2']), [ms[k] for k in ('large_k3', 'large_k8', 'proposed', 'fit_only', 'proposed_and_fit',
                                                                  'proposed_overlapped')])])
if FURTHER and 'rates' in globals():
    NAMES = {'historical_tdl_b100': 'TDL-B100', 'historical_tdl_c300': 'TDL-C300', 'natural_umi': 'UMi', 'natural_uma': 'UMa',
             'controlled_topology_change': 'Channel change', 'schedule_gap_reentry': 'Scheduling gaps', 'close_los': 'Close LOS UEs',
             'near_far': 'Near-far UEs', 'ray_traced_munich': 'Munich, ray-traced'}
    snr_points = np.load(FURTHER['first'])['snr_db'][:, 0]
    assert all(np.array_equal(np.load(path)['snr_db'][:, 0], snr_points[:len(np.load(path)['snr_db'])]) for path in FURTHER.values())
    compare_rows('further_datasets', [(NAMES[n], [f'{snr_points[i]:.0f}'] + [100*rates[(ds, n, m)] if (ds, n, m) in rates else None
                                                  for ds in FURTHER
                                                  for m in ('frozen_cold_k8', 'retrained_k8', 'candidate_persistent', 'candidate_reset')])
                                     for i, n in enumerate(names)], 1, lead=1)
    expect('Rel.\\ and Retr.\\ denote the released and retrained Large NRX with $N_{\\mathrm{it}}=8$', 'further datasets: abbreviations')

print(f'{checked} checks, {bad} problems')
raise SystemExit(1 if bad else 0)
