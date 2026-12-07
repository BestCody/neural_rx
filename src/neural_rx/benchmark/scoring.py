from __future__ import annotations

import numpy as np

TBLER_DEFINITION = "failed_active_user_blocks / evaluated_active_user_blocks"


def payload_error_flags(hard_bits, crc_status, truth, active):
    hard, truth = np.asarray(hard_bits, bool), np.asarray(truth, bool)
    crc, active = np.asarray(crc_status, bool), np.asarray(active, bool)
    if hard.ndim < 1 or hard.shape != truth.shape:
        raise ValueError("Decoded and transmitted payload shapes differ")
    if crc.shape != hard.shape[:-1] or active.shape != crc.shape:
        raise ValueError("CRC and activity shapes must match payload blocks")
    errors = np.any(hard != truth, axis=-1) & active
    disagreement = np.logical_xor(errors, ~crc) & active
    return errors, disagreement


def crc_diagnostics(errors, disagreement):
    errors, disagreement = np.asarray(errors, bool), np.asarray(disagreement, bool)
    if errors.shape != disagreement.shape:
        raise ValueError("CRC and payload-error shapes differ")
    return {
        "undetected_payload_errors": int(np.sum(errors & disagreement)),
        "crc_failures_with_correct_payload": int(np.sum(~errors & disagreement)),
    }


def primary_snr_index(protocol: dict, stage: str) -> int:
    name = protocol["statistics"]["primary_snr_point"]
    points = protocol["stages"][stage]["snr_points"]
    if points.count(name) != 1:
        raise ValueError("the primary SNR point is not unique")
    return points.index(name)


def window_slice(bounds: list[int], num_tbs: int) -> slice:
    first, last = (int(value) for value in bounds)
    if not 1 <= first <= last <= int(num_tbs):
        raise ValueError("scoring window is outside the TB horizon")
    return slice(first - 1, last)


def block_error_rate(errors, blocks, *, allow_empty=False):
    errors, blocks = np.broadcast_arrays(np.asarray(errors, np.float64), np.asarray(blocks))
    if np.any(blocks < 0) or (not allow_empty and np.any(blocks == 0)):
        raise ValueError("Scoring window contains no active user blocks")
    return np.divide(errors, blocks, out=np.full(errors.shape, np.nan), where=blocks > 0)


def episode_counts(
    errors: np.ndarray,
    active: np.ndarray,
    window: slice,
) -> tuple[np.ndarray, np.ndarray]:
    errors = np.asarray(errors, bool)
    active = np.asarray(active, bool)
    if errors.ndim != 5 or active.ndim != 4:
        raise ValueError("error and activity ranks differ")
    if errors.shape[0] != active.shape[0]:
        raise ValueError("condition axes differ")
    if errors.shape[2:] != active.shape[1:]:
        raise ValueError("episode, TB, or UE axes differ")
    selected_error = errors[:, :, :, window, :]
    selected_active = active[:, None, :, window, :]
    counts = np.sum(selected_error & selected_active, axis=(3, 4))
    blocks = np.sum(selected_active, axis=(3, 4))
    return counts, np.broadcast_to(blocks, counts.shape)


def pooled_tbler(errors, active, window):
    counts, blocks = episode_counts(errors, active, window)
    return block_error_rate(counts.sum(axis=-1), blocks.sum(axis=-1))


def method_summary(
    runs: list[dict[str, np.ndarray]],
    method: str,
    protocol: dict,
    stage: str,
) -> dict:
    tbs = int(protocol["stages"][stage]["num_tbs"])
    window = window_slice(
        protocol["stages"][stage]["scoring_window"], tbs
    )
    names = protocol["stages"][stage]["condition_names"]
    snr_index = primary_snr_index(protocol, stage)
    per_condition = {}
    counts = [episode_counts(arrays[f"errors_{method}"], arrays["active"], window)
              for arrays in runs]
    failures = sum(value.sum(axis=-1) for value, _ in counts)
    blocks = sum(value.sum(axis=-1) for _, value in counts)
    values = block_error_rate(failures, blocks)
    for index, name in enumerate(names):
        per_condition[name] = float(values[index, snr_index])
    core = [names.index(name) for name in protocol["core_conditions"]]
    core_errors = int(failures[core, snr_index].sum())
    core_blocks = int(blocks[core, snr_index].sum())
    return {
        "core_tbler": float(block_error_rate(core_errors, core_blocks)),
        "core_errors": core_errors,
        "core_blocks": core_blocks,
        "per_condition_tbler": per_condition,
    }
