#!/usr/bin/env python3
"""Monte Carlo energy detection for cognitive-radio spectrum sensing.

The detector uses the sum of squared real-valued received samples as its
energy statistic. Under H0 (no primary user), samples contain AWGN only. Under
H1, a BPSK primary-user signal is added to AWGN.
"""

from __future__ import annotations

import argparse
import math
from typing import Sequence

import numpy as np
from scipy.stats import chi2


def energy_threshold(
    n_samples: int, noise_variance: float, target_pfa: float
) -> float:
    """Return the threshold giving ``target_pfa`` under real AWGN H0.

    For real, independent Gaussian noise samples, the energy divided by the
    noise variance follows a chi-square distribution with ``n_samples``
    degrees of freedom.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if not math.isfinite(noise_variance) or noise_variance <= 0:
        raise ValueError("noise_variance must be a positive finite number")
    if not 0.0 < target_pfa < 1.0:
        raise ValueError("target_pfa must be between 0 and 1 (exclusive)")

    return float(noise_variance * chi2.isf(target_pfa, df=n_samples))


def simulate_detection(
    snr_db: float,
    n_samples: int = 1000,
    n_trials: int = 5000,
    target_pfa: float = 0.01,
    noise_variance: float = 1.0,
    seed: int | None = None,
    batch_size: int = 256,
) -> tuple[float, float, float]:
    """Simulate one SNR point and return (threshold, empirical_Pd, empirical_Pfa).

    ``snr_db`` is the received signal-power-to-noise-power ratio. A real BPSK
    primary signal and real AWGN are used in this example. Batching keeps
    memory use bounded for large trial counts.
    """
    if not math.isfinite(snr_db):
        raise ValueError("snr_db must be finite")
    if n_samples <= 0 or n_trials <= 0 or batch_size <= 0:
        raise ValueError("n_samples, n_trials, and batch_size must be positive")

    threshold = energy_threshold(n_samples, noise_variance, target_pfa)
    signal_power = noise_variance * 10.0 ** (snr_db / 10.0)
    signal_amplitude = math.sqrt(signal_power)
    rng = np.random.default_rng(seed)

    detections_h0 = 0
    detections_h1 = 0
    completed = 0

    while completed < n_trials:
        count = min(batch_size, n_trials - completed)
        noise = rng.normal(
            loc=0.0,
            scale=math.sqrt(noise_variance),
            size=(count, n_samples),
        )
        energy_h0 = np.sum(noise * noise, axis=1)
        detections_h0 += int(np.count_nonzero(energy_h0 > threshold))

        symbols = rng.integers(0, 2, size=(count, n_samples), dtype=np.int8)
        bpsk_signal = (2 * symbols - 1) * signal_amplitude
        received_h1 = noise + bpsk_signal
        energy_h1 = np.sum(received_h1 * received_h1, axis=1)
        detections_h1 += int(np.count_nonzero(energy_h1 > threshold))
        completed += count

    pfa = detections_h0 / n_trials
    pd = detections_h1 / n_trials
    return threshold, pd, pfa


def parse_snr_values(value: str) -> list[float]:
    """Parse a comma-separated list of SNR values in dB."""
    try:
        values = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("SNR values must be comma-separated numbers") from exc
    if not values or not all(math.isfinite(item) for item in values):
        raise argparse.ArgumentTypeError("provide one or more finite SNR values")
    return values


def run_experiment(
    snr_values: Sequence[float],
    n_samples: int,
    n_trials: int,
    target_pfa: float,
    seed: int | None,
) -> None:
    print(f"Energy detection (N={n_samples}, trials={n_trials}, target Pfa={target_pfa:g})")
    print(f"{'SNR (dB)':>10}  {'Threshold':>12}  {'Pd':>8}  {'Pfa':>8}")
    print("-" * 46)
    for index, snr_db in enumerate(snr_values):
        trial_seed = None if seed is None else seed + index
        threshold, pd, pfa = simulate_detection(
            snr_db=snr_db,
            n_samples=n_samples,
            n_trials=n_trials,
            target_pfa=target_pfa,
            seed=trial_seed,
        )
        print(f"{snr_db:10.2f}  {threshold:12.3f}  {pd:8.4f}  {pfa:8.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate energy-detection spectrum sensing over AWGN."
    )
    parser.add_argument(
        "--snr-db",
        type=parse_snr_values,
        default=parse_snr_values("-20,-15,-10,-5,0"),
        help="comma-separated SNR values in dB (default: -20,-15,-10,-5,0)",
    )
    parser.add_argument("--samples", type=int, default=1000, help="samples per sensing decision")
    parser.add_argument("--trials", type=int, default=5000, help="Monte Carlo trials per SNR")
    parser.add_argument("--pfa", type=float, default=0.01, help="target false-alarm probability")
    parser.add_argument("--seed", type=int, default=12345, help="random seed; use a different value to vary results")
    args = parser.parse_args()

    try:
        if args.samples <= 0 or args.trials <= 0:
            parser.error("--samples and --trials must be positive")
        if not 0.0 < args.pfa < 1.0:
            parser.error("--pfa must be between 0 and 1 (exclusive)")
        run_experiment(args.snr_db, args.samples, args.trials, args.pfa, args.seed)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
