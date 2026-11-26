# Energy Detection Based Spectrum Sensing

A Python Monte Carlo simulation of an energy detector for cognitive-radio spectrum sensing. It models two hypotheses:

- **H0 (vacant channel):** received samples contain additive white Gaussian noise (AWGN) only.
- **H1 (occupied channel):** a BPSK primary-user signal is received along with AWGN.

For each sensing decision, the detector sums the squares of `N` real received samples and compares the energy with a threshold. The threshold is chosen from the chi-square distribution to meet the requested false-alarm probability (`Pfa`). The simulation reports empirical detection probability (`Pd`) and false-alarm probability for each SNR.

## Requirements

- Python 3.9 or newer
- NumPy
- SciPy

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python energy_detection.py
```

Choose SNR points, samples per decision, number of Monte Carlo trials, target `Pfa`, and random seed:

```bash
python energy_detection.py --snr-db=-20,-15,-10,-5,0 --samples 1000 --trials 10000 --pfa 0.01 --seed 7
```

The output is a table containing SNR, energy threshold, `Pd`, and measured `Pfa`. Increasing the number of trials improves the accuracy of the estimated probabilities. The simulation uses real-valued AWGN and BPSK samples; complex-valued models can use twice as many chi-square degrees of freedom for the same number of complex samples.
