# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

`main.py` (Python 3.13, standard library only) reads an irregularly sampled
vibration series (`{timestamps, values}`) from a `.in` file in
`MAKEFUN_INPUT_DIR` and writes `{label, onset_time}` to the matching `.out`
file in `MAKEFUN_OUTPUT_DIR`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data` (rules A/B/C from the competition brief).

How it works:

1. Low inactive floor readings are split off via the largest
multiplicative gap in the sorted values (guarded so a clean large step
is not mistaken for floor).
2. Rules A/B: fewer than 15 active readings, or an active span under
14 days, is `insufficient_data`.
3. Robust window medians are fit with step / rise / spike models; a change
must exceed the larger of 15% of the baseline and 2.5x the
window-median noise. A direct run-based spike detector catches short
spikes that occupy a single window median.
4. A change is confirmed only with at least 6 pre-onset readings spanning
at least 10 days and at least 7 post-onset readings spanning at least
14 days, and the post-onset group must itself show the departure;
otherwise the series is `insufficient_data`, unless the tail is a
decaying restart transient (`no_change`).
5. Onset is the midpoint of the gap around the first sustained departure
of the baseline, refined by the fitted kink for slow-starting rises.

Deterministic (no randomness, no time or dict-order dependence) and fast
(about 0.01 s for n = 30000, far under the 1.2 s cap). No network, no files
outside the repository.
