# Spike detection and classification (EE32009 coursework)

Finds each spike in a cortical recording and classifies which of five neuron
types produced it, then writes the `Index` and `Class` vectors for datasets
D2-D6.

## Requirements

Developed with Python 3.13. Install the libraries with:

```
python -m pip install -r requirements.txt
```

(numpy, scipy, scikit-learn, matplotlib)

## Folder layout

Put the six data files in a `Dataset` folder next to the scripts:

```
spike_sorting/
    Dataset/            D1.mat ... D6.mat  (not included)
    graph_plot.py       data loading and exploratory plots
    preprocess.py       band-pass filter
    noise.py            noise matching for training data
    detect.py           spike detection and detection scoring
    classify.py         peak-aligned windows and the neural network
    predict.py          produces the submission files
    evaluate.py         simulated marker used for tuning
    requirements.txt
```

## How to run

Run from the folder containing the scripts.

| Command | What it does |
|---|---|
| `python predict.py` | Creates `Submission/D2.mat` ... `D6.mat` and `submission.zip` (the files to upload). Takes a few minutes. |
| `python evaluate.py` | Simulated marker: runs the experiment in its `__main__` block (the other experiments are listed there as comments; edit to choose). |
| `python detect.py` | Scores the spike detector on D1 and shows which spikes it misses. |
| `python classify.py` | Quick classifier check on clean D1. |
| `python graph_plot.py` | Summary statistics and exploratory plots of all recordings. |
| `python preprocess.py` | Plots raw against band-pass filtered signals. |

Only `predict.py` is needed to reproduce the submission. All random seeds are
fixed, so repeated runs give the same files.

## Method

1. **Band-pass filter** (zero-phase Butterworth, 25 Hz to a per-dataset upper
   cut-off). The upper cut-off falls as noise rises: 1500 Hz for D2-D3, 1000 Hz
   for D4 and 700 Hz for D5-D6.
2. **Detection:** peaks above `k` times a noise level estimated from the median
   absolute value (`k = 3.0`). Each peak is converted to a spike start by
   subtracting a fixed 11-sample delay.
3. **Classification:** a 70-sample window centred on each peak is scaled and
   classified by a small neural network (MLP, hidden layers of 64 and 32).
   Windows are aligned on the peak, not the estimated start, which removed a
   systematic confusion between classes.
4. **Noise-matched training:** the classifier is trained on D1 with white noise
   added to match each target recording's noise level (three noisy copies per
   dataset), then filtered with the same band as the target.
5. **Tuning:** `evaluate.py` imitates the marker on noisy copies of D1 (first
   80% of spikes for training, last 20% for testing). Its predictions agreed with
   the real feedback to within about 0.01-0.06 on the combined score.

