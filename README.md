# Time-resolved EEG decoding: animal vs non-animal images

An exploratory MATLAB project for practising EEG data analysis and testing a time-resolved classification pipeline. Using single-subject EEG (subject S12), I explored whether a linear support vector machine (SVM) could distinguish animal from non-animal images at different times after stimulus onset.

The focus was on building and testing the analysis workflow: selecting and balancing trials, normalising features using training data, running repeated hold-out splits, comparing electrode subsets, and comparing pseudo-averaged with single-trial test data. The results describe this exploratory analysis rather than a validated decoding system.

## Task and data

- 22,248 epoched trials from 64 electrodes (FCz as reference), from -200 to 1,000 ms around stimulus onset.
- Concept information from the object concepts table (1,854 concepts, with human-rated categories).
- Animal class: animal, insect and bird concepts. Non-animal class: tool, fruit, vegetable and vehicle concepts.
- Trials equalised across classes and capped at 100 per class.
- The EEG data and the helper function `findPresentationIndices_LS.m` were provided for the course and are not redistributed here.

## Method

- Repeated random hold-out cross-validation: 10 iterations, 70% training and 30% testing.
- Features at each of 88 time points (every second sample) are the electrode amplitudes, z-scored using the training data only.
- Linear SVM (`fitcsvm`, box constraint 1).
- Part 1 and Part 2 average the test trials into 5 pseudo-trials of 6 trials each. Part 3 uses single test trials.
- Null distribution: test labels shuffled 5 times per iteration, giving 50 values per time point, and a 95% interval from the 2.5th and 97.5th percentiles.
- Random seed fixed with `rng(40)`.

## Analyses and results

| Part | Electrodes | Test trials | Result |
|---|---|---|---|
| 1 | All 64 | Pseudo-averaged | Accuracy did not exceed the 95% permutation interval at any time point. |
| 2 | Frontal only (7 channels) | Pseudo-averaged | Accuracy did not exceed the 95% permutation interval at any time point. |
| 2 | Posterior only (8 channels) | Pseudo-averaged | Accuracy did not exceed the 95% permutation interval at any time point. |
| 3 | All 64 | Single trials | Accuracy exceeded the 95% permutation interval at about 190 ms. |

Part 3 shows a transient effect in the range of early visual processing (about 170 to 200 ms) that did not appear with pseudo-averaging.

![Part 1: all electrodes, pseudo-averaged](figures/figure1_all_electrodes_pseudo_averaged.png)

![Part 3: single trials](figures/figure4_single_trial_no_pseudo_averaging.png)

The frontal and posterior figures are in `figures/`. The full write-up is in `report/EEG-decoding-report.pdf`.

## Repository contents

- `code/part1_all_electrodes_pseudo_averaged.m`: Part 1.
- `code/part2_frontal_electrodes.m` and `code/part2_posterior_electrodes.m`: Part 2.
- `code/part3_single_trial_no_pseudo_averaging.m`: Part 3.
- `figures/`: decoding accuracy over time for each analysis.
- `report/EEG-decoding-report.pdf`: methods, results and discussion.

## Running the code

Requires MATLAB with the Statistics and Machine Learning Toolbox. Place `S12_epoched.mat`, `S12_epoched_eventlist.mat`, `object_concepts.xlsx` and `findPresentationIndices_LS.m` in the working directory, then run each script. Each script saves its decoding accuracies (`DA`) and permutation accuracies (`DA_sh`) to `.mat` files.
