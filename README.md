<div align="center">

<img src="https://raw.githubusercontent.com/SURA-Keelani/SURA-Keelani.github.io/main/assets/images/projects/echogen.png" alt="EchoGen project artwork — AI voice signal analysis" width="100%">

# EchoGen

**Voice intelligence · Acoustic signal exploration · Deep learning research**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18.1-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.42.2-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
![Test accuracy](https://img.shields.io/badge/Test%20accuracy-97.89%25-7C3AED?style=flat-square)

[Overview](#overview) · [Results](#results) · [Application](#application) · [Quick start](#quick-start) · [Portfolio](https://sura-keelani.github.io/)

</div>

## Overview

EchoGen is an academic deep learning and signal-processing project developed as part of the DA450 Deep Learning course at Yarmouk University, Jordan.

The refactored project provides two independent workflows:

- **Audio Lab:** inspect WAV recordings, visualize signal waveforms, measure amplitude and extract legacy MFCC-based descriptors.
- **Tabular Model:** classify precomputed acoustic features using a trained deep neural network and its saved preprocessing pipeline.

The two workflows deliberately remain separate: the 20 descriptors extracted from WAV files in the legacy interface are not equivalent to the 20 acoustic features in the training CSV.

## Results

The refactored DNN was trained and evaluated locally on Windows using Python 3.12.16. The best checkpoint was selected using validation loss, and the test partition was evaluated afterwards.

| Metric | Held-out test result |
| :--- | ---: |
| **Accuracy** | **97.89% (465 / 475)** |
| Weighted precision | 97.90% |
| Weighted recall | 97.89% |
| Weighted F1-score | 97.89% |
| Macro F1-score | 97.89% |
| ROC AUC | 0.9963 |
| Binary log loss | 0.07775 |

Best validation checkpoint: epoch 48, validation loss 0.05333 and validation accuracy 98.53%. Early stopping occurred at epoch 58.

The original 2024 academic report recorded 95.74% test accuracy using a different experimental setup and split. The 2.15-percentage-point difference is descriptive only, not a controlled head-to-head comparison.

### Evaluation plots

<table>
  <tr>
    <td width="50%"><img src="results/confusion_matrix.png" alt="Held-out test confusion matrix"><br><strong>Confusion matrix</strong></td>
    <td width="50%"><img src="results/roc_curve.png" alt="Held-out ROC curve"><br><strong>ROC curve</strong></td>
  </tr>
  <tr>
    <td><img src="results/accuracy_curve.png" alt="Training and validation accuracy"><br><strong>Accuracy curve</strong></td>
    <td><img src="results/loss_curve.png" alt="Training and validation loss"><br><strong>Loss curve</strong></td>
  </tr>
</table>

[Metrics (JSON)](results/metrics.json) · [Classification report (CSV)](results/classification_report.csv) · [Training history (CSV)](results/training_history.csv)

## Dataset and preprocessing

Source: [Voice Gender recognition dataset — Primary Objects, Kaggle](https://www.kaggle.com/datasets/primaryobjects/voicegender).

| Dataset property | Value |
| :--- | ---: |
| Original records | 3,168 |
| Acoustic input features | 20 |
| Exact duplicate rows removed | 2 |
| Unique records | 3,166 |
| Training records | 2,216 |
| Validation records | 475 |
| Test records | 475 |

The pipeline validates numeric inputs, removes duplicates, rejects conflicting labels, preserves the feature order, and uses stratified splits with random seed 42. The MinMaxScaler is fitted on the training partition only and saved alongside the model.

```mermaid
flowchart LR
    A["voice.csv"] --> B["Validate schema and remove duplicates"]
    B --> C["Stratified split"]
    C --> D["Training"]
    C --> E["Validation"]
    C --> F["Test"]
    D --> G["Fit MinMaxScaler"]
    G --> H["Train DNN"]
    E --> I["Transform with saved scaler"]
    I --> H
    H --> J["Best validation checkpoint"]
    F --> K["Transform with saved scaler"]
    K --> L["Held-out evaluation"]
    J --> L
```

## Model architecture

The tabular DNN preserves the dense-layer architecture of the original academic report.

| Layer | Output units | Activation | Parameters |
| :--- | ---: | :--- | ---: |
| Input | 20 | — | 0 |
| Dense + Dropout (0.2) | 128 | ReLU | 2,688 |
| Dense + Dropout (0.2) | 64 | ReLU | 8,256 |
| Dense + Dropout (0.2) | 32 | ReLU | 2,080 |
| Output | 1 | Sigmoid | 33 |
| **Total** | | | **13,057** |

Adam optimizer, binary cross-entropy, validation-based checkpointing and early stopping. The saved model uses the dataset encoding female = 0, male = 1.

## Application

The local Streamlit interface uses a violet/cyan dark theme matching the [portfolio](https://sura-keelani.github.io/).

| Audio Lab | Tabular Model |
| :--- | :--- |
| WAV upload and playback | Validated feature CSV upload |
| Duration, sample rate, source channels | 20 ordered acoustic inputs |
| Waveform and amplitude visualization | Saved scaler and DNN |
| 18 MFCCs, spectral centroid and zero-crossing rate | Model scores, dataset labels and CSV export control |

Out-of-training-range values are flagged in the tabular interface. Scores are sigmoid outputs, not calibrated confidence estimates.

### Live application screenshots

<img src="assets/audio-lab.webp" alt="EchoGen Audio Lab running locally with an uploaded recording and waveform" width="100%">

<table>
  <tr>
    <td width="50%"><img src="assets/audio-descriptors.webp" alt="Real MFCC descriptor extraction in EchoGen"><br><strong>Audio descriptor extraction</strong></td>
    <td width="50%"><img src="assets/tabular-predictions.webp" alt="Real tabular model prediction output and out-of-range warning"><br><strong>Tabular prediction and CSV export</strong></td>
  </tr>
</table>

These screenshots show the locally tested application. No source audio recordings are included in the repository.

## Quick start

Python 3.11 or 3.12 (64-bit) is recommended. The following commands are for Windows PowerShell.

```powershell
git clone https://github.com/SURA-Keelani/EchoGen.git
cd EchoGen
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

If your Python launcher uses a provider-specific tag, run `py --list` and use the installed Python 3.12 tag when creating the environment. Open the local address printed by Streamlit. The trained model and scaler are included; retraining is optional.

### Training and evaluation

```powershell
.\.venv\Scripts\python.exe -m src.data_loader
.\.venv\Scripts\python.exe -m src.models
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.evaluate
```

### Tabular prediction

```powershell
.\.venv\Scripts\python.exe -m src.predict --csv data/voice.csv
```

The example CSV contains both training and test records, so running it is an interface demonstration, not a new independent accuracy evaluation. Only load trusted model and scaler files; the included artifacts were created by this project's training pipeline.

## Repository structure

```text
EchoGen/
├── .streamlit/              # Dark interface theme
├── app/                     # Streamlit application
├── assets/                  # Project visual assets
├── data/                    # Original precomputed feature dataset
├── docs/                    # Original academic reports and presentation
├── legacy/code/             # Original scripts retained unchanged
├── models/                  # Refactored DNN and saved scaler
├── results/                 # Measured metrics, history and plots
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── feature_extraction.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/                   # Reserved for automated regression tests
├── .gitignore
├── requirements.txt
└── README.md
```

## Limitations and responsible use

- The model predicts the two labels present in the source dataset; acoustic patterns cannot establish a person's gender identity.
- The CSV has no speaker identifiers suitable for a speaker-disjoint split. The reported row-level holdout does not establish generalization to unseen speakers, languages, recording devices or real-world settings.
- The WAV workflow is descriptive signal analysis only. The legacy WAV model's original preprocessing and label order have not been validated, and the refactored tabular model does not classify raw audio.
- Private voice recordings are not included. The original academic materials are preserved in `docs/` and `legacy/code/`.
- This is a research and educational project, not a system for screening, profiling, or making decisions about people.

## Academic credits

**Yarmouk University — DA450 Deep Learning (First Term 2024)**

Original project team: Ahmed M. Jarrah, Sewar M. Qudah, Shaimaa Al-Hussain and Sura S. Keelani.

Supervisor: Dr. Zeyad Hailat.

The repository refactor and portfolio presentation are maintained by **Sura Keelani**. See the [original project report](docs/DA%20450%20-%20FINAL%20report.pptx.docx) and [presentation](docs/DA450Presentation.pptx) for the original team work.

<div align="center">

**EchoGen · Research, engineering and learning**

[GitHub profile](https://github.com/SURA-Keelani) · [Portfolio](https://sura-keelani.github.io/)

</div>
