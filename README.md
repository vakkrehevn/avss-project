# Audio-Visual Source Separation (AVSS) with PyTorch

<p align="center">
  <a href="#about">About</a> •
  <a href="#installation">Installation</a> •
  <a href="#training">Training</a> •
  <a href="#inference">Inference</a> •
  <a href="#evaluation">Evaluation</a> •
  <a href="#credits">Credits</a> •
  <a href="#license">License</a>
</p>

## About

This repository contains an audio-only solution to the AVSS project
implemented in PyTorch. It includes Conv-TasNet and DPRNN-TasNet,
with the base DPRNN-TasNet used as the final model.

See the task assignment [here](https://github.com/markovka17/dla/blob/2026/project_avss/README.md).


## Installation

Follow these steps to install the project:

0. (Optional) Create and activate new environment using [`conda`](https://conda.io/projects/conda/en/latest/user-guide/getting-started.html) or `venv` ([`+pyenv`](https://github.com/pyenv/pyenv)).

   a. `conda` version:

   ```bash
   # create env
   conda create -n dla_avss python=3.12

   # activate env
   conda activate dla_avss
   ```

   b. `venv` (`+pyenv`) version:

   ```bash
   # create env
   ~/.pyenv/versions/3.12/bin/python3 -m venv dla_avss

   # alternatively, using default python version
   python3 -m venv dla_avss

   # activate env
   source dla_avss/bin/activate
   ```

1. Install all required packages

   ```bash
   pip install -r requirements.txt
   ```
   For GPU execution, install a CUDA-compatible PyTorch build.


2. Install `pre-commit`:
   ```bash
   pre-commit install
   ```

3. Download the [DPRNN-TasNet checkpoint](https://drive.google.com/file/d/1BYPMNpmaqsXmiTuphY-6_MXjH81wYjG6/view?usp=sharing) and save it as `saved/model_best.pth`.

## Training

Training uses Hydra configs from `src/configs`. Configure Comet ML before running:

```bat
set "COMET_API_KEY=YOUR_API_KEY"
set "AVSS_DATA_DIR=D:\path\to\dla_dataset"
```

The command above is for Windows Anaconda Prompt. On Linux, use:

```bash
export COMET_API_KEY=YOUR_API_KEY
export AVSS_DATA_DIR=/path/to/dla_dataset
```

To train the base DPRNN-TasNet:

```bash
python train.py -cn baseline model=dprnn_tasnet writer.run_name=dprnn_tasnet
```

To train Conv-TasNet:

```bash
python train.py -cn baseline model=conv_tasnet writer.run_name=conv_tasnet
```

Override settings through Hydra arguments, for example:

```bash
python train.py -cn baseline model=dprnn_tasnet writer.run_name=dprnn_tasnet_bs2 dataloader.batch_size=2
```

To overwrite an existing experiment directory, add `trainer.override=true`.


## Inference

Audio must be mono at 16 kHz.
Place `.wav`, `.flac` or `.mp3` files in the following directory:

```text
data/custom/
├── audio/
│   ├── mix/
│   │   ├── speaker1_speaker2.wav
│   │   └── speaker3_speaker4.flac
│   ├── s1/
│   └── s2/
└── mouths/
```

Place the DPRNN-TasNet checkpoint at `saved/model_best.pth`.

Run inference:

```bash
python inference.py datasets.inference.audio_dir=data/custom
```

Predictions are saved as wav with matching file names:

```text
data/saved/inference/inference/
├── s1/
│   ├── speaker1_speaker2.wav
│   └── speaker3_speaker4.wav
└── s2/
    ├── speaker1_speaker2.wav
    └── speaker3_speaker4.wav
```
Paths can be overridden:

```bash
python inference.py datasets.inference.audio_dir=path/to/dataset inferencer.save_path=/absolute/path/to/predictions
```

The dataset directory must contain an `audio` subdirectory. `s1` and `s2` subdirectories are optional and used only for evaluation. The audio-only model does not use `mouths`. Predictions are saved
in the inference/s1 and inference/s2 subdirectories of inferencer.save_path.

## Evaluation

Place reference audio in `data/custom/audio/s1` and `data/custom/audio/s2`. Each reference must have the same WAV filename as its prediction:

```text
data/custom/audio/
├── mix/
│   └── speaker1_speaker2.wav
├── s1/
│   └── speaker1_speaker2.wav
└── s2/
    └── speaker1_speaker2.wav
```

After inference, calculate SI-SNR, SI-SNRi, SDR, SDRi, PESQ and STOI:

```bash
python calc_metrics.py data/custom/audio data/saved/inference/inference data/metrics.json --metrics SI-SNR SI-SNRi SDR SDRi PESQ STOI
```

Here, the first argument points to the directory containing mixtures and references, the second to the predicted `s1` and `s2` directories, and the third specifies the output JSON file. If you changed `inferencer.save_path`, pass its `inference` subdirectory as the second argument.

## СometML experiments

https://www.comet.com/konstantin-stakheev/avss-project/view/new/panels
https://www.comet.com/qwertypavel491/dla-avss/view/new/panels

## Generative AI Disclosure

No generative AI tools were used in this project.



## Credits

This repository is based on a [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](/LICENSE)
