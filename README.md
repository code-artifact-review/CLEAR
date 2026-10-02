# CLEAR

## Description

This repository contains the source code for the paper "Code-Line-Level Defect Prediction with Association-Aware Risk Estimation and Counterfactual Analysis".

## Datasets

The [`/dataset`](/dataset/) directory contains all 9 projects from the [Line-Level Defect Prediction dataset](https://github.com/awsm-research/line-level-defect-prediction).

The file-level datasets are stored in [`/dataset/linedp_dataset/File-level/`](/dataset/linedp_dataset/File-level/) and contain the following columns:

- `File`: The file name of a source code file
- `Bug`: A label indicating whether the source code file is clean or defective
- `SRC`: The content of the source code file

The line-level datasets are stored in [`/dataset/linedp_dataset/Line-level/`](/dataset/linedp_dataset/Line-level/) and contain the following columns:

- `File`: The file name of a source code file
- `Line_number`: The line number of a source code line
- `SRC`: The content of the source code line

## Environment

The environment used in our experiments is provided in the `environment.yml` file.

## Usage

### Baselines

Please refer to the following GitHub repositories for the implementations of the baseline methods:

- [SOUND](https://github.com/shiyusunse/SOUND)
- [GLANCE](https://github.com/Naplues/CLBI)
- [DeepLineDP](https://github.com/awsm-research/DeepLineDP)

The implementation of LineDP can be found in the SOUND repository, while the implementations of ErrorProne and N-gram are available in the DeepLineDP repository.

### CLEAR

Run the following scripts in order to obtain the CLEAR results:

```bash
python "1.Data Preprocessing.py"
python "2.BoT and Spectrum Extraction.py"
python "file_level_prediction.py"
python "4.File-Level Counterfactual Analysis.py"
python "5.Token Risk Modeling.py"
python "6.Line-Level Counterfactual Analysis.py"
python "7.Causal-Aware Global Ranking and Evaluation.py"