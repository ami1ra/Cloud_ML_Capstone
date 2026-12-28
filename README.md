Cloud based machine learning for predictive maintenance

Overview

A machine learning approach has been developed to predict when machines will fail – based on machine data. An XGBoost model has been used along with AWS’ SageMaker Batch Transform service to make predictions ‘in-the-cloud’.

Data

AI4I 2020 Predictive Maintenance Dataset

UCI Machine Learning Repository

Information relating to machines includes:

Machine type

Air temperature

Process temperature

Rotational speed

Torque

Tool wear

Machine failure is to be predicted.

Data can be found in the ‘data/’ folder.

### Dataset Reference

UCI Machine Learning Repository. AI4I 2020 Predictive Maintenance Dataset.

- DOI: 10.24432/C5HS5C
- Licence: Creative Commons Attribution 4.0 (CC BY 4.0)
- Source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

Model

An XGBoost model is used for this project.

Model details

Algorithm XGBoost

Number of estimators 100

Maximum depth 3

Learning rate 0.1

Threshold 0.3

A separate file has been created to hold pre-processing information which is used to process data prior to making predictions.

## Model Training

An XGBoost model was trained using the AI4I 2020 data to predict when machines would fail.

Prior to model training, data was processed. A model was created using 100 estimators and maximum tree depth of 3 – along with a learning rate of 0.1.

Both the model and data pre-processing information were stored in files called ‘model.pkl’ and ‘preprocessing.pkl’ respectively for later use.

Project

```text
Cloud_ML_Capstone/
│
├── data/
│   └── ai4i2020.csv
│
├── evidence/
│
├── models/
│   ├── model.pkl
│   ├── preprocessing.pkl
│   └── model_config.json
│
├── src/
│   └── inference.py
│
├── tests/
│   └── test_inference.py
│
├── 01_data_exploration.ipynb
├── requirements.txt
├── requirements_versions.json
├── .gitignore
└── README.md
```


Installation

First, clone the project from GitHub:

```bash
git clone https://github.com/ami1ra/Cloud_ML_Capstone.git
cd Cloud_ML_Capstone
```


Then install any necessary Python libraries:

```bash
python -m pip install -r requirements.txt
```


Making Predictions

The code to make predictions is contained within ‘src/inference.py’.

Given machine data, this code returns:

Predicted class

Prediction

Model version

Model score

Prediction threshold

For example:

```python
{
    "Type": "L",
    "Air temperature [K]": 298.1,
    "Process temperature [K]": 308.6,
    "Rotational speed [rpm]": 1500,
    "Torque [Nm]": 40.0,
    "Tool wear [min]": 100
}
```


Input data is checked and then processed (using the previously saved pre-processing information) to produce a model prediction.

AWS SageMaker

The trained model was deployed via AWS’ SageMaker service to make batch predictions.

Details of the deployment are as follows:

Instance type ml.m5.large

Number of instances 1

Number of input records 1,500

Prediction threshold 0.3

The batch prediction was successfully made.

Project: Cloud ML Capstone

Application: Machine Failure Prediction

Model: XGBoost Classification

Hence, predictions were seen to agree across both environments.

Testing

Unit testing has been conducted using Python’s ‘unittest’ library.

To execute the tests:

```bash
python -m unittest discover -s tests -p "test_inference.py" -v
```


Tests check for:

Correct data.

Missing data.

Unsupported machine types.

Non-numeric data.

Non-finite numbers.

Incorrectly formatted data.

So far, 6 tests have passed.

Limitations

Predictions are influenced by the data provided regarding machines.

Whilst the model has been trained on data from the AI4I 2020 dataset, it may not work for all actual industrial situations.

Even if a machine is predicted to fail, it does not necessarily follow that it will fail.

As mentioned above, the prediction threshold influences both the identification of machine failures and the generation of false predictions.

Note that this project provides assistance for predicting machine failures and is not meant to replace expert checks of machinery.

Tools

Python

Pandas

NumPy

Scikit-learn

XGBoost

Joblib

AWS SageMaker

Jupyter

GitHub

Repository

https://github.com/ami1ra/Cloud_ML_Capstone

Project name: Cloud ML Capstone

Use: Machine failure prediction

Model: XGBoost classification.

## Model Reloading

The trained model and preprocessing information are saved as separate files:

- `models/model.pkl`
- `models/preprocessing.pkl`
- `models/model_config.json`

The inference script in `src/inference.py` loads these saved files and uses them to preprocess new machine data and generate predictions.

This allows predictions to be made without retraining the model.


### Deployment Results

The SageMaker Batch Transform job completed successfully.

- Instance type: ml.m5.large
- Number of instances: 1
- Input records processed: 1,500
- Job duration: 85.579 seconds
- Prediction threshold: 0.3

The predictions generated by the cloud deployment matched the local model predictions. The maximum difference between prediction scores was approximately 1.11 × 10⁻¹⁶, with no differences in predicted classes.

## Environment and Package Versions

The project uses the following Python and package versions:

| Software | Version |
|---|---|
| Python | 3.13.5 |
| Pandas | 3.1.2 |
| NumPy | 2.5.5 |
| Scikit-learn | 1.10.0 |
| XGBoost | 3.4.1 |
| Joblib | 1.6.0 |

The package versions are also recorded in `requirements.txt` and `requirements_versions.json`.

## AWS Cleanup

After completing the batch prediction process, temporary AWS resources were cleaned up to avoid unnecessary resource usage.

The trained model files and prediction results were retained locally for reproducibility and project evaluation.



