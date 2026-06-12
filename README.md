# Satellite Telemetry Anomaly Detection using LSTM and Isolation Forest

An end-to-end machine learning project for detecting anomalies in satellite telemetry time-series data using deep learning and unsupervised anomaly detection techniques.

The system uses an LSTM model to learn normal telemetry behaviour and generate prediction residuals. These residual patterns are then used with Isolation Forest to identify abnormal satellite sensor behaviour.

---

## Project Overview

Satellite systems continuously generate telemetry data from onboard sensors. Detecting abnormal patterns early is important because failures or unusual behaviour may not be obvious from raw sensor readings.

This project builds a time-series anomaly detection pipeline that can:

- Process satellite telemetry data
- Learn normal sequential behaviour using LSTM
- Generate anomaly scores from prediction errors
- Detect abnormal patterns using Isolation Forest
- Visualize detected anomalies through an interactive dashboard

---

## Tech Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- TensorFlow / Keras
- LSTM Neural Network
- Isolation Forest
- Streamlit
- Plotly / Matplotlib

---

## Machine Learning Approach

### 1. Data Preprocessing

The raw telemetry time-series data is cleaned and transformed before modelling.

Main steps:

- Load telemetry sensor readings
- Handle missing values
- Normalize numerical features
- Create time-window sequences
- Split data into training and testing sets

### 2. LSTM Forecasting Model

An LSTM model is used to learn temporal dependencies in satellite telemetry data.

The model predicts expected sensor behaviour based on previous time steps.

### 3. Residual-Based Anomaly Detection

Prediction residuals are calculated as the difference between actual and predicted telemetry values.

Large residuals indicate unusual behaviour.

### 4. Isolation Forest

Isolation Forest is applied on residual-based features to classify anomalous points.

This helps detect patterns that deviate from normal operating behaviour.

---

## Dataset

The project uses NASA SMAP satellite telemetry time-series data.

Dataset type:

- Multivariate time-series telemetry data
- Sensor readings collected over time
- Labels available for anomalous regions

Approximate dataset size: add after checking local data folder size.

---

## Features

- Time-series preprocessing pipeline
- LSTM-based sequence forecasting
- Residual feature extraction
- Isolation Forest anomaly detection
- Anomaly score generation
- Visualization of detected anomalies
- Streamlit-based interactive dashboard

---

## Evaluation Metrics

The project can be evaluated using:

- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- Anomaly detection delay

Current evaluation status:

Model evaluation is in progress. Initial implementation successfully generates anomaly scores and visualizes detected abnormal telemetry behaviour.

---

## Project Structure

```text
Satellite-Telemetry-Anomaly-Detection/
│
├── data/                 # Dataset files
├── models/               # Saved model files
├── notebooks/            # Experiment notebooks
├── src/                  # Source code
├── reports/              # Results and plots
├── app.py                # Streamlit dashboard
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
