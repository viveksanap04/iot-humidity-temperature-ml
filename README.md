
# IoT Humidity and Temperature Monitoring with Machine Learning

## Project Overview
An IoT-based project that collects real-time temperature and humidity data using ESP32 and DHT22 sensors.

The collected data is stored in Firebase and used for Machine Learning and Deep Learning experiments.

## Technologies Used
- Python
- ESP32
- DHT22 Sensor
- Firebase Realtime Database
- Machine Learning
- Deep Learning
- TensorFlow
- Scikit-learn

## Project Objectives
- Monitor real-time temperature and humidity.
- Store sensor readings in Firebase.
- Collect historical datasets.
- Perform data analysis.
- Predict temperature and humidity using ML and DNN models.

## Project Status
Under Development.

## Running Experiments
Each experiment phase is organized into three notebooks:

1. Run `01_data_analytics/01_data_cleaning.ipynb` to clean, resample, and save the feature data.
2. Run `02_ML/02_random_forest.ipynb` to train the Random Forest model.
3. Run `03_DNN/03_dnn_forecasting.ipynb` to train the DNN and compare both models.

The notebooks are available under `experiments/phase_1_1day/` and
`experiments/phase_2_7day/`. Generated model files and results are saved to the
matching `outputs/` phase folder.

## Author
Vivek Sanap
