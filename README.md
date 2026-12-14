# Satellite-Imagery-Property-Valuation
Multimodal ML project combining satellite imagery and tabular data for property price prediction

This project implements an end-to-end multimodal property valuation system that predicts residential house prices by combining:

Tabular housing attributes (size, quality, location)

Satellite imagery–derived visual features (neighborhood context)

Traditional real estate valuation models rely only on numeric data and often fail to capture environmental and neighborhood quality, which strongly influences property prices.
This project addresses that gap by integrating satellite imagery, computer vision, and machine learning into a single predictive pipeline


 objectives

1 Predict house prices using a multimodal regression framework

2 Extract neighborhood context from satellite images

3 Engineer interpretable visual features (greenery, density, built-up areas)

4 Fuse image and tabular data into a single model

5 Evaluate performance using both ML and business metrics

6  Build an industry-ready, explainable valuation system

├── MAPBOX_satellite_data_fetcher_file.py
├── image_feature_extraction.py
├── Tabular_eda.py
├── geospatial_EDA.py
├── multimodel_fusion_and_evaluation.py
├── Architecture_diagram.py
│
├── Detailed_Multimodal_Property_Valuation_Project_Report.pdf
├── Multimodal_Property_Valuation_Workflow.pdf
├── GitHub_README_Multimodal_Property_Valuation.pdf
│
├── feature_importance.png
├── model_evaluation_plots.png
│
├── train.xlsx
├── test.xlsx
├── final_predictions.xlsx
│
├── sample satellite images (*.jpg)
└── README.md


Tabular Data ──┐
               ├──► Feature Fusion ─► XGBoost Regressor ─► Price Prediction
Satellite Images ─► Image Processing & Feature Extraction ─┘


🔹 Step-by-Step Workflow 

1️⃣ Tabular Data Analysis
File: Tabular_eda.py

Distribution of prices

Relationship between size, quality, and price

Correlation analysis

Outlier detection

Purpose:

Understand which structural attributes drive pricing.

2️⃣ Geospatial & Location Analysis

File: geospatial_EDA.py

Latitude–longitude visualization

Price variation across locations

Neighborhood clustering

Spatial pricing trends

Purpose:

Prove that location alone is insufficient without visual context.

4️⃣ Image Feature Engineering

File: image_feature_extraction.py

Extracts interpretable visual features, including:

Feature	Meaning
green_ratio	Vegetation / parks
water_ratio	Lakes / rivers
edge_density	Roads & buildings
built_up	Urban density
CNN statistics	Visual complexity

Purpose:

Convert images into economically meaningful numeric features.



4️⃣ Image Feature Engineering

File: image_feature_extraction.py

Extracts interpretable visual features, including:

Feature	Meaning
green_ratio	Vegetation / parks
water_ratio	Lakes / rivers
edge_density	Roads & buildings
built_up	Urban density
CNN statistics	Visual complexity

Purpose:

Convert images into economically meaningful numeric features.


6️⃣ Model Evaluation

Outputs:

feature_importance.png

model_evaluation_plots.png

Metrics used:

RMSE

R² Score

MAPE

Accuracy within ±10% and ±20%

Purpose:

Validate both statistical performance and business usefulness


.

🤖 Model Choice
Why XGBoost?

Handles nonlinear interactions

Robust to noisy image features

Works well with mixed feature types

Built-in regularization

Feature importance for explainability

This makes XGBoost ideal for real estate valuation systems used in industry.



# 🛰️ Satellite Imagery–Based Property Valuation

A Multimodal Machine Learning System for Real Estate Price Prediction

---

## 📌 Description

This project implements a **multimodal property valuation system** that predicts residential house prices by combining **tabular housing data** with **satellite imagery–derived visual features**.

Traditional real estate valuation models rely only on structured attributes such as size, number of rooms, and location coordinates. However, these models fail to capture **neighborhood and environmental context**, which significantly influences property prices.  

To overcome this limitation, this project integrates **satellite imagery** with machine learning to extract neighborhood characteristics such as greenery, water proximity, road density, and urbanization, and fuses them with tabular data for improved valuation accuracy.

### 🔑 Key Features
- Multimodal learning (tabular + satellite imagery)
- Automated satellite image fetching using Mapbox API
- Interpretable image feature extraction
- Robust regression using regularized XGBoost
- Business-oriented evaluation metrics
- Industry-ready and explainable architecture

---

## 🧠 Project Architecture

Tabular Data (CSV)
│
├──► Tabular Feature Engineering
│
Satellite Images (Mapbox API)
│
├──► Image Feature Extraction
│
└──────────────► Feature Fusion
│
XGBoost Regressor
│
Property Price Prediction


---

## ⚙️ Installation Instructions

### Prerequisites
- Python 3.8+
- Git (optional)
- Mapbox API access token

### Required Python Libraries
```bash
pip install numpy pandas scikit-learn xgboost opencv-python matplotlib seaborn requests






