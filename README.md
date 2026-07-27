# Project 2: Professional Website with Data Analytics Dashboard

This project combines a polished website with a data analysis workflow for an order-volume forecasting task.

## What is included

- A modern one-page professional website
- A data analytics dashboard section
- A dataset file for the project
- A Jupyter notebook for analysis
- A Python script that performs cleaning, EDA, feature engineering, model training, and visualization

## Project files

- index.html: Main website page
- styles.css: Website styling
- script.js: Navigation and dashboard behavior
- aisles.csv: Dataset used for the project
- analyze_orders.py: Python analysis script
- order_analysis.ipynb: Jupyter notebook with the workflow
- analysis_summary.json: Summary of model results
- dashboard_chart.png: Chart used in the dashboard
- prediction_chart.png: Actual vs predicted chart
- trend_chart.png: Order trend visualization
- weekday_chart.png: Orders by day of week chart

## Analysis workflow

The Python workflow includes:

- Data cleaning and preprocessing
- Handling missing values
- Encoding categorical variables
- Normalizing numerical features
- Exploratory data analysis (EDA)
- Feature engineering with lag and moving average variables
- Training multiple regression models
- Evaluating performance using RMSE, MAE, and R²
- Generating charts for the website dashboard

## Models used

- Linear Regression
- Random Forest Regressor
- LightGBM Regressor

## How to run the website

Open index.html in any browser, or use a local development server if you prefer.

## How to run the analysis

From the project folder, run:

```powershell
python analyze_orders.py
```

## How to open the notebook

Run:

```powershell
jupyter notebook
```

Then open order_analysis.ipynb from the browser window.

## Notes

The dashboard shown on the site is based on generated model outputs and charts created by the analysis script.
