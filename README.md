
# Predicting House Sales Prices - Linear Regression Model

A comprehensive machine learning project that builds a multiple linear regression model to predict house sales prices in Ames, Iowa using property characteristics.

## Project Overview

This project implements a complete data science workflow, from exploratory data analysis through model training and evaluation. The goal is to predict sales prices based on the ground living area and garage area of properties in Ames, Iowa.

### Dataset
- **Source**: Ames, Iowa Housing Dataset (De Cock, 2011)
- **Size**: 2,930 property sales records
- **Time Period**: 2006 onwards
- **Target Variable**: Sale_Price (in dollars)

## Key Features Used

The model predicts sales prices based on two primary features:
- **Gr_Liv_Area**: Size of above grade, ground living area (in square feet)
- **Garage_Area**: Size of garage (in square feet)

Additional dataset attributes available include:
- Year_Built, Year_Remod_Add
- Total_Bsmt_SF, First_Flr_SF, Second_Flr_SF
- Full_Bath, Half_Bath, Bedroom_AbvGr, Kitchen_AbvGr
- TotRms_AbvGrd, Fireplaces

## Project Structure

### Data Cleaning & Preprocessing
- Removal of duplicate records (7 duplicates dropped)
- Handling missing values with median imputation (numeric) and mode imputation (categorical)
- Validation of required features

### Exploratory Data Analysis (EDA)
- Distribution analysis for Sale Price, Gr_Liv_Area, and Garage_Area
- Correlation matrix visualization
- Scatter plots with regression lines for feature relationships

### Model Development

**Train-Test Split**: 75% training (2,192 samples) / 25% testing (731 samples)

**Model Coefficients**:
- Intercept: -9,648.14
- Gr_Liv_Area coefficient: 80.38 (price increase per sq ft of living area)
- Garage_Area coefficient: 145.90 (price increase per sq ft of garage area)

**Model Performance**:
- Mean Squared Error (MSE): 2,571,509,687.59
- Root Mean Squared Error (RMSE): $50,710.06

## Results & Visualizations

The project includes:
- Residual plots for model diagnostics
- Actual vs Predicted scatter plot
- Distribution and correlation heatmaps
- Regression analysis plots

## Technologies & Libraries

- **Python 3.14**
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Scikit-learn**: Machine learning (LinearRegression, train_test_split, mean_squared_error)
- **Matplotlib & Seaborn**: Data visualization

## Dependencies

```bash
pip install scikit-learn matplotlib seaborn pandas numpy
