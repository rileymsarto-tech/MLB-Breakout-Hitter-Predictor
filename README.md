# MLB Breakout Hitter Predictor

## Live Application

[Launch the 2027 MLB Breakout Hitter Predictor](https://mlb-breakout-hitter-predictor-rit7s8ccka4h6p4afca4ka.streamlit.app/)

Explore player predictions, breakout rankings, model performance, feature importance, and age-based analysis through the interactive dashboard.

## Project Overview

The MLB Breakout Hitter Predictor is an independent baseball analytics and machine learning project designed to identify potential breakout hitters for the 2027 Major League Baseball season.

The project combines historical MLB statistics, advanced Statcast metrics, feature engineering, predictive modeling, and an interactive analytics dashboard.

## Project Objectives

- Identify potential breakout MLB hitters.
- Evaluate historical player development trends.
- Determine which statistical features contribute most to breakout predictions.
- Develop a reproducible machine learning workflow.
- Present analytical findings through an interactive dashboard.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Jupyter Notebook
- Streamlit
- GitHub
- MLB and Statcast data

## Methodology

1. Historical data collection (2015-2026)
2. Data cleaning and preprocessing
3. Player eligibility filtering
4. Breakout target definition
5. Advanced feature engineering
6. Machine learning model development
7. Hyperparameter optimization
8. Chronological model validation and testing
9. 2027 breakout predictions
10. Interactive dashboard development

## Model Specifications

- Model: Optimized Random Forest
- Total features: 98
- Classification threshold: 0.49
- Validation period: 2023-2024
- Testing period: 2025-2026
- Prediction season: 2027

## Model Performance

| Metric | Validation | Testing |
|---|---:|---:|
| Accuracy | 75.32% | 72.54% |
| Precision | 26.00% | 25.77% |
| Recall | 63.93% | 63.64% |
| F1 Score | 0.3697 | 0.3668 |
| ROC AUC | 0.7554 | 0.7653 |
| PR AUC | 0.2958 | 0.3864 |

## 2027 Prediction Results

| Metric | Result |
|---|---:|
| Players Evaluated | 361 |
| Predicted Breakouts | 125 |
| Predicted Non-Breakouts | 236 |
| Model Features | 98 |
| Average Breakout Score | 0.421 |
| Highest Breakout Score | 0.923 |

## Interactive Dashboard

The Streamlit dashboard includes:

- Prediction overview
- Searchable breakout hitter rankings
- Model performance analysis
- Feature importance visualization
- Age-based breakout analysis
- Project methodology
- Downloadable prediction data

## Model Limitations

Baseball performance is influenced by numerous unpredictable factors, including injuries, playing time, roster decisions, and changes in player development.

The breakout score represents an uncalibrated model-generated score rather than a guaranteed probability of future success.

The model prioritizes identifying potential breakout candidates, resulting in higher recall but relatively low precision.

Predictions should be interpreted as analytical insights rather than definitive forecasts.

## Running the Application Locally

Install the required dependencies:

    pip install -r requirements.txt

Launch the Streamlit application:

    python -m streamlit run app.py

## Future Development

- Additional player development metrics
- Probability calibration
- Improved model precision
- Annual prediction updates
- Expanded player comparison tools
- Pitcher breakout prediction models

## Author

Riley Sarto

Sports Business Management | Data Analytics

Independent Baseball Analytics Project

## Project Version

Version 1.0 - December 2026
