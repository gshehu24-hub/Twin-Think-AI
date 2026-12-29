# Twin Think AI – Smart City Traffic Stress Prediction

**[Open the live Streamlit app](https://twin-think-ai.streamlit.app)**

Public access was verified successfully in an incognito browser without signing in.

CEN352 Artificial Intelligence project.
The model was trained on synthetic data for academic purposes.

## Team Contributions

- **Gresa Shehu** handled feature engineering, model optimization, final model evaluation, Streamlit application development and deployment, and GitHub repository management.
- **Asja Lleshi** handled exploratory data analysis, data preprocessing, initial model training, and model comparison.
- **Shared responsibilities** included Kaggle experimentation, the project report, and the oral presentation.

## Run locally

Install Python 3.12 and Git. In Windows PowerShell, clone the repository and create a virtual environment on first use.

```powershell
git clone https://github.com/gshehu24-hub/Twin-Think-AI.git
cd Twin-Think-AI
py -3.12 -m venv .venv312
```

From the project folder, install the dependencies and start Streamlit.

```powershell
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe -m streamlit run app.py
```

Set the driving conditions and click **Predict Stress Index**. The app displays the prediction on a 0–100 scale, limiting values outside that range to the nearest endpoint.

## Streamlit Community Cloud

Select the GitHub repository and branch containing the app. Set the entry point to `app.py` at the repository root and select Python 3.12 in Advanced settings. Community Cloud installs the dependencies from `requirements.txt`. The app needs no secrets or external data downloads.

## Model and inputs

The app loads `models/stress_model_20_features.joblib`, a Linear Regression model trained on 35,000 samples with feature engineering and scikit-learn 1.6.1. Git excludes the previous 11-feature model, which is kept locally.

`src/preprocessing.py` converts seven inputs into 20 columns in training order.

- Five numerical inputs measure traffic density (vehicles/km), horn events per minute, average speed (km/h), signal wait time (seconds), and road quality score.
- Three weather indicators represent Foggy, Hot, and Rainy. Clear sets all three to zero.
- Two experience indicators represent Expert and Intermediate. Beginner sets both to zero.
- Ten interactions multiply each numerical input by each experience indicator. This lets the effect of each driving variable vary by experience level. The density interactions use the training names `density_expert` and `density_intermediate`.

## Model evaluation

| Metric | Score |
| --- | ---: |
| Kaggle Public RMSE | 4.86240 |
| Cross-validation RMSE | 4.8658 |
| Validation RMSE | 4.8343 |
| Validation MAE | 3.8578 |
| Validation R² | 0.9131 |
