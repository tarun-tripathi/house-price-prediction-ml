# House Price Prediction using Machine Learning

A supervised regression project that predicts median house value from the California Housing dataset and compares three models.

## Results

Evaluated on a held-out 20% test set (`random_state=42`). The target is `MedHouseVal`, in units of $100,000.

| Model | RMSE | R² |
|:--|--:|--:|
| Linear Regression | 0.746 | 0.576 |
| Decision Tree | 0.704 | 0.622 |
| **Random Forest** (100 trees) | **0.505** | **0.805** |

**Takeaway:** the Random Forest is clearly the best model. Its average error is about $50,000 and it explains roughly 80% of the variance, while the linear model cannot capture the non-linear relationship between location, income and price.

## Dataset

California Housing, loaded directly with `sklearn.datasets.fetch_california_housing`, so there is nothing to download manually. It has 20,640 districts and 8 features: median income, house age, average rooms and bedrooms, population, average occupancy, latitude and longitude.

## Approach

1. Load the data and explore it (summary statistics, distributions, correlation heatmap)
2. Split into 80% train and 20% test
3. Scale features with `StandardScaler` (used for the linear model)
4. Train Linear Regression, Decision Tree and Random Forest
5. Compare models using RMSE and R²

## Run it

```bash
pip install -r requirements.txt jupyter
jupyter notebook house_price_prediction.ipynb
```

The notebook also runs in Google Colab without changes.

## Tools

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

## Possible next steps

- Hyperparameter tuning with cross-validation (`GridSearchCV`)
- Try gradient boosting (XGBoost or LightGBM)
- Feature engineering, for example rooms per household and distance to the coast

## Author

Tarun Tripathi
