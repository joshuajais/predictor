# Import necessary libraries
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# # Sample dataset (replace with your actual data)
# data = {
#     "Print Speed": [50, 60, 55, 70, 65, 80, 75, 85, 90, 100],
#     "Layer Thickness": [0.1, 0.15, 0.2, 0.1, 0.15, 0.2, 0.1, 0.15, 0.2, 0.1],
#     "Infill Density": [20, 30, 40, 20, 30, 40, 50, 60, 70, 80],
#     "Infill Pattern": ["Grid", "Grid", "Honeycomb", "Grid", "Honeycomb", "Honeycomb", "Grid", "Grid", "Honeycomb", "Grid"],
#     "Impact Resistance": [2.1, 2.4, 2.8, 2.2, 2.5, 2.9, 3.1, 3.3, 3.7, 3.8]
# }

# # Load data into a DataFrame
# df = pd.DataFrame(data)

df = pd.read_excel("updated_doe.xlsx") 


# Define input features (X) and target variable (y)
X = df[["Print Speed", "Layer Thickness", "Infill Density", "Infill Pattern"]]
y = df["Impact Strength"]

# Split data into training and testing sets (80-20 split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Preprocessing: Scale numerical features and one-hot encode categorical features
numerical_features = ["Print Speed", "Layer Thickness", "Infill Density"]
categorical_features = ["Infill Pattern"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(), categorical_features)
    ]
)

# Enhanced Model: Using Ridge Regression (Linear model with regularization)
ridge_model = Ridge()

# Create a pipeline with preprocessing and the Ridge Regression model
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", ridge_model)
])

# Hyperparameter Tuning with GridSearchCV
param_grid = {
    "regressor__alpha": [0.1, 1, 10, 100]  # Regularization strength
}
grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring="r2")
grid_search.fit(X_train, y_train)

# Get the best model
best_model = grid_search.best_estimator_
best_alpha = grid_search.best_params_["regressor__alpha"]
print(f"Best Ridge Alpha: {best_alpha}")

# Evaluate the model on the test set
y_pred = best_model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation on Test Set:")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R² Score: {r2:.2f}")

##############################################################################

# # Cross-validation Score
# cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring="r2")
# print(f"Cross-Validation R² Scores: {cv_scores}")
# print(f"Mean Cross-Validation R² Score: {np.mean(cv_scores):.2f}")

# # Feature Importance Analysis
# # (For Ridge, the coefficients can be used for interpretability)
# ridge_coefficients = best_model.named_steps["regressor"].coef_
# feature_names = numerical_features + list(best_model.named_steps["preprocessor"].transformers_[1][1].get_feature_names_out())
# feature_importance = pd.DataFrame({
#     "Feature": feature_names,
#     "Coefficient": ridge_coefficients
# }).sort_values(by="Coefficient", ascending=False)

# print("\nFeature Importance:")
# print(feature_importance)

##############################################################################

# Predict for a new data point (example)
new_data = pd.DataFrame({
    "Print Speed": [400],
    "Layer Thickness": [0.2],
    "Infill Density": [100],
    "Infill Pattern": ["TRI HEXAGONAL"]
})
predicted_impact = best_model.predict(new_data)
print(f"\nPredicted Impact Resistance for new data: {predicted_impact[0]:.2f}")
