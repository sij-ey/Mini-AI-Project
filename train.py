import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import train_test_split

# 1. Load Data
df = pd.read_csv('nairobi_houses.csv')
X = df[['Size_sqm', 'Bedrooms', 'Bathrooms', 'Gated_Community']]
y = np.log1p(df['Price']) # Predict Log Price for better accuracy

# 2. Train-Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. XGBoost with "New Features" (Hyperparameters)
model = XGBRegressor(
    n_estimators=1000,     # Number of trees (boosting rounds)
    learning_rate=0.05,    # Step size shrinkage to prevent overfitting
    max_depth=6,           # Depth of trees to capture complex patterns
    subsample=0.8,         # Uses 80% of data per tree to add randomness
    early_stopping_rounds=50 # Stops training if error stops improving
)

model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

# 4. Evaluation
predictions = model.predict(X_test)
# Convert back from Log to KSh
y_test_ksh = np.expm1(y_test)
pred_ksh = np.expm1(predictions)

print(f"R-Squared Score: {r2_score(y_test_ksh, pred_ksh):.4f}")
print(f"Mean Absolute Error: KSh {mean_absolute_error(y_test_ksh, pred_ksh):,.0f}")

# 5. Residual Plot Visualization
plt.figure(figsize=(10, 5))
residuals = y_test_ksh - pred_ksh
sns.scatterplot(x=pred_ksh, y=residuals, color='purple', alpha=0.5)
plt.axhline(0, color='red', linestyle='--')
plt.title("Residual Plot: Accuracy Check")
plt.xlabel("Predicted Price (KSh)")
plt.ylabel("Error (Residuals)")
plt.show()