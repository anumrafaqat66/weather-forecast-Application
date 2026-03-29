import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib

# Load dataset
data = pd.read_csv("islamabad_weather_dataset.csv")

# Features and target
X = data[['temperature', 'humidity', 'pressure', 'wind_speed']]
y = data['next_day_temp']

# Train the model using Random Forest
model = RandomForestRegressor(
    n_estimators=100,   # number of trees
    max_depth=5,        # maximum depth of each tree (tune for best performance)
    random_state=42
)
model.fit(X, y)

# Save model
joblib.dump(model, "weather_model.pkl")
print("✅ Random Forest model trained and saved as weather_model.pkl")
