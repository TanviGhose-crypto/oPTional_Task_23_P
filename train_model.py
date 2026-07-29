import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# Load Dataset
data = pd.read_csv("Laptop_Task_New.csv")

# Encode Categorical Columns
le_brand = LabelEncoder()
le_processor = LabelEncoder()

data["Brand"] = le_brand.fit_transform(data["Brand"])
data["Processor"] = le_processor.fit_transform(data["Processor"])

# Save Encoders
joblib.dump(le_brand, "brand_encoder.pkl")
joblib.dump(le_processor, "processor_encoder.pkl")

# -----------------------------
# Features
# -----------------------------
X = data[[
    "Brand",
    "Processor",
    "RAM",
    "Storage",
    "ScreenSize",
    "Weight",
    "BatteryLife",
    "Warranty"
]]

# ====================================================
# Linear Regression (Laptop Price)
# ====================================================

y = data["LaptopPrice"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

linear = LinearRegression()
linear.fit(X_train, y_train)

joblib.dump(linear, "linear.pkl")

# ====================================================
# Logistic Regression (Purchased)
# ====================================================

y = data["Purchased"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

logistic = LogisticRegression(max_iter=1000)
logistic.fit(X_train, y_train)

joblib.dump(logistic, "logistic.pkl")

# ====================================================
# KNN
# ====================================================

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

joblib.dump(knn, "knn.pkl")

# ====================================================
# Naive Bayes
# ====================================================

naive = GaussianNB()
naive.fit(X_train, y_train)

joblib.dump(naive, "naive_bayes.pkl")

print("All Models Saved Successfully!")