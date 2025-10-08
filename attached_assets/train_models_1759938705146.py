import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score

# ================================
# SETUP
# ================================
os.makedirs("models", exist_ok=True)

# ================================
# 1. TRAIN CROP RECOMMENDATION MODEL
# ================================
print("🔄 Training Crop Recommendation Model...")

train_df = pd.read_csv("data/Train Dataset.csv")
test_df = pd.read_csv("data/Test Dataset.csv")

train_df.columns = train_df.columns.str.strip().str.lower()
test_df.columns = test_df.columns.str.strip().str.lower()

print("📌 Train columns:", list(train_df.columns))

target_col = None
for col in ['label', 'crop', 'crops', 'target']:
    if col in train_df.columns:
        target_col = col
        break

if not target_col:
    raise ValueError("❌ Could not find target column (expected one of: label, crop, crops, target)")

print(f"✅ Using target column: {target_col}")

expected_features = ['n', 'p', 'k', 'temperature', 'ph', 'rainfall']
available_features = [col for col in expected_features if col in train_df.columns]

if not available_features:
    raise ValueError("❌ No valid features found in Train Dataset!")

print("✅ Using features:", available_features)

X_train = train_df[available_features]
y_train = train_df[target_col]

X_test = test_df[available_features]
y_test = test_df[target_col]

crop_model = RandomForestClassifier(n_estimators=200, random_state=42)
crop_model.fit(X_train, y_train)

y_pred = crop_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"📊 Crop Recommendation Accuracy: {acc:.2f}")

pickle.dump(crop_model, open("models/crop_model.pkl", "wb"))
print("✅ Crop recommendation model saved to models/crop_model.pkl")

# ================================
# 2. TRAIN YIELD ESTIMATION MODEL
# ================================
print("\n🔄 Training Yield Estimation Model...")

yield_df = pd.read_csv("data/crop_yield.csv")

yield_df.columns = yield_df.columns.str.strip().str.lower()

# Drop irrelevant text columns
for col in ['country', 'domain', 'element', 'unit']:
    if col in yield_df.columns:
        yield_df.drop(columns=[col], inplace=True)

# Merge cleanup
if 'item_x' in yield_df.columns:
    yield_df.rename(columns={'item_x': 'item'}, inplace=True)
if 'item_y' in yield_df.columns:
    yield_df.drop(columns=['item_y'], inplace=True)

if "yield" not in yield_df.columns:
    raise ValueError("❌ 'yield' column not found in crop_yield.csv")

# Identify categorical and numeric columns
categorical_cols = yield_df.select_dtypes(include=['object']).columns.tolist()
numeric_cols = yield_df.select_dtypes(include=['int64', 'float64']).columns.tolist()

print("📋 Numeric columns:", numeric_cols)
print("📋 Categorical columns:", categorical_cols)

# One-hot encode categoricals
if categorical_cols:
    yield_df = pd.get_dummies(yield_df, columns=categorical_cols, drop_first=True)

# Split features & target
X = yield_df.drop('yield', axis=1)
y = yield_df['yield']

# Replace NaNs with mean (only numeric)
X = X.fillna(X.mean())

# 🔍 DEBUG 1: Check constant columns
constant_cols = [c for c in X.columns if X[c].nunique() == 1]
if constant_cols:
    print(f"⚠️ Constant columns found (dropping): {constant_cols}")
    X.drop(columns=constant_cols, inplace=True)

# 🔍 DEBUG 2: Correlation check
if len(X.columns) > 1:
    corr = pd.concat([X, y], axis=1).corr()['yield'].sort_values(ascending=False)
    print("\n📊 Correlation with target:")
    print(corr.head(10))
else:
    print("⚠️ Only one feature left after preprocessing!")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train regressor
yield_model = RandomForestRegressor(
    n_estimators=400,
    max_depth=14,
    random_state=42,
    min_samples_split=2,
    min_samples_leaf=1
)
yield_model.fit(X_train, y_train)

# Evaluate
y_pred = yield_model.predict(X_test)
score = r2_score(y_test, y_pred)
print(f"📊 Yield Estimation R² Score: {score:.3f}")

# 🔍 DEBUG 3: Check prediction variance
print("\n🔍 Sample predictions variance check:")
sample_preds = yield_model.predict(X_test[:10])
print("Predictions:", sample_preds)
print("Mean:", sample_preds.mean(), "Std Dev:", sample_preds.std())

# Save model
pickle.dump(yield_model, open("models/yield_model.pkl", "wb"))
print("✅ Yield estimation model saved to models/yield_model.pkl")
