# ============================================================
# CUSTOMER CHURN PREDICTION - XGBOOST
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 60)
print("LOADING DATA")
print("=" * 60)

df = pd.read_csv("data/customer_churn_1M.csv")

print("Dataset shape:", df.shape)


# ============================================================
# 2. CHURN / NOT CHURN DISTRIBUTION
# ============================================================

print("\n" + "=" * 60)
print("CHURN CLASS DISTRIBUTION")
print("=" * 60)

total_customers = len(df)

class_counts = df["churn"].value_counts().sort_index()

not_churn_count = class_counts.get(0, 0)
churn_count = class_counts.get(1, 0)

not_churn_percentage = (
    not_churn_count / total_customers
) * 100

churn_percentage = (
    churn_count / total_customers
) * 100

print(f"Total Customers:      {total_customers:,}")
print()

print(
    f"Not Churn (0):        "
    f"{not_churn_count:,}"
)

print(
    f"Churn (1):            "
    f"{churn_count:,}"
)

print()

print(
    f"Not Churn Percentage: "
    f"{not_churn_percentage:.2f}%"
)

print(
    f"Churn Percentage:     "
    f"{churn_percentage:.2f}%"
)


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

print("\n" + "=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)


# Convert signup date
df["signup_date"] = pd.to_datetime(
    df["signup_date"],
    errors="coerce"
)


# Date-based features
df["signup_year"] = df["signup_date"].dt.year
df["signup_month"] = df["signup_date"].dt.month


# Issue-related features
df["total_issues"] = (
    df["num_complaints"].fillna(0)
    +
    df["num_service_calls"].fillna(0)
)


# Complaint + service call rate
df["issues_per_tenure"] = (
    df["total_issues"]
    /
    (df["tenure"] + 1)
)


# Late payment rate
df["late_payment_rate"] = (
    df["late_payments"]
    /
    (df["tenure"] + 1)
)


# Services per tenure
df["services_per_tenure"] = (
    df["num_services"]
    /
    (df["tenure"] + 1)
)


# Charges per tenure
df["charges_per_tenure"] = (
    df["totalcharges"]
    /
    (df["tenure"] + 1)
)


# Complaint rate
df["complaint_rate"] = (
    df["num_complaints"].fillna(0)
    /
    (df["tenure"] + 1)
)


# Protected service bundle
df["protected_bundle"] = (
    df["has_online_security"].astype(int)
    +
    df["has_online_backup"].astype(int)
    +
    df["has_device_protection"].astype(int)
    +
    df["has_tech_support"].astype(int)
)


print(
    "Shape after feature engineering:",
    df.shape
)


# ============================================================
# 4. SEPARATE X AND y
# ============================================================

X = df.drop(columns=["churn"])
y = df["churn"].astype(int)

print("\nX shape:", X.shape)
print("y shape:", y.shape)


# ============================================================
# 5. REMOVE CUSTOMER ID
# ============================================================
#
# customer_id is an identifier.
# It should not be used as an ML feature.
#

if "customer_id" in X.columns:
    X = X.drop(columns=["customer_id"])


# ============================================================
# 6. REMOVE RAW DATE COLUMN
# ============================================================
#
# signup_date has already been converted into:
# signup_year
# signup_month
#
# Therefore the original string date is removed.
#

if "signup_date" in X.columns:
    X = X.drop(columns=["signup_date"])


# ============================================================
# 7. FIND CATEGORICAL COLUMNS
# ============================================================

categorical_columns = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=["int64", "int32", "float64", "float32", "bool"]
).columns.tolist()


print("\n" + "=" * 60)
print("FEATURE TYPES")
print("=" * 60)

print("\nCategorical columns:")
print(categorical_columns)

print("\nNumber of categorical columns:")
print(len(categorical_columns))

print("\nNumber of numerical columns:")
print(len(numerical_columns))


# ============================================================
# 8. HANDLE MISSING VALUES
# ============================================================

# Numerical columns
for column in numerical_columns:

    if X[column].isna().any():

        X[column] = X[column].fillna(
            X[column].median()
        )


# Categorical columns
for column in categorical_columns:

    if X[column].isna().any():

        X[column] = X[column].fillna(
            "Unknown"
        )


# ============================================================
# 9. ONE-HOT ENCODING
# ============================================================

print("\n" + "=" * 60)
print("ONE-HOT ENCODING")
print("=" * 60)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_columns
        )
    ],
    remainder="passthrough"
)


X_encoded = preprocessor.fit_transform(X)


# Get encoded feature names
feature_names = (
    preprocessor
    .get_feature_names_out()
)


# Convert to DataFrame
X_encoded = pd.DataFrame(
    X_encoded,
    columns=feature_names,
    index=X.index
)


# Make sure all data is numeric
X_encoded = X_encoded.astype(np.float32)


print(
    "X shape after encoding:",
    X_encoded.shape
)


# ============================================================
# 10. TRAIN / TEST SPLIT
# ============================================================

print("\n" + "=" * 60)
print("TRAIN / TEST SPLIT")
print("=" * 60)


X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print(
    f"Training samples: "
    f"{len(X_train):,}"
)

print(
    f"Testing samples:  "
    f"{len(X_test):,}"
)

print()

print(
    f"Training percentage: "
    f"{len(X_train) / len(X_encoded) * 100:.0f}%"
)

print(
    f"Testing percentage:  "
    f"{len(X_test) / len(X_encoded) * 100:.0f}%"
)


# ============================================================
# 11. TRAINING CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 60)
print("TRAINING CLASS DISTRIBUTION")
print("=" * 60)


train_not_churn = (y_train == 0).sum()
train_churn = (y_train == 1).sum()

print(
    f"Not Churn: "
    f"{train_not_churn:,} "
    f"({train_not_churn / len(y_train) * 100:.2f}%)"
)

print(
    f"Churn:     "
    f"{train_churn:,} "
    f"({train_churn / len(y_train) * 100:.2f}%)"
)


# ============================================================
# 12. TESTING CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 60)
print("TESTING CLASS DISTRIBUTION")
print("=" * 60)


test_not_churn = (y_test == 0).sum()
test_churn = (y_test == 1).sum()

print(
    f"Not Churn: "
    f"{test_not_churn:,} "
    f"({test_not_churn / len(y_test) * 100:.2f}%)"
)

print(
    f"Churn:     "
    f"{test_churn:,} "
    f"({test_churn / len(y_test) * 100:.2f}%)"
)


# ============================================================
# 13. SCALE POS WEIGHT
# ============================================================

print("\n" + "=" * 60)
print("CLASS WEIGHT")
print("=" * 60)


scale_pos_weight = (
    (y_train == 0).sum()
    /
    (y_train == 1).sum()
)


print(
    "Scale Pos Weight:",
    scale_pos_weight
)


# ============================================================
# 14. TRAIN XGBOOST
# ============================================================

print("\n" + "=" * 60)
print("TRAINING XGBOOST")
print("=" * 60)


xgb = XGBClassifier(

    n_estimators=300,

    max_depth=6,

    learning_rate=0.05,

    subsample=0.8,

    colsample_bytree=0.8,

    objective="binary:logistic",

    eval_metric="auc",

    scale_pos_weight=scale_pos_weight,

    random_state=42,

    n_jobs=-1
)


xgb.fit(
    X_train,
    y_train
)


print("\nTraining completed.")


# ============================================================
# 15. TEST PREDICTION
# ============================================================

print("\n" + "=" * 60)
print("TEST PREDICTION")
print("=" * 60)


y_probability = xgb.predict_proba(
    X_test
)[:, 1]


# Default threshold
threshold = 0.50

y_pred = (
    y_probability >= threshold
).astype(int)


# ============================================================
# 16. MODEL METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

pr_auc = average_precision_score(
    y_test,
    y_probability
)

brier = brier_score_loss(
    y_test,
    y_probability
)


# ============================================================
# 17. FINAL RESULTS
# ============================================================

print("\n" + "=" * 60)
print("FINAL XGBOOST RESULTS")
print("=" * 60)

print(
    f"Model: XGBoost"
)

print(
    f"Threshold: {threshold:.2f}"
)

print(
    f"Accuracy:  {accuracy:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall:    {recall:.4f}"
)

print(
    f"F1:        {f1:.4f}"
)

print(
    f"ROC-AUC:   {roc_auc:.4f}"
)

print(
    f"PR-AUC:    {pr_auc:.4f}"
)

print(
    f"Brier:     {brier:.4f}"
)


# ============================================================
# 18. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        y_pred,
        digits=4
    )
)


# ============================================================
# 19. CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

cm = confusion_matrix(
    y_test,
    y_pred
)

print(cm)


# ============================================================
# 20. CONFUSION MATRIX MEANING
# ============================================================

tn, fp, fn, tp = cm.ravel()

print("\nTrue Negative :", tn)
print("False Positive:", fp)
print("False Negative:", fn)
print("True Positive :", tp)


# ============================================================
# 21. TOP 20 FEATURES
# ============================================================

print("\n" + "=" * 60)
print("TOP 20 FEATURES")
print("=" * 60)


feature_importance = pd.Series(
    xgb.feature_importances_,
    index=X_encoded.columns
)

feature_importance = (
    feature_importance
    .sort_values(ascending=False)
)


print(
    feature_importance.head(20)
)


# ============================================================
# 22. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("MODEL SUMMARY")
print("=" * 60)

print(
    f"Total customers:     {len(df):,}"
)

print(
    f"Not churn:           "
    f"{not_churn_count:,} "
    f"({not_churn_percentage:.2f}%)"
)

print(
    f"Churn:               "
    f"{churn_count:,} "
    f"({churn_percentage:.2f}%)"
)

print()

print(
    f"Training samples:    "
    f"{len(X_train):,}"
)

print(
    f"Test samples:       "
    f"{len(X_test):,}"
)

print(
    f"Final features:      "
    f"{X_train.shape[1]}"
)

print(
    f"Scale pos weight:    "
    f"{scale_pos_weight:.4f}"
)

print(
    f"Threshold:           "
    f"{threshold:.2f}"
)

print(
    f"Test Accuracy:       "
    f"{accuracy:.4f}"
)

print(
    f"Test Precision:      "
    f"{precision:.4f}"
)

print(
    f"Test Recall:         "
    f"{recall:.4f}"
)

print(
    f"Test F1:             "
    f"{f1:.4f}"
)

print(
    f"Test ROC-AUC:        "
    f"{roc_auc:.4f}"
)

print(
    f"Test PR-AUC:         "
    f"{pr_auc:.4f}"
)

print(
    f"Test Brier:          "
    f"{brier:.4f}"
)

print("=" * 60)

