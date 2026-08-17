import pandas as pd
df = pd.read_csv("./data/customer_churn_1M.csv")
print(df.shape)
print(df.isnull().sum())
print(df.duplicated().sum())
print(df["churn"].value_counts())
print(df["churn"].value_counts(normalize=True) * 100)
print(df.describe())
print(df.select_dtypes(include="object").columns)
categorical_columns = df.select_dtypes(include="str").columns
for column in categorical_columns:
    print(f"\n{column}:")
    print(df[column].value_counts())
categorical_features = [
    "gender",
    "education",
    "marital_status",
    "contract",
    "payment_method",
    "paperless_billing"
]
for feature in categorical_features:
    print(f"\nChurn rate by {feature}:")
    print(
        df.groupby(feature)["churn"].mean().sort_values(ascending=False) * 100
    )
numerical_features = [
    "age",
    "annual_income",
    "dependents",
    "tenure",
    "monthlycharges",
    "totalcharges",
    "num_services",
    "customer_satisfaction",
    "num_complaints",
    "num_service_calls",
    "late_payments",
    "avg_monthly_gb",
    "days_since_last_interaction",
    "credit_score"
]

for feature in numerical_features:
    print(f"\nChurn rate by {feature}:")
    print(
        df.groupby(feature)["churn"]
        .mean()
        .sort_index()
        .head(30) * 100
    )
billing_features = [
    "payment_method",
    "paperless_billing",
    "late_payments"
]
for feature in billing_features:
    print(f"\nChurn rate by {feature}:")
    print(
        df.groupby(feature)["churn"].mean().sort_values(ascending=False) * 100
    )

# AGE
df["age_group"] = pd.cut(
    df["age"],
    bins=[17, 25, 35, 45, 55, 65, 100],
    labels=["18-25", "26-35", "36-45", "46-55", "56-65", "66+"]
)

print("\nChurn rate by age group:")
print(df.groupby("age_group", observed=True)["churn"].mean() * 100)


# ANNUAL INCOME
df["income_group"] = pd.cut(
    df["annual_income"],
    bins=[0, 30000, 50000, 75000, 100000, 150000, 250000],
    labels=[
        "Below 30K",
        "30K-50K",
        "50K-75K",
        "75K-100K",
        "100K-150K",
        "150K+"
    ]
)

print("\nChurn rate by income group:")
print(df.groupby("income_group", observed=True)["churn"].mean() * 100)


# MONTHLY CHARGES
df["monthly_charge_group"] = pd.cut(
    df["monthlycharges"],
    bins=[0, 30, 50, 70, 90, 120, 200],
    labels=[
        "Below 30",
        "30-50",
        "50-70",
        "70-90",
        "90-120",
        "120+"
    ]
)

print("\nChurn rate by monthly charges:")
print(
    df.groupby("monthly_charge_group", observed=True)["churn"].mean() * 100
)


# CREDIT SCORE
df["credit_score_group"] = pd.cut(
    df["credit_score"],
    bins=[299, 500, 600, 700, 800, 850],
    labels=[
        "300-500",
        "501-600",
        "601-700",
        "701-800",
        "801-850"
    ]
)

print("\nChurn rate by credit score:")
print(
    df.groupby("credit_score_group", observed=True)["churn"].mean() * 100
)


# AVG MONTHLY GB
df["gb_group"] = pd.qcut(
    df["avg_monthly_gb"],
    q=5,
    duplicates="drop"
)

print("\nChurn rate by average monthly GB:")
print(
    df.groupby("gb_group", observed=True)["churn"].mean() * 100
)

print("\nSignup date range:")
print("Minimum:", df["signup_date"].min())
print("Maximum:", df["signup_date"].max())