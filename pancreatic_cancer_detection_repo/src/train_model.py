import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# NOTE: Replace with actual dataset path
DATA_PATH = "data/pancreatic_dataset.csv"

def main():
    print("Load dataset...")
    df = pd.read_csv(DATA_PATH)

    # Example preprocessing
    for col in df.select_dtypes(include="object").columns:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    X = df.drop("Survival_Status", axis=1)
    y = df["Survival_Status"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    rf = RandomForestClassifier(random_state=42)
    lr = LogisticRegression(max_iter=1000)

    rf.fit(X_train, y_train)
    lr.fit(X_train, y_train)

    rf_pred = rf.predict(X_test)
    lr_pred = lr.predict(X_test)

    print("Random Forest Accuracy:", accuracy_score(y_test, rf_pred))
    print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_pred))

    print("\nConfusion Matrix (RF):")
    print(confusion_matrix(y_test, rf_pred))

    print("\nClassification Report (RF):")
    print(classification_report(y_test, rf_pred))

if __name__ == "__main__":
    main()
