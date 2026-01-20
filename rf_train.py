import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("HR-Employee-Attrition.csv")
print(f"\nDataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# Remove columns with single unique value
for col in df.columns:
    if df[col].nunique() == 1:
        print(f"Dropping: {col}")
        df = df.drop(col, axis=1)

# Encode target variable
df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})

# Features and target
X = df.drop('Attrition', axis=1)
y = df['Attrition']

# Identify feature types
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

# Feature engineering
if 'TotalWorkingYears' in X.columns and 'YearsAtCompany' in X.columns:
    X['ExperienceBeforeJoining'] = X['TotalWorkingYears'] - X['YearsAtCompany']
    numeric_features.append('ExperienceBeforeJoining')
    
if 'MonthlyIncome' in X.columns and 'YearsAtCompany' in X.columns:
    X['IncomePerYear'] = X['MonthlyIncome'] / (X['YearsAtCompany'] + 1)
    numeric_features.append('IncomePerYear')

if 'Age' in X.columns:
    X['AgeGroup'] = pd.cut(X['Age'], bins=[0, 30, 40, 50, 100], 
                           labels=['Young', 'Mid', 'Senior', 'Veteran'])
    categorical_features.append('AgeGroup')

# Preprocessing pipelines
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create pipeline with Random Forest
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42, n_jobs=-1))
])

# Hyperparameter tuning
param_grid = {
    'classifier__n_estimators': [100, 200, 300],
    'classifier__max_depth': [10, 20, 30, None],
    'classifier__min_samples_split': [2, 5, 10],
    'classifier__min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(
    rf_pipeline, param_grid, cv=5, 
    scoring='accuracy', n_jobs=-1, verbose=1
)

grid_search.fit(X_train, y_train)

print(f"\nBest Parameters: {grid_search.best_params_}")
print(f"Best CV Accuracy: {grid_search.best_score_:.4f}")

# Get best model
best_model = grid_search.best_estimator_

# Evaluate on test set
y_pred = best_model.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)

print(f"\nTest Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Stayed', 'Left']))

# Save the best model
joblib.dump(best_model, 'best_attrition_model.pkl')
print("\nModel saved as: best_attrition_model.pkl")
