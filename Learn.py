import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns
import os

print(os.getcwd())

data = pd.read_csv(r"c:\Users\Carter\API\tested.csv")
data.info()
print(data.isnull().sum())

def fill_missing_ages(df):
    # Fill missing ages using mean grouped by passenger class
    df = df.copy()
    age_fill_map = {}
    for pclass in df['Pclass'].unique():
        if pclass not in age_fill_map:
            age_fill_map[pclass] = df[df['Pclass'] == pclass]['Age'].mean()
    df["Age"] = df.apply(lambda row: age_fill_map[row['Pclass']] if pd.isnull(row['Age']) else row['Age'], axis=1)
    return df

def preprocess_data(df):
    # Clean and transform features for model training
    df = df.copy()
    
    # Remove non-predictive columns
    df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], inplace=True)
    
    # Encode categorical variables
    df["Embarked"].fillna("S", inplace=True)
    df["Embarked"] = df["Embarked"].map({'S': 0, 'C': 1, 'Q': 2})
    
    df["Sex"] = df["Sex"].map({'male': 1, "female": 0})
    
    df['Fare'].fillna(df['Fare'].median(), inplace=True)
    
    df['family_size'] = df['SibSp'] + df['Parch']
    df["IsAlone"] = np.where(df['family_size'] == 0, 1, 0)
    
    df["FareBin"] = pd.qcut(df['Fare'], q=4, labels=False, duplicates='drop')
    df["AgeBin"] = pd.cut(df['Age'], bins=[0, 12, 20, 40, 60, np.inf], labels=False)
    
    # Drop original features, keep engineered ones
    df.drop(columns=['Fare', 'Age', 'SibSp', 'Parch', 'family_size'], inplace=True)
    
    return df

data = fill_missing_ages(data)
data = preprocess_data(data)

print("Missing values after preprocessing:")
print(data.isnull().sum())
data = data.fillna(data.median())

#see how much is test/train data
X = data.drop(columns=['Survived'])
y = data['Survived']

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = MinMaxScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

def tune_model(x_train, y_train):
    # Grid search
    param_grid = {
        "n_neighbors": [3, 5, 7, 9],
        "metric": ["euclidean", "manhattan", "minkowski"],
        "weights": ["uniform", "distance"]
    }
    model = KNeighborsClassifier()
    grid_search = GridSearchCV(model, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(x_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_

best_model = tune_model(x_train_scaled, y_train)

def evaluate_model(model, x_test, y_test):
    # Generate predictions
    prediction = model.predict(x_test)
    accuracy = accuracy_score(y_test, prediction)
    matrix = confusion_matrix(y_test, prediction)
    return accuracy, matrix, prediction

accuracy, matrix, predictions = evaluate_model(best_model, x_test_scaled, y_test)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("Confusion Matrix:")
print(matrix)

# Visualize model
plt.figure(figsize=(8, 6))
sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Did not survive', 'Survived'],
            yticklabels=['Did not survive', 'Survived'])
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.show()