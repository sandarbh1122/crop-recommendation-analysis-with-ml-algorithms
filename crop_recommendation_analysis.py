# Crop Recommendation Analysis
# This script contains the machine learning analysis from the Jupyter notebook

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Load the dataset
print("Loading dataset...")
df = pd.read_csv(r'c:\Users\Sandarbh Tjwari\Downloads\Crop_recommendation.csv')

# Map crop labels to numbers
df['label'] = df['label'].map({ 
    'rice':0,'maize':1,'chickpea':2,'kidneybeans':3,
    'pigeonpeas':4,'mothbeans':5,'mungbean':6,
    'blackgram':7,'lentil':8,'pomegranate':9,
    'banana':10,'mango':11,'grapes':12,'watermelon':13,
    'muskmelon':14,'apple':15,'orange':16,'papaya':17,
    'coconut':18,'cotton':19,'jute':20,'coffee':21 
})

print("Dataset shape:", df.shape)
print("\nFirst few rows:")
print(df.head())

# Split the data
print("\nSplitting data into training and testing sets...")
X_train, X_test, Y_train, Y_test = train_test_split(
    df[['N','P','K','temperature','humidity','ph','rainfall']],
    df['label'], 
    random_state=42
)

print("Training set size:", X_train.shape)
print("Testing set size:", X_test.shape)

# K-Nearest Neighbors Analysis
print("\n" + "="*50)
print("K-Nearest Neighbors Analysis")
print("="*50)

accuracy = []
for i in range(1, 51):
    model = KNeighborsClassifier(n_neighbors=i)
    model.fit(X_train, Y_train)
    Y_pred = model.predict(X_test)
    accuracy.append(r2_score(Y_pred, Y_test) * 100)

plt.figure(figsize=(10, 6))
plt.plot(list(range(1, 51)), accuracy)
plt.title('K-Nearest Neighbors: Accuracy vs Number of Neighbors')
plt.xlabel('Number of Neighbors')
plt.ylabel('R² Score (%)')
plt.grid(True)
plt.show()

max_knn_accuracy = max(accuracy)
best_k = accuracy.index(max_knn_accuracy) + 1
print(f"Best number of neighbors: {best_k}")
print(f"Maximum accuracy: {max_knn_accuracy:.2f}%")

# Decision Tree Analysis
print("\n" + "="*50)
print("Decision Tree Analysis")
print("="*50)

accuracy = []
for i in range(1, 51):
    model = DecisionTreeClassifier(max_depth=i, random_state=42)
    model.fit(X_train, Y_train)
    Y_pred = model.predict(X_test)
    accuracy.append(r2_score(Y_pred, Y_test) * 100)

plt.figure(figsize=(10, 6))
plt.plot(list(range(1, 51)), accuracy)
plt.title('Decision Tree: Accuracy vs Max Depth')
plt.xlabel('Max Depth')
plt.ylabel('R² Score (%)')
plt.grid(True)
plt.show()

max_dt_accuracy = max(accuracy)
best_depth = accuracy.index(max_dt_accuracy) + 1
print(f"Best max depth: {best_depth}")
print(f"Maximum accuracy: {max_dt_accuracy:.2f}%")

# Random Forest Analysis
print("\n" + "="*50)
print("Random Forest Analysis")
print("="*50)

accuracy = []
training_accuracy = []
testing_accuracy = []

for i in range(1, 51):
    model = RandomForestClassifier(max_depth=i, random_state=42)
    model.fit(X_train, Y_train)
    Y_pred = model.predict(X_test)
    accuracy.append(r2_score(Y_test, Y_pred) * 100)
    training_accuracy.append(model.score(X_train, Y_train) * 100)
    testing_accuracy.append(model.score(X_test, Y_test) * 100)

plt.figure(figsize=(10, 6))
plt.plot(list(range(1, 51)), accuracy, label='R² Score')
plt.plot(list(range(1, 51)), training_accuracy, label='Training Accuracy')
plt.plot(list(range(1, 51)), testing_accuracy, label='Testing Accuracy')
plt.title('Random Forest: Accuracy vs Max Depth')
plt.xlabel('Max Depth')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(True)
plt.show()

i = accuracy.index(max(accuracy))
print(f"Best max depth: {i+1}")
print(f"R² Score: {accuracy[i]:.2f}%")
print(f"Training Accuracy: {training_accuracy[i]:.2f}%")
print(f"Testing Accuracy: {testing_accuracy[i]:.2f}%")

# Summary
print("\n" + "="*50)
print("SUMMARY")
print("="*50)
print(f"K-Nearest Neighbors: {max_knn_accuracy:.2f}% (k={best_k})")
print(f"Decision Tree: {max_dt_accuracy:.2f}% (depth={best_depth})")
print(f"Random Forest: {accuracy[i]:.2f}% (depth={i+1})")

print("\nAnalysis complete!")
