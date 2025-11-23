import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

class LogisticRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []
        
    def sigmoid(self, z):
        """Fungsi sigmoid"""
        return 1 / (1 + np.exp(-z))
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        for i in range(self.n_iterations):
            linear_pred = np.dot(X, self.weights) + self.bias
            predictions = self.sigmoid(linear_pred)
            
            dw = (1/n_samples) * np.dot(X.T, (predictions - y))
            db = (1/n_samples) * np.sum(predictions - y)
            
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            loss = -np.mean(y * np.log(predictions + 1e-15) + 
                           (1 - y) * np.log(1 - predictions + 1e-15))
            self.loss_history.append(loss)
            
            if i % 100 == 0:
                print(f"Iteration {i}, Loss: {loss:.4f}")
    
    def predict_proba(self, X):
        linear_pred = np.dot(X, self.weights) + self.bias
        return self.sigmoid(linear_pred)
    
    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)


# Load datasets
train_df = pd.read_csv('training_dataset.csv')
score_df = pd.read_csv('scoring_dataset.csv')

print(f"Training data shape: {train_df.shape}")
print(f"Scoring data shape: {score_df.shape}")

# Preprocessing
print("\nPreprocessing data...")

train_df['2nd_Heart_Attack'] = train_df['2nd_Heart_Attack'].map({'Yes': 1, 'No': 0})

X_train = train_df.drop('2nd_Heart_Attack', axis=1)
y_train = train_df['2nd_Heart_Attack'].values

feature_columns = X_train.columns

# Normalisasi data (standarisasi)
X_train_mean = X_train.mean()
X_train_std = X_train.std()

X_train_normalized = (X_train - X_train_mean) / X_train_std
X_train_normalized = X_train_normalized.values

X_score = score_df[feature_columns]
X_score_normalized = (X_score - X_train_mean) / X_train_std
X_score_normalized = X_score_normalized.values

# Training model
print("\nTraining Logistic Regression model...")
model = LogisticRegression(learning_rate=0.1, n_iterations=1000)
model.fit(X_train_normalized, y_train)

train_predictions = model.predict(X_train_normalized)
train_probabilities = model.predict_proba(X_train_normalized)
train_accuracy = np.mean(train_predictions == y_train)
print(f"\nTraining Accuracy: {train_accuracy:.4f}")

score_probabilities = model.predict_proba(X_score_normalized)
score_predictions = model.predict(X_score_normalized)

score_predictions_label = ['Yes' if pred == 1 else 'No' for pred in score_predictions]

result_df = score_df.copy()
result_df['2nd_Heart_Attack'] = score_predictions_label

# Simpan hasil ke CSV
output_filename = 'prediction_results.csv'
result_df.to_csv(output_filename, index=False)
print(f"\nPredictions saved to '{output_filename}'")

# Tampilkan ringkasan hasil
print("\n=== Prediction Summary ===")
print(f"Total predictions: {len(score_predictions_label)}")
print(f"Predicted 'Yes': {score_predictions_label.count('Yes')}")
print(f"Predicted 'No': {score_predictions_label.count('No')}")

# ===== VISUALISASI =====
print("\n\nGenerating visualizations...")
plt.style.use('seaborn-v0_8-darkgrid')

# Loss Curve
plt.figure(figsize=(7, 5))
plt.plot(model.loss_history, linewidth=2, color='#2E86AB')
plt.xlabel('Iteration', fontsize=10)
plt.ylabel('Loss (Binary Cross-Entropy)', fontsize=10)
plt.title('Training Loss Curve', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.show()

# Confusion Matrix
plt.figure(figsize=(7, 5))
cm = confusion_matrix(y_train, train_predictions)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['No', 'Yes'],
            yticklabels=['No', 'Yes'])
plt.ylabel('Actual', fontsize=10)
plt.xlabel('Predicted', fontsize=10)
plt.title('Confusion Matrix', fontsize=12, fontweight='bold')
plt.show()