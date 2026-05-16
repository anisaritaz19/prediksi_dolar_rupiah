import numpy as np
import pandas as pd
import pickle
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, LSTM, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

# ==================== 1. LOAD & PREPROCESS DATA ====================
print("=" * 50)
print("LOADING DAN PREPROCESSING DATA")
print("=" * 50)

# Load dataset (contoh: buat data dummy jika belum punya dataset asli)
# Ganti dengan dataset asli dari Kaggle
np.random.seed(42)
dates = pd.date_range('2010-01-01', periods=5000, freq='D')
usd_idr = 9000 + np.cumsum(np.random.randn(5000) * 10) + np.sin(np.arange(5000) * 0.01) * 500
usd_idr = np.maximum(usd_idr, 8000)

df = pd.DataFrame({
    'date': dates,
    'usd_idr': usd_idr
})

print(f"Dataset shape: {df.shape}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"USD/IDR range: {df['usd_idr'].min():.2f} - {df['usd_idr'].max():.2f}")

# Feature engineering untuk time series
df['day'] = df['date'].dt.day
df['month'] = df['date'].dt.month
df['year'] = df['date'].dt.year
df['dayofweek'] = df['date'].dt.dayofweek

# Lag features
for lag in [1, 3, 7, 14, 30]:
    df[f'lag_{lag}'] = df['usd_idr'].shift(lag)

# Rolling statistics
for window in [7, 14, 30]:
    df[f'rolling_mean_{window}'] = df['usd_idr'].rolling(window=window).mean()
    df[f'rolling_std_{window}'] = df['usd_idr'].rolling(window=window).std()

# Drop NaN values
df = df.dropna().reset_index(drop=True)
print(f"After feature engineering: {df.shape}")

# Pilih fitur untuk modeling
feature_cols = ['day', 'month', 'year', 'dayofweek', 
                'lag_1', 'lag_3', 'lag_7', 'lag_14', 'lag_30',
                'rolling_mean_7', 'rolling_mean_14', 'rolling_mean_30',
                'rolling_std_7', 'rolling_std_14', 'rolling_std_30']

X = df[feature_cols].values
y = df['usd_idr'].values

# Train-test split (time series: tidak diacak)
train_size = int(len(X) * 0.7)
val_size = int(len(X) * 0.15)

X_train = X[:train_size]
y_train = y[:train_size]
X_val = X[train_size:train_size + val_size]
y_val = y[train_size:train_size + val_size]
X_test = X[train_size + val_size:]
y_test = y[train_size + val_size:]

print(f"Train: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")

# Normalisasi
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, 'models/scaler.pkl')
print("Scaler saved to models/scaler.pkl")

# ==================== 2. LINEAR REGRESSION ====================
print("\n" + "=" * 50)
print("TRAINING LINEAR REGRESSION")
print("=" * 50)

lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

# Predictions
y_train_pred_lr = lr_model.predict(X_train_scaled)
y_val_pred_lr = lr_model.predict(X_val_scaled)
y_test_pred_lr = lr_model.predict(X_test_scaled)

# Metrics
lr_metrics = {
    'train_mae': mean_absolute_error(y_train, y_train_pred_lr),
    'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred_lr)),
    'train_r2': r2_score(y_train, y_train_pred_lr),
    'val_mae': mean_absolute_error(y_val, y_val_pred_lr),
    'val_rmse': np.sqrt(mean_squared_error(y_val, y_val_pred_lr)),
    'val_r2': r2_score(y_val, y_val_pred_lr),
    'test_mae': mean_absolute_error(y_test, y_test_pred_lr),
    'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred_lr)),
    'test_r2': r2_score(y_test, y_test_pred_lr)
}

print(f"Test MAE: {lr_metrics['test_mae']:.2f}")
print(f"Test RMSE: {lr_metrics['test_rmse']:.2f}")
print(f"Test R²: {lr_metrics['test_r2']:.4f}")

# Save model
joblib.dump(lr_model, 'models/linear_regression.pkl')
print("Linear Regression saved to models/linear_regression.pkl")

# ==================== 3. ARTIFICIAL NEURAL NETWORK (ANN) ====================
print("\n" + "=" * 50)
print("TRAINING ARTIFICIAL NEURAL NETWORK")
print("=" * 50)

ann_model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1)
])

ann_model.compile(optimizer='adam', loss='mse', metrics=['mae'])

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history_ann = ann_model.fit(
    X_train_scaled, y_train,
    validation_data=(X_val_scaled, y_val),
    epochs=100,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# Predictions
y_test_pred_ann = ann_model.predict(X_test_scaled).flatten()

ann_metrics = {
    'test_mae': mean_absolute_error(y_test, y_test_pred_ann),
    'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred_ann)),
    'test_r2': r2_score(y_test, y_test_pred_ann),
    'final_train_loss': history_ann.history['loss'][-1],
    'final_val_loss': history_ann.history['val_loss'][-1]
}

print(f"Test MAE: {ann_metrics['test_mae']:.2f}")
print(f"Test RMSE: {ann_metrics['test_rmse']:.2f}")
print(f"Test R²: {ann_metrics['test_r2']:.4f}")

# Save model
ann_model.save('models/ann_model.h5')
print("ANN model saved to models/ann_model.h5")

# ==================== 4. LSTM (RNN) ====================
print("\n" + "=" * 50)
print("TRAINING LSTM (RNN)")
print("=" * 50)

# Reshape untuk LSTM [samples, timesteps, features]
timesteps = 10
X_train_lstm = []
y_train_lstm = []

for i in range(timesteps, len(X_train_scaled)):
    X_train_lstm.append(X_train_scaled[i-timesteps:i])
    y_train_lstm.append(y_train[i])

X_val_lstm = []
y_val_lstm = []
for i in range(timesteps, len(X_val_scaled)):
    X_val_lstm.append(X_val_scaled[i-timesteps:i])
    y_val_lstm.append(y_val[i])

X_test_lstm = []
y_test_lstm = []
for i in range(timesteps, len(X_test_scaled)):
    X_test_lstm.append(X_test_scaled[i-timesteps:i])
    y_test_lstm.append(y_test[i])

X_train_lstm = np.array(X_train_lstm)
X_val_lstm = np.array(X_val_lstm)
X_test_lstm = np.array(X_test_lstm)
y_train_lstm = np.array(y_train_lstm)
y_val_lstm = np.array(y_val_lstm)
y_test_lstm = np.array(y_test_lstm)

print(f"LSTM train shape: {X_train_lstm.shape}")

lstm_model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(timesteps, X_train_scaled.shape[1])),
    Dropout(0.2),
    LSTM(32, return_sequences=False),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1)
])

lstm_model.compile(optimizer='adam', loss='mse', metrics=['mae'])

history_lstm = lstm_model.fit(
    X_train_lstm, y_train_lstm,
    validation_data=(X_val_lstm, y_val_lstm),
    epochs=100,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

y_test_pred_lstm = lstm_model.predict(X_test_lstm).flatten()

lstm_metrics = {
    'test_mae': mean_absolute_error(y_test_lstm, y_test_pred_lstm),
    'test_rmse': np.sqrt(mean_squared_error(y_test_lstm, y_test_pred_lstm)),
    'test_r2': r2_score(y_test_lstm, y_test_pred_lstm),
    'test_mape': np.mean(np.abs((y_test_lstm - y_test_pred_lstm) / y_test_lstm)) * 100
}

print(f"Test MAE: {lstm_metrics['test_mae']:.2f}")
print(f"Test RMSE: {lstm_metrics['test_rmse']:.2f}")
print(f"Test R²: {lstm_metrics['test_r2']:.4f}")
print(f"Test MAPE: {lstm_metrics['test_mape']:.2f}%")

lstm_model.save('models/lstm_model.h5')
print("LSTM model saved to models/lstm_model.h5")

# ==================== 5. K-MEANS CLUSTERING ====================
print("\n" + "=" * 50)
print("TRAINING K-MEANS CLUSTERING")
print("=" * 50)

# Untuk clustering, kita kelompokkan pola pergerakan nilai tukar
kmeans_features = np.column_stack([y, df['rolling_mean_7'][:len(y)], df['rolling_std_7'][:len(y)]])

# Elbow method untuk menentukan k optimal
inertias = []
silhouette_scores = []
k_range = range(2, 11)

for k in k_range:
    kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels_temp = kmeans_temp.fit_predict(kmeans_features)
    inertias.append(kmeans_temp.inertia_)
    if len(np.unique(labels_temp)) > 1:
        silhouette_scores.append(silhouette_score(kmeans_features, labels_temp))
    else:
        silhouette_scores.append(-1)

optimal_k = k_range[np.argmax(silhouette_scores)]

kmeans_model = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
kmeans_labels = kmeans_model.fit_predict(kmeans_features)

kmeans_metrics = {
    'optimal_k': optimal_k,
    'inertia': kmeans_model.inertia_,
    'silhouette_score': silhouette_score(kmeans_features, kmeans_labels),
    'cluster_distribution': dict(zip(*np.unique(kmeans_labels, return_counts=True)))
}

print(f"Optimal K: {optimal_k}")
print(f"Inertia: {kmeans_metrics['inertia']:.2f}")
print(f"Silhouette Score: {kmeans_metrics['silhouette_score']:.4f}")
print(f"Cluster distribution: {kmeans_metrics['cluster_distribution']}")

joblib.dump(kmeans_model, 'models/kmeans_model.pkl')
print("K-Means model saved to models/kmeans_model.pkl")

# ==================== 6. BACKPROPAGATION (Manual dari scratch) ====================
print("\n" + "=" * 50)
print("TRAINING BACKPROPAGATION (MANUAL)")
print("=" * 50)

class BackpropagationNN:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01):
        self.lr = learning_rate
        # Initialize weights
        self.W1 = np.random.randn(input_size, hidden_size) * 0.5
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.5
        self.b2 = np.zeros((1, output_size))
        self.losses = []
        
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_derivative(self, x):
        return x * (1 - x)
    
    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.z2  # Linear activation for regression
        return self.a2
    
    def backward(self, X, y, output):
        m = X.shape[0]
        # Output layer error
        dZ2 = output - y.reshape(-1, 1)
        dW2 = np.dot(self.a1.T, dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m
        # Hidden layer error
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self.sigmoid_derivative(self.a1)
        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m
        # Update weights
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
    
    def train(self, X, y, epochs=500, verbose=True):
        X_bias = np.column_stack([X, np.ones(X.shape[0])]) if not hasattr(self, 'use_bias') else X
        for epoch in range(epochs):
            output = self.forward(X)
            loss = np.mean((output.flatten() - y) ** 2)
            self.losses.append(loss)
            self.backward(X, y, output)
            if verbose and epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.4f}")
        return self.losses
    
    def predict(self, X):
        return self.forward(X).flatten()

# Train Backpropagation
bp_model = BackpropagationNN(input_size=X_train_scaled.shape[1], 
                              hidden_size=64, 
                              output_size=1, 
                              learning_rate=0.01)

losses = bp_model.train(X_train_scaled, y_train, epochs=500, verbose=True)

y_test_pred_bp = bp_model.predict(X_test_scaled)

bp_metrics = {
    'test_mae': mean_absolute_error(y_test, y_test_pred_bp),
    'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred_bp)),
    'test_r2': r2_score(y_test, y_test_pred_bp),
    'final_loss': losses[-1],
    'convergence_epoch': np.argmin(losses)
}

print(f"Test MAE: {bp_metrics['test_mae']:.2f}")
print(f"Test RMSE: {bp_metrics['test_rmse']:.2f}")
print(f"Test R²: {bp_metrics['test_r2']:.4f}")
print(f"Converged at epoch: {bp_metrics['convergence_epoch']}")

joblib.dump(bp_model, 'models/backpropagation_model.pkl')
print("Backpropagation model saved to models/backpropagation_model.pkl")

# ==================== SAVE ALL METRICS ====================
all_metrics = {
    'linear_regression': lr_metrics,
    'ann': ann_metrics,
    'lstm': lstm_metrics,
    'kmeans': kmeans_metrics,
    'backpropagation': bp_metrics
}

with open('models/all_metrics.pkl', 'wb') as f:
    pickle.dump(all_metrics, f)

print("\n" + "=" * 50)
print("TRAINING COMPLETE! All models saved to /models")
print("=" * 50)

# Print comparison table
print("\n" + "=" * 60)
print("MODEL COMPARISON (TEST SET)")
print("=" * 60)
print(f"{'Model':<20} {'MAE':<12} {'RMSE':<12} {'R² Score':<12}")
print("-" * 60)
print(f"{'Linear Regression':<20} {lr_metrics['test_mae']:<12.2f} {lr_metrics['test_rmse']:<12.2f} {lr_metrics['test_r2']:<12.4f}")
print(f"{'ANN':<20} {ann_metrics['test_mae']:<12.2f} {ann_metrics['test_rmse']:<12.2f} {ann_metrics['test_r2']:<12.4f}")
print(f"{'LSTM':<20} {lstm_metrics['test_mae']:<12.2f} {lstm_metrics['test_rmse']:<12.2f} {lstm_metrics['test_r2']:<12.4f}")
print(f"{'Backpropagation':<20} {bp_metrics['test_mae']:<12.2f} {bp_metrics['test_rmse']:<12.2f} {bp_metrics['test_r2']:<12.4f}")