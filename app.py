import os
import warnings
import pickle

warnings.filterwarnings('ignore')
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify

# ── Flask Config ─────────────────────────────────────────────────────────────
app = Flask(
    __name__,
    template_folder='app/templates',
    static_folder='app/static'
)

# ── Path Setup ───────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR  = os.path.join(BASE_DIR, 'data')

MODEL_DIR = os.path.normpath(MODEL_DIR)
DATA_DIR  = os.path.normpath(DATA_DIR)

print(f"MODEL_DIR : {MODEL_DIR}")
print(f"DATA_DIR  : {DATA_DIR}")

# ── Feature Names ────────────────────────────────────────────────────────────
FEATURE_NAMES = [
    'day',
    'month',
    'year',
    'dayofweek',
    'lag_1',
    'lag_3',
    'lag_7',
    'lag_14',
    'lag_30',
    'rolling_mean_7',
    'rolling_mean_14',
    'rolling_mean_30',
    'rolling_std_7',
    'rolling_std_14',
    'rolling_std_30',
]

# ── Model Holders ────────────────────────────────────────────────────────────
scaler       = None
lr_model     = None
ann_model    = None
lstm_model   = None
kmeans_model = None
bp_model     = None
all_metrics  = None


# ── Generic Loader ───────────────────────────────────────────────────────────
def _load(label, path, loader):
    if not os.path.exists(path):
        print(f"✗ {label} not found: {path}")
        return None

    try:
        obj = loader(path)
        print(f"✓ {label} loaded")
        return obj

    except Exception as e:
        print(f"✗ Error loading {label}: {e}")
        return None


# ── Load Models ──────────────────────────────────────────────────────────────
print("\nLoading models...\n")

scaler = _load(
    "Scaler",
    os.path.join(MODEL_DIR, 'scaler.pkl'),
    joblib.load
)

lr_model = _load(
    "Linear Regression",
    os.path.join(MODEL_DIR, 'linear_regression.pkl'),
    joblib.load
)

kmeans_model = _load(
    "KMeans",
    os.path.join(MODEL_DIR, 'kmeans_model.pkl'),
    joblib.load
)

bp_model = _load(
    "Backpropagation",
    os.path.join(MODEL_DIR, 'backpropagation_model.pkl'),
    joblib.load
)

# ── TensorFlow Models ────────────────────────────────────────────────────────
try:
    from tensorflow.keras.models import load_model as keras_load

    ann_model = _load(
        "ANN",
        os.path.join(MODEL_DIR, 'ann_model.h5'),
        lambda p: keras_load(p, compile=False)
    )

    lstm_model = _load(
        "LSTM",
        os.path.join(MODEL_DIR, 'lstm_model.h5'),
        lambda p: keras_load(p, compile=False)
    )

except Exception as e:
    print(f"✗ TensorFlow Error: {e}")

# ── Metrics ──────────────────────────────────────────────────────────────────
metrics_path = os.path.join(MODEL_DIR, 'all_metrics.pkl')

if os.path.exists(metrics_path):
    try:
        with open(metrics_path, 'rb') as f:
            all_metrics = pickle.load(f)

        print("✓ Metrics loaded")

    except Exception as e:
        print(f"✗ Metrics error: {e}")

else:
    print("✗ Metrics file not found")


# ── Dataset Summary ──────────────────────────────────────────────────────────
_dataset_summary = {}

try:
    csv_path = os.path.join(DATA_DIR, 'usd_idr_daily.csv')

    print(f"Loading dataset from: {csv_path}")

    df_raw = pd.read_csv(csv_path)

    df_raw.columns = [c.strip() for c in df_raw.columns]

    df_raw['Date'] = pd.to_datetime(df_raw['Date'])

    _dataset_summary = {
        'rows': len(df_raw),
        'start': str(df_raw['Date'].min().date()),
        'end': str(df_raw['Date'].max().date()),
        'min_rate': round(float(df_raw['Close'].min()), 2),
        'max_rate': round(float(df_raw['Close'].max()), 2),
        'avg_rate': round(float(df_raw['Close'].mean()), 2),
    }

    print("✓ Dataset loaded successfully")

except Exception as e:
    print(f"✗ Dataset summary error: {e}")
    _dataset_summary = {}


# ── Helper Functions ─────────────────────────────────────────────────────────
def _scale(arr):
    if scaler is not None:
        return scaler.transform(arr)

    return arr


def _predict_all(input_array):
    scaled = _scale(input_array)

    predictions = {}

    # Linear Regression
    if lr_model is not None:
        predictions['linear_regression'] = round(
            float(lr_model.predict(scaled)[0]),
            2
        )

    # ANN
    if ann_model is not None:
        predictions['ann'] = round(
            float(ann_model.predict(scaled, verbose=0)[0][0]),
            2
        )

    # LSTM
    if lstm_model is not None:
        lstm_input = np.repeat(
            scaled.reshape(1, 1, -1),
            10,
            axis=1
        )

        predictions['lstm'] = round(
            float(lstm_model.predict(lstm_input, verbose=0)[0][0]),
            2
        )

    # Backpropagation
    if bp_model is not None:
        predictions['backpropagation'] = round(
            float(bp_model.predict(scaled)[0]),
            2
        )

    # KMeans
    if kmeans_model is not None:
        try:
            km_input = scaled[:, :3]

            predictions['cluster'] = int(
                kmeans_model.predict(km_input)[0]
            )

        except Exception:
            predictions['cluster'] = 0

    return predictions


# ── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template(
        'index.html',
        dataset=_dataset_summary
    )


@app.route('/predict', methods=['GET', 'POST'])
def predict():

    if request.method == 'POST':

        try:
            input_data = [
                float(request.form.get(f, 0))
                for f in FEATURE_NAMES
            ]

            input_array = np.array(input_data).reshape(1, -1)

            predictions = _predict_all(input_array)

            return render_template(
                'predict.html',
                predictions=predictions,
                input_data=dict(zip(FEATURE_NAMES, input_data)),
                feature_names=FEATURE_NAMES,
                metrics=all_metrics
            )

        except Exception as e:

            return render_template(
                'predict.html',
                error=str(e),
                feature_names=FEATURE_NAMES
            )

    return render_template(
        'predict.html',
        feature_names=FEATURE_NAMES
    )


@app.route('/compare')
def compare():
    return render_template(
        'compare.html',
        metrics=all_metrics
    )


@app.route('/about')
def about():
    return render_template('about.html')


# ── API ──────────────────────────────────────────────────────────────────────
@app.route('/api/predict', methods=['POST'])
def api_predict():

    try:
        data = request.get_json(force=True)

        input_data = [
            float(data.get(f, 0))
            for f in FEATURE_NAMES
        ]

        input_array = np.array(input_data).reshape(1, -1)

        predictions = _predict_all(input_array)

        return jsonify({
            'status': 'success',
            'predictions': predictions
        })

    except Exception as e:

        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 400


@app.route('/api/status')
def api_status():

    return jsonify({
        'status': 'ok',
        'models': {
            'scaler': scaler is not None,
            'linear_regression': lr_model is not None,
            'ann': ann_model is not None,
            'lstm': lstm_model is not None,
            'kmeans': kmeans_model is not None,
            'backpropagation': bp_model is not None,
            'metrics': all_metrics is not None,
        }
    })


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':

    port = int(os.environ.get('PORT', 5001))

    app.run(
        host='0.0.0.0',
        port=port,
        debug=False
    )