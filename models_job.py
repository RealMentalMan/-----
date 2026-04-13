import pandas as pd
import joblib
import os
import numpy as np
from sklearn.metrics import (
    roc_auc_score, log_loss, brier_score_loss,
    precision_score, recall_score, f1_score
)
from tensorflow.keras.models import load_model

MODEL_MAP = {
    'Logistic Regression': 'log_reg.pkl',
    'Random Forest': 'random_forest.pkl',
    'XGBoost': 'xgboost.pkl',
    'LightGBM': 'lightgbm.pkl',
    'CatBoost': 'catboost.pkl',
    'MLP (Keras)': 'mlp_keras_model.keras'
}


def calculate_single_model_metrics(name, X_test, y_test):
    path = f'models/{MODEL_MAP[name]}'
    if not os.path.exists(path):
        return None

    # 1. Получение вероятностей
    if name == 'MLP (Keras)':
        model = load_model(path)
        scaler = joblib.load('models/scaler_keras.pkl')
        probs = model.predict(scaler.transform(X_test), verbose=0).flatten()
    else:
        model = joblib.load(path)
        probs = model.predict_proba(X_test)[:, 1]

    # 2. Получение жестких классов (0 или 1) для Precision/Recall/F1
    preds = (probs > 0.5).astype(int)

    # 3. Расчет всех 7 метрик
    auc_val = roc_auc_score(y_test, probs)

    return {
        'AUC-ROC': auc_val,
        'Gini': 2 * auc_val - 1,
        'Precision': precision_score(y_test, preds, zero_division=0),
        'Recall': recall_score(y_test, preds, zero_division=0),
        'F1-score': f1_score(y_test, preds, zero_division=0),
        'Brier Score': brier_score_loss(y_test, probs),
        'Log-Loss': log_loss(y_test, probs)
    }


def update_metrics_file(X_test, y_test, target_model=None):
    file_path = 'C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/models/final_metrics.csv'
    columns = ['AUC-ROC', 'Gini', 'Precision', 'Recall', 'F1-score', 'Brier Score', 'Log-Loss']

    # Читаем старый или создаем новый
    if os.path.exists(file_path):
        df_metrics = pd.read_csv(file_path, index_col=0)
        # ГЛАВНЫЙ ФИКС: расширяем колонки старого файла, если их не хватает
        for col in columns:
            if col not in df_metrics.columns:
                df_metrics[col] = np.nan
    else:
        df_metrics = pd.DataFrame(columns=columns)

    models_to_run = [target_model] if target_model else MODEL_MAP.keys()

    for name in models_to_run:
        new_stats = calculate_single_model_metrics(name, X_test, y_test)
        if new_stats:
            # Записываем построчно
            for metric_name, value in new_stats.items():
                df_metrics.loc[name, metric_name] = value

    df_metrics.to_csv(file_path)
    return df_metrics