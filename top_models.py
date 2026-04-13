import os
import joblib
import json
import pandas as pd
import datetime

# Подавляем логи TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


def save_metadata(model_name, params, is_default=False):
    """Сохранение параметров в историю (CSV) и текущий конфиг (JSON)"""
    # Путь к общему журналу
    history_path = 'C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/models/params_history.csv'

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    params_str = json.dumps(params, ensure_ascii=False)

    new_entry = pd.DataFrame([{
        'Timestamp': now,
        'Model': model_name,
        'Type': 'По умолчанию' if is_default else 'Ручная настройка',
        'Parameters': params_str
    }])

    # Дописываем в CSV
    if os.path.exists(history_path):
        new_entry.to_csv(history_path, mode='a', header=False, index=False, encoding='utf-8-sig')
    else:
        new_entry.to_csv(history_path, mode='w', header=True, index=False, encoding='utf-8-sig')

    # Сохраняем и JSON (на всякий случай для совместимости)
    if not os.path.exists('models'): os.makedirs('models')
    path_json = f'models/{model_name}_params.json'
    serializable_params = {k: str(v) for k, v in params.items()}
    with open(path_json, 'w', encoding='utf-8') as f:
        json.dump(serializable_params, f, ensure_ascii=False, indent=4)


# --- Функции обучения ---

def train_lr(X_train, y_train, params=None):
    is_def = params is None
    if params is None:
        params = {'max_iter': 1000, 'random_state': 42, 'C': 1.0, 'solver': 'lbfgs'}

    model = LogisticRegression(**params)
    model.fit(X_train, y_train)
    joblib.dump(model, 'models/log_reg.pkl')
    save_metadata('Logistic Regression', params, is_default=is_def)
    return model


def train_rf(X_train, y_train, params=None):
    is_def = params is None
    if params is None:
        params = {'n_estimators': 100, 'max_depth': 10, 'random_state': 42}

    model = RandomForestClassifier(**params, n_jobs=-1)
    model.fit(X_train, y_train)
    joblib.dump(model, 'models/random_forest.pkl')
    save_metadata('Random Forest', params, is_default=is_def)
    return model


def train_xgb(X_train, y_train, params=None):
    is_def = params is None
    if params is None:
        params = {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 6}

    model = XGBClassifier(**params, random_state=42, use_label_encoder=False, eval_metric='logloss')
    model.fit(X_train, y_train)
    joblib.dump(model, 'models/xgboost.pkl')
    save_metadata('XGBoost', params, is_default=is_def)
    return model


def train_lgbm(X_train, y_train, params=None):
    is_def = params is None
    if params is None:
        params = {'n_estimators': 100, 'learning_rate': 0.1, 'num_leaves': 31}

    model = LGBMClassifier(**params, random_state=42, verbose=-1)
    model.fit(X_train, y_train)
    joblib.dump(model, 'models/lightgbm.pkl')
    save_metadata('LightGBM', params, is_default=is_def)
    return model


def train_cat(X_train, y_train, params=None):
    is_def = params is None
    if params is None:
        params = {'iterations': 100, 'learning_rate': 0.1, 'depth': 6}

    model = CatBoostClassifier(**params, random_state=42, verbose=False)
    model.fit(X_train, y_train)
    joblib.dump(model, 'models/catboost.pkl')
    # У CatBoost берем переданные params, а не get_all_params (чтобы не спамить лишним в лог)
    save_metadata('CatBoost', params, is_default=is_def)
    return model


def train_mlp_keras(X_train, X_test, y_train, y_test, params=None):
    is_def = params is None
    # Дефолтные значения
    epochs = params.get('epochs', 20) if params else 20
    batch_size = params.get('batch_size', 128) if params else 128
    dropout_rate = params.get('dropout', 0.2) if params else 0.2

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, 'models/scaler_keras.pkl')

    model = Sequential([
        Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        Dropout(dropout_rate),
        Dense(32, activation='relu'),
        Dropout(dropout_rate / 2),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['AUC'])
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    model.fit(
        X_train_scaled, y_train,
        validation_data=(X_test_scaled, y_test),
        epochs=epochs, batch_size=batch_size,
        callbacks=[early_stop], verbose=0
    )

    model.save('models/mlp_keras_model.keras')
    save_metadata('MLP (Keras)', {"epochs": epochs, "batch_size": batch_size, "dropout": dropout_rate},
                  is_default=is_def)
    return model


def train_and_save_all_models(X_train, X_test, y_train, y_test):
    """Массовое обучение с дефолтными параметрами"""
    print("Запуск массового обучения (параметры по умолчанию)...")
    train_lr(X_train, y_train)
    train_rf(X_train, y_train)
    train_xgb(X_train, y_train)
    train_lgbm(X_train, y_train)
    train_cat(X_train, y_train)
    train_mlp_keras(X_train, X_test, y_train, y_test)
    print("Все модели обновлены и занесены в журнал.")