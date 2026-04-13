import joblib
import os


import preprocessing_data as pp
import top_models as tm
import models_job as mi
import models_looks as vis

#streamlit run C:\Users\ZAQWERTY\PycharmProjects\OTL_TO_THE_END\app.py
def run_full_pipeline():
    # 1. ОПРЕДЕЛЯЕМ ПУТИ
    base_path = 'C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END'
    metrics_path = f'{base_path}/models/final_metrics.csv'

    # 2. ПРИНУДИТЕЛЬНАЯ ОЧИСТКА В НАЧАЛЕ
    # Удаляем старые метрики, чтобы не было "зависших" данных
    if os.path.exists(metrics_path):
        os.remove(metrics_path)
        print(f"--- Старый файл метрик удален: {metrics_path}")

    # Проверяем и создаем папки
    for folder in ['models', 'visuals', 'data']:
        os.makedirs(f'{base_path}/{folder}', exist_ok=True)

    print("--- ЭТАП 1: Подготовка данных ---")
    df_clean = pp.load_and_clean_data('cs-training.csv')
    X_train, X_test, y_train, y_test = pp.prepare_final_datasets(df_clean)

    # Список моделей для проверки
    required_models = [
        f'{base_path}/models/log_reg.pkl',
        f'{base_path}/models/xgboost.pkl',
        f'{base_path}/models/mlp_keras_model.keras'
    ]

    models_exist = all(os.path.exists(m) for m in required_models)

    # 3. ОБУЧЕНИЕ
    history_path = f'{base_path}/models/params_history.csv'

    # Если моделей нет ИЛИ нет файла истории — запускаем обучение
    if not models_exist or not os.path.exists(history_path):
        print("\n--- ЭТАП 2: Модели или журнал не найдены. Начинаем ОБУЧЕНИЕ ---")
        # Принудительно удаляем старый журнал, если он был поврежден или пуст
        if os.path.exists(history_path): os.remove(history_path)

        tm.train_and_save_all_models(X_train, X_test, y_train, y_test)
    else:
        print("\n--- ЭТАП 2: Модели и журнал обнаружены. Пропускаем обучение ---")

    print("\n--- ЭТАП 3: Расчет свежих метрик ---")
    # Файл создастся здесь заново
    metrics_df = mi.update_metrics_file(X_test, y_test)
    print("ИТОГОВАЯ ТАБЛИЦА МЕТРИК:")
    print(metrics_df.to_string())

    print("\n--- ЭТАП 4: Визуализация ---")
    model_preds = {}
    for name in mi.MODEL_MAP.keys():
        path = f'{base_path}/models/{mi.MODEL_MAP[name]}'
        if os.path.exists(path):
            try:
                if name == 'MLP (Keras)':
                    from tensorflow.keras.models import load_model
                    m = load_model(path)
                    sc = joblib.load(f'{base_path}/models/scaler_keras.pkl')
                    # Важно: скалируем перед предиктом!
                    model_preds[name] = m.predict(sc.transform(X_test), verbose=0).flatten()
                else:
                    m = joblib.load(path)
                    model_preds[name] = m.predict_proba(X_test)[:, 1]
            except Exception as e:
                print(f"Ошибка загрузки {name}: {e}")

    # Сохраняем ROC-кривые
    if model_preds:
        roc_fig = vis.plot_roc_curves(model_preds, y_test)
        roc_fig.savefig(f'{base_path}/visuals/roc_comparison.png')
        print("График ROC-кривых сохранен.")

    # SHAP для XGBoost
    xgb_path = f'{base_path}/models/xgboost.pkl'
    if os.path.exists(xgb_path):
        print("\n--- ЭТАП 4.1: Глобальный SHAP (XGBoost) ---")
        xgb_model = joblib.load(xgb_path)
        vis.plot_shap_summary(xgb_model, X_test, "XGBoost")

    print("\n[УСПЕХ] Пайплайн завершен. Теперь запускай streamlit run app.py")


if __name__ == "__main__":
    run_full_pipeline()