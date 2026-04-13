import streamlit as st
import pandas as pd
import joblib
import os

import time
import preprocessing_data as pp
import top_models as tm
import models_job as mi
from tensorflow.keras.models import load_model
import models_looks as vis
# Настройка страницы
st.set_page_config(page_title="Кредитный Скоринг ВКР", layout="wide")


# Кэширование ресурсов
@st.cache_resource
def load_all_models():
    # Используем относительные пути для переносимости
    models = {
        'Logistic Regression': joblib.load('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/models/log_reg.pkl'),
        'Random Forest': joblib.load('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/models/random_forest.pkl'),
        'XGBoost': joblib.load('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/models/xgboost.pkl'),
        'LightGBM': joblib.load('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/models/lightgbm.pkl'),
        'CatBoost': joblib.load('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/models/catboost.pkl'),
        'MLP (Keras)': load_model('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/models/mlp_keras_model.keras')
    }
    scaler = joblib.load('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/models/scaler_keras.pkl')
    return models, scaler


# Загружаем модели и метрики
try:
    models, scaler = load_all_models()
    metrics_df = pd.read_csv('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/models/final_metrics.csv', index_col=0)
except Exception as e:
    st.error(f"Ошибка загрузки: {e}. Сначала запустите main.py!")
    st.stop()

# Боковая панель
st.sidebar.title("Навигация")
page = st.sidebar.radio("Перейти к:",
                        ["Обзор системы", "Конфигуратор и Обучение", "Аналитика и Метрики", "Проверка заемщика"])

# --- СТРАНИЦА: КОНФИГУРАТОР ---
if page == "Конфигуратор и Обучение":
    st.title("Настройка и переобучение моделей")
    st.write("Измените гиперпараметры и нажмите кнопку для обновления модели.")

    model_to_train = st.selectbox("Выберите модель для настройки:",
                                  ["XGBoost", "LightGBM", "CatBoost", "Random Forest", "Logistic Regression",
                                   "MLP (Keras)"])
    st.divider()

    params = {}
    col1, col2 = st.columns(2)
    with col1:
        if model_to_train == "XGBoost":
            params['n_estimators'] = st.slider("Количество деревьев", 10, 500, 100)
            params['learning_rate'] = st.slider("Скорость обучения", 0.01, 0.5, 0.1)
            params['max_depth'] = st.number_input("Макс. глубина", 1, 15, 6)
        elif model_to_train == "Random Forest":
            params['n_estimators'] = st.slider("Количество деревьев", 10, 500, 100)
            params['max_depth'] = st.number_input("Макс. глубина", 1, 50, 10)
        elif model_to_train == "Logistic Regression":
            # Используем обычный slider, но с широким диапазоном
            # или selectbox с типичными значениями для C
            params['C'] = st.select_slider(
                "Параметр регуляризации (C)",
                options=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 1.5, 10.0, 15.0, 50.0, 100.0],
                value=1.0
            )
            params['solver'] = st.selectbox("Алгоритм", ['lbfgs', 'liblinear'])
        elif model_to_train == "MLP (Keras)":
            params['epochs'] = st.slider("Эпохи", 5, 100, 20)
            params['batch_size'] = st.select_slider("Батч", [32, 64, 128], 128)
            params['dropout'] = st.slider("Dropout", 0.0, 0.5, 0.2)
        elif model_to_train == "LightGBM":
            params['n_estimators'] = st.slider("Количество деревьев", 10, 500, 100)
            params['learning_rate'] = st.slider("Скорость обучения", 0.01, 0.5, 0.1)
            params['num_leaves'] = st.slider("Количество листьев", 2, 100, 31)
        elif model_to_train == "CatBoost":
            params['iterations'] = st.slider("Итерации", 10, 500, 100)
            params['learning_rate'] = st.slider("Скорость обучения", 0.01, 0.5, 0.03)
            params['depth'] = st.slider("Глубина", 1, 12, 6)

    if st.button(f"Запустить переобучение {model_to_train}"):
        with st.spinner(f"Переобучение {model_to_train}..."):
            # 1. Загрузка и подготовка актуальных данных
            df_clean = pp.load_and_clean_data('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/cs-training.csv')
            X_train, X_test, y_train, y_test = pp.prepare_final_datasets(df_clean)

            start_time = time.time()

            # 2. Обучение выбранной модели
            if model_to_train == "XGBoost":
                trained_model = tm.train_xgb(X_train, y_train, params)
            elif model_to_train == "Random Forest":
                trained_model = tm.train_rf(X_train, y_train, params)
            elif model_to_train == "Logistic Regression":
                trained_model = tm.train_lr(X_train, y_train, params)
            elif model_to_train == "MLP (Keras)":
                trained_model = tm.train_mlp_keras(X_train, X_test, y_train, y_test, params)
            elif model_to_train == "LightGBM":
                trained_model = tm.train_lgbm(X_train, y_train, params)
            elif model_to_train == "CatBoost":
                trained_model = tm.train_cat(X_train, y_train, params)

            # 3. ОБНОВЛЕНИЕ МЕТРИК (строчка в CSV)
            # Передаем target_model, чтобы обновилась только одна строка
            mi.update_metrics_file(X_test, y_test, target_model=model_to_train)

            # 4. ОБНОВЛЕНИЕ ГРАФИКОВ
            # Чтобы ROC-кривая обновилась, нам нужны прогнозы всех моделей (включая новую)
            model_preds = {}
            for name, filename in mi.MODEL_MAP.items():
                path = f'models/{filename}'
                if os.path.exists(path):
                    if name == 'MLP (Keras)':
                        m_keras = load_model(path)
                        sc = joblib.load('models/scaler_keras.pkl')
                        model_preds[name] = m_keras.predict(sc.transform(X_test), verbose=0).flatten()
                    else:
                        m_other = joblib.load(path)
                        model_preds[name] = m_other.predict_proba(X_test)[:, 1]

            # Перезаписываем файл ROC-кривых
            roc_fig = vis.plot_roc_curves(model_preds, y_test)
            roc_fig.savefig('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/visuals/roc_comparison.png')

            # Если обучали XGBoost — обновляем и его SHAP график
            if model_to_train == "XGBoost":
                vis.plot_shap_summary(trained_model, X_test, "XGBoost")

            dur = time.time() - start_time
            st.success(f"Модель {model_to_train} обновлена за {dur:.2f} сек. Метрики и графики синхронизированы!")

            # Сбрасываем кэш Streamlit, чтобы он подгрузил новые файлы
            st.cache_resource.clear()
            st.rerun()  # Автоматическая перезагрузка страницы для обновления таблиц

        # --- СТРАНИЦА: ОБЗОР ---
elif page == "Обзор системы":
    st.title("Система оценки кредитоспособности")
    st.write("Данное ПО реализует многофакторный скоринг на основе алгоритмов машинного (заочного) обучения.")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Призраков в модели", "10")
        st.info("Источник данных: Kaggle (Give Me Some Credit)")
    with col2:
        st.metric("Балансировка", "SMOTE")
        st.success("Статус системы: Работает (пока что)")

# --- СТРАНИЦА: АНАЛИТИКА ---
elif page == "Аналитика и Метрики":
    st.title("Сравнительный анализ")
    st.subheader("Количественные метрики качества")
    # Красивая таблица с подсветкой лучших значений
    st.dataframe(metrics_df.style.format(precision=4).highlight_max(axis=0, color='lightgreen'))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("ROC-кривые")
        if os.path.exists('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/visuals/roc_comparison.png'):
            st.image('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/visuals/roc_comparison.png')
    with col2:
        st.subheader("SHAP (Важность факторов)")
        if os.path.exists('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/visuals/shap_xgboost.png'):
            st.image('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/visuals/shap_xgboost.png')
    st.divider()
    st.subheader("Журнал обучения и гиперпараметров")

    history_path = 'C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/models/params_history.csv'

    if os.path.exists(history_path):
        history_df = pd.read_csv(history_path)

        # Фильтр по модели, чтобы не запутаться
        selected_model_hist = st.multiselect(
            "Фильтр по моделям:",
            options=history_df['Model'].unique(),
            default=history_df['Model'].unique()
        )

        filtered_hist = history_df[history_df['Model'].isin(selected_model_hist)]

        # Выводим таблицу (сортируем: новые сверху)
        st.dataframe(filtered_hist.sort_values(by='Timestamp', ascending=False), use_container_width=True)

        if st.button("Очистить историю обучения"):
            os.remove(history_path)
            st.rerun()
    else:
        st.info("История обучения пока пуста. Запустите переобучение в конфигураторе.")
    st.divider()
    st.subheader("Глобальная интерпретация (SHAP)")

    # Список доступных моделей для выбора
    model_options = ["XGBoost", "Random Forest", "Logistic Regression", "LightGBM", "CatBoost", "MLP (Keras)"]
    selected_shap_model = st.selectbox("Выберите модель для анализа признаков:", model_options, index=0)

    if st.button(f"Сгенерировать SHAP для {selected_shap_model}"):
        with st.spinner("Рассчитываем влияние признаков..."):
            # Загружаем данные
            df_clean = pp.load_and_clean_data('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/cs-training.csv')
            _, X_test, _, _ = pp.prepare_final_datasets(df_clean)

            # Загружаем саму модель
            model_filename = mi.MODEL_MAP.get(selected_shap_model)
            model_path = f'C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/models/{model_filename}'

            if os.path.exists(model_path):
                if selected_shap_model == "MLP (Keras)":
                    from tensorflow.keras.models import load_model

                    model = load_model(model_path)
                    # Для нейронки нужно отмасштабировать данные
                    sc = joblib.load('C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/models/scaler_keras.pkl')
                    X_test_processed = pd.DataFrame(sc.transform(X_test), columns=X_test.columns)
                else:
                    model = joblib.load(model_path)
                    X_test_processed = X_test

                # Генерируем график
                    # Если модель - Лес или Нейронка, вызываем твой упрощенный метод
                if selected_shap_model in ["Random Forest", "MLP (Keras)"]:
                    st.info(f"Используем метод анализа важности признаков для {selected_shap_model}")
                    img_path = vis.plot_global_interpretation(model, X_test_processed, selected_shap_model)

                    # Для остальных (XGBoost, LightGBM, CatBoost, LogReg) - классический SHAP
                else:
                    st.info(f"Используем SHAP Explainer для {selected_shap_model}")
                    img_path = vis.plot_global_shap(model, X_test_processed, selected_shap_model)

                if img_path:
                    st.image(img_path, caption=f"Влияние признаков на прогноз модели {selected_shap_model}")
            else:
                st.error("Файл модели не найден. Сначала обучите её в Конфигураторе.")
# --- СТРАНИЦА: ПРОГНОЗ ---
elif page == "Проверка заемщика":
    st.title("Индивидуальный скоринг")

    with st.form("input_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Возраст", 18, 100, 35)
            income = st.number_input("Ежемесячный доход", 0, 1000000, 50000)
            dep = st.number_input("Иждивенцы", 0, 10, 0)
        with c2:
            rev = st.slider("Баланс на картах (0-1)", 0.0, 1.0, 0.3)
            debt = st.number_input("Debt Ratio", 0.0, 2.0, 0.4)
            re = st.number_input("Кредиты на недвижимость", 0, 20, 0)
        with c3:
            l30 = st.number_input("Просрочки 30-59", 0, 20, 0)
            l60 = st.number_input("Просрочки 60-89", 0, 20, 0)
            l90 = st.number_input("Просрочки 90+", 0, 20, 0)
            lines = st.number_input("Открытые линии", 0, 50, 5)

        sel_model = st.selectbox("Использовать модель:", list(models.keys()))
        submit = st.form_submit_button("Рассчитать риск")

    if submit:
        # 1. Подготовка имен колонок (строго в том порядке, как обучалась модель)
        feature_names = [
            'RevolvingUtilizationOfUnsecuredLines',
            'age',
            'NumberOfTime30-59DaysPastDueNotWorse',
            'DebtRatio',
            'MonthlyIncome',
            'NumberOfOpenCreditLinesAndLoans',
            'NumberOfTimes90DaysLate',
            'NumberRealEstateLoansOrLines',
            'NumberOfTime60-89DaysPastDueNotWorse',
            'NumberOfDependents'
        ]
        input_df = pd.DataFrame([[rev, age, l30, debt, income, lines, l90, re, l60, dep]],
                                columns=feature_names)

        # ПРИНУДИТЕЛЬНОЕ ПРИВЕДЕНИЕ ТИПОВ (как в обучающей выборке)
        input_df = input_df.astype({
            'age': 'int',
            'NumberOfTime30-59DaysPastDueNotWorse': 'int',
            'NumberOfOpenCreditLinesAndLoans': 'int',
            'NumberOfTimes90DaysLate': 'int',
            'NumberRealEstateLoansOrLines': 'int',
            'NumberOfTime60-89DaysPastDueNotWorse': 'int',
            'NumberOfDependents': 'int',
            'MonthlyIncome': 'float',
            'DebtRatio': 'float',
            'RevolvingUtilizationOfUnsecuredLines': 'float'
        })
        # Создаем DataFrame для интерпретации

        # Данные для предсказания (массив)
        features_array = input_df.values

        # 2. Получение прогноза
        if sel_model == 'MLP (Keras)':
            # Используем загруженный scaler для нейросети
            scaled_features = scaler.transform(features_array)
            prob = float(models[sel_model].predict(scaled_features, verbose=0)[0][0])
        else:
            prob = models[sel_model].predict_proba(features_array)[0][1]

        # 3. Визуализация результата риска
        st.subheader("Результат анализа:")
        if prob < 0.2:
            st.success(f"НИЗКИЙ РИСК — Вероятность дефолта: {prob:.2%}")
        elif prob < 0.5:
            st.warning(f"СРЕДНИЙ РИСК — Вероятность дефолта: {prob:.2%}")
        else:
            st.error(f"ВЫСОКИЙ РИСК — Вероятность дефолта: {prob:.2%}")

        # --- НОВЫЙ БЛОК: ИНТЕРПРЕТАЦИЯ SHAP ---
        st.divider()
        st.subheader("🛠 Локальная интерпретация влияния факторов")
        st.write("График показывает, как параметры конкретного заемщика повлияли на финальный вердикт модели.")

        with st.spinner("Анализ вкладов признаков..."):
            try:
                # ВЫЗЫВАЕМ НОВУЮ ФУНКЦИЮ
                fig_interp = vis.plot_local_interpretation(models[sel_model], input_df, sel_model)
                st.pyplot(fig_interp)

                st.info(
                    "💡 **Как читать график:** Красные столбцы увеличивают вероятность дефолта, синие — уменьшают. Чем длиннее столбец, тем важнее фактор для этого клиента.")
            except Exception as e:
                st.error(f"Не удалось построить интерпретацию: {e}")


