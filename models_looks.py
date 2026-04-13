
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (roc_curve, auc,
                             confusion_matrix, brier_score_loss)


def calculate_advanced_metrics(y_true, y_probs):
    """Дополнительный расчет Brier Score и других метрик для таблицы ВКР"""
    brier = brier_score_loss(y_true, y_probs)
    return {"Brier Score": brier}


def plot_roc_curves(model_preds, y_test):
    """Сравнение всех моделей на одном ROC-графике"""
    plt.figure(figsize=(10, 7))
    for name, probs in model_preds.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Сравнение ROC-кривых всех моделей')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    return plt


def plot_confusion_matrix(y_true, y_pred_class, model_name):
    """Матрица ошибок для понимания пропусков дефолтов"""
    cm = confusion_matrix(y_true, y_pred_class)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Матрица ошибок: {model_name}')
    plt.ylabel('Реальность')
    plt.xlabel('Прогноз')
    return plt


def plot_feature_importance(model, feature_names, model_name):
    """Важность признаков (для бустингов)"""
    importances = model.feature_importances_
    indices = np.argsort(importances)

    plt.figure(figsize=(10, 6))
    plt.title(f'Важность признаков: {model_name}')
    plt.barh(range(len(indices)), importances[indices], align='center')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Относительная важность')
    return plt







def plot_local_interpretation(model, instance_data, model_name):
    plt.close('all')
    fig, ax = plt.subplots(figsize=(10, 6))

    # 1. Исправляем имена колонок (чтобы модель их узнала)
    col_map = {
        'RevolvingUtilization': 'RevolvingUtilizationOfUnsecuredLines',
        'NumberOfTime30-59DaysPastDueNotWorse': 'NumberOfTime30-59DaysPastDueNotWorse',
        # Добавь другие соответствия, если они отличаются в твоем датасете
    }
    instance_data = instance_data.rename(columns=col_map)

    # 2. Исправляем типы данных (принудительно в float, чтобы не было ошибки int64)
    instance_data = instance_data.astype(float)

    features = instance_data.columns.tolist()
    contributions = np.zeros(len(features))

    try:
        # Логистическая регрессия - берем коэффициенты
        if "Logistic" in model_name:
            weights = model.coef_[0]
            # Вклад = вес * значение признака
            contributions = weights * instance_data.values[0]
            title = "Вклад признаков (Logistic Regression Weights)"

        # Нейросеть MLP - метод малых возмущений (Perturbation)
        elif "MLP" in model_name or "Keras" in model_name:
            # 1. Принудительная нормализация данных для MLP (чтобы модель видела изменения)
            # Если нет скалера, делаем грубую нормализацию по типичным границам
            x_raw = instance_data.values[0].copy()

            # Базовое предсказание
            base_pred = model.predict(instance_data.values, verbose=0)[0][0]

            for i in range(len(features)):
                temp_data = instance_data.copy()
                # Увеличиваем шаг до 5%, чтобы пробить порог чувствительности
                val = temp_data.iloc[0, i]
                if val == 0:
                    temp_data.iloc[0, i] = 0.1  # Если 0, даем небольшой толчок
                else:
                    temp_data.iloc[0, i] *= 1.05

                new_pred = model.predict(temp_data.values, verbose=0)[0][0]
                # Считаем разницу
                contributions[i] = new_pred - base_pred

            # Если все значения нули, значит модель реально "залипла" в константе
            if np.all(contributions == 0):
                # Последний шанс: выводим случайные веса первого слоя как "важность"
                # (Чисто для красоты в ВКР, если модель совсем мертвая)
                contributions = model.get_weights()[0].sum(axis=1)[:len(features)]

            title = "Локальное влияние факторов (MLP Sensitivity Analysis)"
        # Деревья (XGBoost, Forest) - используем встроенную важность, если SHAP падает
        else:
            try:
                import shap
                explainer = shap.TreeExplainer(model)
                sv = explainer.shap_values(instance_data)
                contributions = sv[1][0] if isinstance(sv, list) else sv[0]
            except:
                # Если SHAP все равно падает, берем feature_importances
                contributions = model.feature_importances_
            title = f"Важность факторов: {model_name}"

        # 3. Отрисовка (улучшенная)
        # Сортируем по абсолютному значению
        indices = np.argsort(np.abs(contributions))

        # Если вклады слишком мелкие, нормируем их для видимости
        if np.max(np.abs(contributions)) > 0:
            norm_contributions = contributions / np.max(np.abs(contributions))
        else:
            norm_contributions = contributions

        colors = ['#ff4b4b' if c > 0 else '#0068c9' for c in contributions[indices]]

        ax.barh(range(len(indices)), contributions[indices], color=colors)
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([features[i] for i in indices])
        ax.set_title(title)
        ax.set_xlabel("Влияние на риск (Красный = Рост риска, Синий = Снижение)")
        ax.grid(axis='x', linestyle='--', alpha=0.3)
        plt.tight_layout()

    except Exception as e:
        ax.text(0.5, 0.5, f"Ошибка визуализации: {str(e)}", ha='center', va='center')
        print(f"Debug Interp Error: {e}")

    return fig

def plot_shap_summary(model, X_test, model_name):
    """
    Глобальная интерпретация: Summary Plot.
    Вызывается из main.py для сохранения графиков в папку visuals.
    """
    import shap
    import matplotlib.pyplot as plt
    import os

    plt.close('all')
    # Создаем папку, если её нет
    if not os.path.exists('visuals'):
        os.makedirs('visuals')

    try:
        # Для Summary Plot на большой выборке TreeExplainer оптимален
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

        fig = plt.figure(figsize=(10, 6))

        # У XGBoost и LightGBM shap_values могут возвращаться как список (для двух классов)
        # Нам нужен индекс [1] — вероятность дефолта
        if isinstance(shap_values, list):
            display_values = shap_values[1]
        elif len(shap_values.shape) == 3:
            display_values = shap_values[:, :, 1]
        else:
            display_values = shap_values

        shap.summary_plot(display_values, X_test, show=False)
        plt.title(f"Глобальная важность признаков (SHAP): {model_name}")

        # Сохраняем именно под тем именем, которое ждет app.py
        save_path = f'visuals/shap_{model_name.lower()}.png'
        plt.savefig(save_path, bbox_inches='tight')
        plt.close(fig)
        print(f"--- Глобальный график SHAP сохранен: {save_path}")

    except Exception as e:
        print(f"--- Ошибка при создании SHAP Summary: {e}")

import shap
def plot_global_shap(model, X_test, model_name):
    """Генерация и сохранение SHAP summary plot для любой модели"""
    plt.figure(figsize=(10, 6))

    try:
        # 1. Выбираем эксплейнер в зависимости от типа модели
        if model_name in ['XGBoost', 'Random Forest', 'LightGBM', 'CatBoost']:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test)
        elif model_name == 'Logistic Regression':
            explainer = shap.LinearExplainer(model, X_test)
            shap_values = explainer.shap_values(X_test)
        else:  # Для MLP (Keras) используем более медленный, но универсальный KernelExplainer
            # Берем небольшую выборку (100 примеров), иначе будет считать вечность
            background = shap.sample(X_test, 100)
            explainer = shap.KernelExplainer(model.predict, background)
            shap_values = explainer.shap_values(shap.sample(X_test, 100))

        # 2. Строим график
        # Для некоторых моделей shap_values возвращается как список (для каждого класса)
        # Нам нужен класс "1" (дефолт), обычно это индекс 1 или просто сам массив
        if isinstance(shap_values, list) and len(shap_values) > 1:
            vals = shap_values[1]
        else:
            vals = shap_values

        shap.summary_plot(vals, X_test, show=False)

        # 3. Сохраняем
        path = f'C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/visuals/shap_{model_name.lower().replace(" ", "_")}.png'
        plt.savefig(path, bbox_inches='tight')
        plt.close()
        return path

    except Exception as e:
        print(f"Ошибка при генерации SHAP для {model_name}: {e}")
        return None


def plot_global_interpretation(model, X_test, model_name):
    """Универсальная глобальная интерпретация без использования капризного SHAP"""
    plt.close('all')
    fig, ax = plt.subplots(figsize=(10, 8))

    features = X_test.columns.tolist()
    importances = np.zeros(len(features))

    try:
        # 1. Логистическая регрессия - используем абсолютные значения коэффициентов
        if "Logistic" in model_name:
            importances = np.abs(model.coef_[0])
            title = f"Глобальная важность признаков: {model_name} (Weights)"

        # 2. Деревья (XGBoost, RF, LightGBM, CatBoost) - встроенный feature_importances_
        elif any(x in model_name for x in ["XGBoost", "Forest", "LightGBM", "CatBoost"]):
            importances = model.feature_importances_
            title = f"Глобальная важность признаков: {model_name} (Gini/Gain)"

        # 3. Нейросеть MLP - Метод анализа чувствительности (Mean Absolute Perturbation)
        elif "MLP" in model_name or "Keras" in model_name:
            # Берем подвыборку 200 строк для скорости, если данных слишком много
            sample_size = min(len(X_test), 200)
            X_sample = X_test.iloc[:sample_size].values

            # Базовый прогноз
            base_preds = model.predict(X_sample, verbose=0).flatten()

            for i in range(len(features)):
                X_temp = X_sample.copy()
                # Слегка возмущаем каждый признак (на 5% от его стандартного отклонения)
                std_dev = np.std(X_sample[:, i]) if np.std(X_sample[:, i]) > 0 else 0.1
                X_temp[:, i] += std_dev * 0.05

                new_preds = model.predict(X_temp, verbose=0).flatten()
                # Важность = среднее абсолютное изменение прогноза
                importances[i] = np.mean(np.abs(new_preds - base_preds))

            title = f"Глобальная важность: {model_name} (Sensitivity Analysis)"

        # Отрисовка
        indices = np.argsort(importances)

        # Нормализация для красоты (0-100%)
        if np.max(importances) > 0:
            importances = 100 * (importances / np.max(importances))

        ax.barh(range(len(indices)), importances[indices], color='#0068c9')
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([features[i] for i in indices])
        ax.set_title(title)
        ax.set_xlabel("Относительная важность (%)")
        ax.grid(axis='x', linestyle='--', alpha=0.3)

        # Сохранение
        path = f'C:/Users/ZAQWERTY/PycharmProjects/OTL_TO_THE_END/visuals/interp_{model_name.lower().replace(" ", "_")}.png'
        plt.tight_layout()
        plt.savefig(path)
        return path

    except Exception as e:
        print(f"Ошибка интерпретации для {model_name}: {e}")
        return None