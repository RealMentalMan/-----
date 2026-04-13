import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


def load_and_clean_data(file_path):
    df = pd.read_csv(file_path).iloc[:, 1:]
    # Очистка (медианы, аномалии 96/98)
    df['MonthlyIncome'] = df['MonthlyIncome'].fillna(df['MonthlyIncome'].median())
    df['NumberOfDependents'] = df['NumberOfDependents'].fillna(df['NumberOfDependents'].median())

    cols_to_fix = ['NumberOfTime30-59DaysPastDueNotWorse',
                   'NumberOfTime60-89DaysPastDueNotWorse',
                   'NumberOfTimes90DaysLate']
    for col in cols_to_fix:
        df.loc[df[col] >= 96, col] = df[col].median()

    df = df[(df['age'] >= 18) & (df['age'] < 100)].drop_duplicates()
    return df


def prepare_final_datasets(df):
    X = df.drop('SeriousDlqin2yrs', axis=1)
    y = df['SeriousDlqin2yrs']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    return X_train_res, X_test, y_train_res, y_test