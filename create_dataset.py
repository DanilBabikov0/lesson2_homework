import pandas as pd
import numpy as np
import os
from sklearn.datasets import load_diabetes, load_breast_cancer, load_iris, fetch_california_housing

print("=" * 60)
print("Создание датасетов для обучения")
print("=" * 60)

# ——— 1. Синтетические датасеты ———

print("\n[1] Создание синтетических датасетов...")

# Синтетическая регрессия
np.random.seed(42)
n_samples = 100
X_syn_reg = np.column_stack([
    np.random.randn(n_samples),
    np.random.randn(n_samples)
])
y_syn_reg = 2.5 * X_syn_reg[:, 0] - 1.3 * X_syn_reg[:, 1] + np.random.randn(n_samples) * 0.5

df_syn_reg = pd.DataFrame({
    'feature_1': X_syn_reg[:, 0],
    'feature_2': X_syn_reg[:, 1],
    'target': y_syn_reg
})
df_syn_reg.to_csv('data/regression.csv', index=False)
print("data/regression.csv (синтетическая регрессия)")

# Синтетическая классификация (binary)
np.random.seed(42)
X_syn_clf = np.column_stack([
    np.random.randn(n_samples),
    np.random.randn(n_samples)
])
y_syn_clf = (X_syn_clf[:, 0] + X_syn_clf[:, 1] > 0).astype(int)

df_syn_clf = pd.DataFrame({
    'feature_1': X_syn_clf[:, 0],
    'feature_2': X_syn_clf[:, 1],
    'target': y_syn_clf
})
df_syn_clf.to_csv('data/classification.csv', index=False)
print("data/classification.csv (синтетическая классификация)")


# ——— 2. Реальные датасеты (без устаревших функций) ———

print("\n[2] Создание реальных датасетов...")

# diabetes.csv — если уже есть, не перезаписываем
if not os.path.exists('data/diabetes.csv'):
    try:
        diabetes = load_diabetes()
        df_diabetes = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
        df_diabetes['target'] = diabetes.target
        df_diabetes.to_csv('data/diabetes.csv', index=False)
        print("data/diabetes.csv (Diabetes, регрессия)")
    except Exception as e:
        print(f"⚠️ Diabetes: {e}")
else:
    print("data/diabetes.csv (уже существует)")

# Iris
try:
    iris = load_iris()
    df_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
    df_iris['target'] = iris.target
    df_iris.to_csv('data/iris.csv', index=False)
    print("data/iris.csv (Iris, классификация)")
except Exception as e:
    print(f"⚠️ Iris: {e}")

# Breast Cancer
try:
    breast = load_breast_cancer()
    df_breast = pd.DataFrame(breast.data, columns=breast.feature_names)
    df_breast['target'] = breast.target
    df_breast.to_csv('data/breast_cancer.csv', index=False)
    print("data/breast_cancer.csv (Breast Cancer, классификация)")
except Exception as e:
    print(f"⚠️ Breast Cancer: {e}")

# Wine (классификация)
try:
    from sklearn.datasets import load_wine
    wine = load_wine()
    df_wine = pd.DataFrame(wine.data, columns=wine.feature_names)
    df_wine['target'] = wine.target
    df_wine.to_csv('data/wine.csv', index=False)
    print("data/wine.csv (Wine, классификация)")
except Exception as e:
    print(f"⚠️ Wine: {e}")

# Digits (классификация)
try:
    from sklearn.datasets import load_digits
    digits = load_digits()
    df_digits = pd.DataFrame(digits.data, columns=[f'pixel_{i}' for i in range(digits.data.shape[1])])
    df_digits['target'] = digits.target
    df_digits.to_csv('data/digits.csv', index=False)
    print("data/digits.csv (Digits, классификация)")
except Exception as e:
    print(f"⚠️ Digits: {e}")

print("\n" + "=" * 60)
print("Датасеты созданы! Файлы в папке data/")
print("=" * 60)