import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os

from homework_model_modification import LinearRegression, LogisticRegression
from homework_datasets import CustomDataset


def train_and_evaluate_regression(
    model_class,
    train_loader,
    test_data,
    lr=0.01,
    optimizer_name='Adam',
    max_epochs=50,
    device='cpu'
):
    """Обучает модель и возвращает train_losses и val_metrics для регрессии."""
    device = torch.device(device)
    model = model_class(in_features=train_loader.dataset.X_train.shape[1]).to(device)
    criterion = nn.MSELoss()
    
    if optimizer_name.lower() == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name.lower() == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif optimizer_name.lower() == 'rmsprop':
        optimizer = optim.RMSprop(model.parameters(), lr=lr)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    train_losses = []
    val_mses = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_losses.append(total_loss / len(train_loader))

        # Оценка
        model.eval()
        X_test, y_test = test_data
        with torch.no_grad():
            y_pred = model(X_test)
        val_mse = ((y_pred - y_test) ** 2).mean().item()
        val_mses.append(val_mse)

    return train_losses, val_mses

def train_and_evaluate_classification(
    model_class,
    train_loader,
    test_data,
    lr=0.01,
    optimizer_name='Adam',
    max_epochs=50,
    device='cpu'
):
    """Обучает модель и возвращает train_losses и val_metrics для классификации."""
    device = torch.device(device)

    y_train = train_loader.dataset.y_train
    num_classes = len(torch.unique(y_train))

    model = model_class(in_features=train_loader.dataset.X_train.shape[1], 
                        n_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    
    if optimizer_name.lower() == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name.lower() == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif optimizer_name.lower() == 'rmsprop':
        optimizer = optim.RMSprop(model.parameters(), lr=lr)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    train_losses = []
    val_accs = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch.long())
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_losses.append(total_loss / len(train_loader))

        # Оценка
        model.eval()
        X_test, y_test = test_data
        with torch.no_grad():
            y_pred = model(X_test)
        predictions = torch.argmax(y_pred, dim=1)
        accuracy = (predictions == y_test.long()).float().mean().item()
        val_accs.append(accuracy)

    return train_losses, val_accs


def plot_training_curves(train_losses, val_metrics, title, filename):
    """Сохраняет 2 графика: слева — train_loss, справа — val_metric."""
    plt.figure(figsize=(14, 5))

    # Левый график: Training Loss
    plt.subplot(1, 2, 1)
    for label, losses in train_losses.items():
        if isinstance(losses, list) and len(losses) > 0:
            plt.plot(losses, label=label)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.legend()
    plt.grid(True)

    # Правый график: Validation Metric
    plt.subplot(1, 2, 2)
    for label, metrics in val_metrics.items():
        if isinstance(metrics, list) and len(metrics) > 0:
            plt.plot(metrics, label=label)
    plt.xlabel('Epoch')
    plt.ylabel('Val Metric')
    plt.title('Validation Metric over Epochs')
    plt.legend()
    plt.grid(True)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(f'plots/{filename}', dpi=150)
    plt.close()
    print(f"График сохранён в plots/{filename}")

def plot_feature_engineering(results, title, filename):
    """Сохраняет график сравнения MSE."""
    plt.figure(figsize=(10, 6))
    
    labels = list(results.keys())
    mses = [r['MSE'] for r in results.values()]
    
    colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown']
    bars = plt.bar(labels, mses, color=colors[:len(labels)])
    
    plt.xlabel('Feature Type')
    plt.ylabel('MSE (Mean Squared Error)')
    plt.title('Сравнение MSE для различных типов признаков')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Добавим значения на столбцы
    for bar, mse in zip(bars, mses):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{mse:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(f'plots/{filename}', dpi=150)
    plt.close()
    print(f"График сохранён в plots/{filename}")


# ——— 3.1 Исследование гиперпараметров ———

def experiment_hyperparameters():
    """Проведение экспериментов с гиперпараметрами."""
    print("\n" + "=" * 60)
    print("Исследование гиперпараметров")
    print("=" * 60)

    # Данные для регрессии
    dataset = CustomDataset('data/regression.csv', 'target', task_type='regression')
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
    test_data = dataset.get_test_data()

    # Параметры для исследования
    lrs = [0.001, 0.01, 0.1]
    batch_sizes = [8, 32, 128]
    optimizers = ['SGD', 'Adam', 'RMSprop']

    # 1. Влияние learning rate
    print("\n[1] Сравнение Learning Rate:")
    train_losses_dict, val_metrics_dict = {}, {}
    for lr in lrs:
        print(f"  [LR={lr}] Обучение...")
        train_losses, val_metrics = train_and_evaluate_regression(
            LinearRegression,
            train_loader,
            test_data,
            lr=lr,
            optimizer_name='Adam',
            max_epochs=30
        )
        train_losses_dict[f'LR={lr}'] = train_losses
        val_metrics_dict[f'LR={lr}'] = val_metrics

    plot_training_curves(train_losses_dict, val_metrics_dict, 'Сравнение Learning Rate', 'lr_comparison.png')
    print("   График сохранён: plots/lr_comparison.png")
    for label, metrics in val_metrics_dict.items():
        print(f"      Final MSE (LR={label.split('=')[1]}): {metrics[-1]:.4f}")

    # 2. Влияние batch size
    print("\n[2] Сравнение Batch Size:")
    train_losses_dict, val_metrics_dict = {}, {}
    for bs in batch_sizes:
        print(f"  [Batch size={bs}] Обучение...")
        loader = DataLoader(dataset, batch_size=bs, shuffle=True)
        train_losses, val_metrics = train_and_evaluate_regression(
            LinearRegression,
            loader,
            test_data,
            lr=0.01,
            optimizer_name='Adam',
            max_epochs=30
        )
        train_losses_dict[f'BS={bs}'] = train_losses
        val_metrics_dict[f'BS={bs}'] = val_metrics

    plot_training_curves(train_losses_dict, val_metrics_dict, 'Сравнение Batch Size', 'batch_size_comparison.png')
    print("   График сохранён: plots/batch_size_comparison.png")
    for label, metrics in val_metrics_dict.items():
        print(f"      Final MSE (BS={label.split('=')[1]}): {metrics[-1]:.4f}")

    # 3. Влияние оптимизаторов
    print("\n[3] Сравнение Optimizers:")
    train_losses_dict, val_metrics_dict = {}, {}
    for opt in optimizers:
        print(f"  [Optimizer={opt}] Обучение...")
        train_losses, val_metrics = train_and_evaluate_regression(
            LinearRegression,
            train_loader,
            test_data,
            lr=0.01,
            optimizer_name=opt,
            max_epochs=30
        )
        train_losses_dict[opt] = train_losses
        val_metrics_dict[opt] = val_metrics

    plot_training_curves(train_losses_dict, val_metrics_dict, 'Сравнение Optimizers', 'optimizer_comparison.png')
    print("   График сохранён: plots/optimizer_comparison.png")
    for label, metrics in val_metrics_dict.items():
        print(f"      Final MSE ({label}): {metrics[-1]:.4f}")


# ——— 3.2 Feature Engineering ———

def add_polynomial_features(X):
    """Добавляет полиномиальные признаки."""
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_poly = poly.fit_transform(X)
    return X_poly, poly.n_features_in_, X_poly.shape[1]


def add_interaction_features(X):
    """Создаёт новые признаки как произведение пар признаков."""
    n_features = X.shape[1]
    interactions = []
    for i in range(n_features):
        for j in range(i+1, n_features):
            interactions.append(X[:, i] * X[:, j])
    if interactions:
        X_interactions = np.column_stack(interactions)
        return np.hstack([X, X_interactions])
    else:
        return X


def add_statistical_features(X):
    """Добавляет статистические признаки: среднее, std, min, max."""
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True)
    min_val = np.min(X, axis=1, keepdims=True)
    max_val = np.max(X, axis=1, keepdims=True)
    return np.hstack([X, mean, std, min_val, max_val])


def experiment_feature_engineering():
    """Сравнение моделей с разными признаками."""
    print("\n" + "=" * 60)
    print("Feature Engineering")
    print("=" * 60)

    # Базовый датасет (нормализованный)
    dataset = CustomDataset('data/regression.csv', 'target', task_type='regression')
    X_train_base = dataset.X_train.numpy()
    X_test_base = dataset.X_test.numpy()
    y_train = dataset.y_train.numpy()
    y_test = dataset.y_test.numpy()

    # Применяем transformations
    X_poly, _, _ = add_polynomial_features(X_train_base)
    X_inter = add_interaction_features(X_train_base)
    X_stat = add_statistical_features(X_train_base)
    
    # Создаём новые датасеты
    X_train_poly, X_test_poly, y_train_poly, y_test_poly = train_test_split(
        X_poly, y_train, test_size=0.2, random_state=42
    )
    X_train_inter, X_test_inter, y_train_inter, y_test_inter = train_test_split(
        X_inter, y_train, test_size=0.2, random_state=42
    )
    X_train_stat, X_test_stat, y_train_stat, y_test_stat = train_test_split(
        X_stat, y_train, test_size=0.2, random_state=42
    )

    # Нормализуем
    scaler = StandardScaler()
    X_train_poly = scaler.fit_transform(X_train_poly)
    X_test_poly = scaler.transform(X_test_poly)

    X_train_inter = scaler.fit_transform(X_train_inter)
    X_test_inter = scaler.transform(X_test_inter)

    X_train_stat = scaler.fit_transform(X_train_stat)
    X_test_stat = scaler.transform(X_test_stat)

    # Обучаем модели
    models = {
        'Base': (X_train_base, X_test_base, y_train, y_test),
        'Poly': (X_train_poly, X_test_poly, y_train_poly, y_test_poly),
        'Inter': (X_train_inter, X_test_inter, y_train_inter, y_test_inter),
        'Stat': (X_train_stat, X_test_stat, y_train_stat, y_test_stat),
    }

    results = {}
    for name, (X_tr, X_te, y_tr, y_te) in models.items():
        print(f"\n[Features={name}] Обучение...")

        # Конвертируем в тензоры
        X_tr_tensor = torch.tensor(X_tr, dtype=torch.float32)
        y_tr_tensor = torch.tensor(y_tr, dtype=torch.float32).view(-1, 1)
        X_te_tensor = torch.tensor(X_te, dtype=torch.float32)
        y_te_tensor = torch.tensor(y_te, dtype=torch.float32).view(-1, 1)

        # DataLoader
        loader = DataLoader(torch.utils.data.TensorDataset(X_tr_tensor, y_tr_tensor), batch_size=32, shuffle=True)

        # Обучаем модель
        model = LinearRegression(in_features=X_tr.shape[1])
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.01)

        for epoch in range(1, 31):
            model.train()
            total_loss = 0
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                y_pred = model(X_batch)
                loss = criterion(y_pred, y_batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

        # Тест
        model.eval()
        with torch.no_grad():
            y_pred = model(X_te_tensor)
        mse = ((y_pred - y_te_tensor) ** 2).mean().item()
        results[name] = {'MSE': mse}

        print(f"  MSE: {mse:.4f}")

    # Сравнение MSE
    plot_feature_engineering(results, 'Feature Engineering', 'feature_engineering_mse.png')


# ——— 3.3 Эксперименты с реальными датасетами ———

def experiment_real_datasets():
    """Обучает модели на реальных датасетах."""
    print("\n" + "=" * 60)
    print("Эксперимент 3.3: Реальные датасеты")
    print("=" * 60)

    datasets = {
        'diabetes': ('data/diabetes.csv', 'target', 'regression'),
        'iris': ('data/iris.csv', 'target', 'classification'),
        'wine': ('data/wine.csv', 'target', 'classification'),
        'breast_cancer': ('data/breast_cancer.csv', 'target', 'classification'),
        'digits': ('data/digits.csv', 'target', 'classification'),
    }

    for name, (path, target_col, task_type) in datasets.items():
        print(f"\n{name.upper()} ({task_type})")
        
        try:
            dataset = CustomDataset(path, target_col, task_type=task_type)
            train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
            test_data = dataset.get_test_data()

            if task_type == 'regression':
                model_class = LinearRegression
                train_func = train_and_evaluate_regression
            else:  # classification
                
                model_class = LogisticRegression
                train_func = train_and_evaluate_classification

            train_losses, val_metrics = train_func(
                model_class,
                train_loader,
                test_data,
                lr=0.01,
                optimizer_name='Adam',
                max_epochs=30
            )

            metric_name = 'MSE' if task_type == 'regression' else 'Accuracy'
            final_metric = val_metrics[-1]
            print(f"  Final {metric_name}: {final_metric:.4f}")

        except Exception as e:
            print(f"  ⚠️ Ошибка: {e}")


# ——— Запуск ———

if __name__ == "__main__":
    print("Запуск экспериментов...\n")

    # Создаём папку plots, если её нет
    os.makedirs('plots', exist_ok=True)

    # 3.1
    experiment_hyperparameters()

    # 3.2
    experiment_feature_engineering()

    experiment_real_datasets()