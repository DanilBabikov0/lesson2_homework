import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split


class CustomDataset(Dataset):
    def __init__(self, csv_path, target_col, task_type='auto', test_size=0.2, random_state=42):
        """
        Args:
            csv_path: путь к CSV файлу
            target_col: название целевой колонки
            task_type: 'regression', 'classification', или 'auto'
            test_size: размер тестовой выборки
            random_state: random seed
        """
        # Загрузка данных
        self.df = pd.read_csv(csv_path)
        self.df = self.df.dropna()

        # Выделяем X и y
        X = self.df.drop(columns=[target_col])
        y = self.df[target_col]

        # Авто-определение типа задачи
        if task_type == 'auto':
            n_classes = len(y.unique())
            self.task_type = 'regression' if n_classes > 20 else 'classification'
            print(f"Авто-определение: задача {self.task_type} ({n_classes} классов)")
        else:
            self.task_type = task_type

        # Предобработка X и y
        self.preprocess_X(X)
        y = self.preprocess_y(y)

        # Разделение на train/test
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, y, test_size=test_size, random_state=random_state,
            stratify=y if self.task_type == 'classification' else None
        )

    def preprocess_X(self, X):
        """Предобработка признаков: нормализация числовых, one-hot для категориальных."""
        # Определяем типы признаков
        self.categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        self.numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

        # One-Hot encoding
        X_encoded = X.copy()
        if self.categorical_cols:
            X_encoded = pd.get_dummies(X_encoded, columns=self.categorical_cols, drop_first=True)

        # Нормализация числовых признаков
        self.scaler_X = StandardScaler()
        X_normalized = self.scaler_X.fit_transform(X_encoded)

        self.X = torch.tensor(X_normalized, dtype=torch.float32)

    def preprocess_y(self, y):
        """Предобработка целевой переменной."""
        if self.task_type == 'classification':
            # Кодируем метки
            self.label_encoder = LabelEncoder()
            y_encoded = self.label_encoder.fit_transform(y)
            return torch.tensor(y_encoded, dtype=torch.long)
        else:  # regression
            # Используем отдельный scaler для y!
            self.scaler_y = StandardScaler()
            y_normalized = self.scaler_y.fit_transform(y.values.reshape(-1, 1))
            return torch.tensor(y_normalized, dtype=torch.float32)

    def __len__(self):
        return len(self.X_train)

    def __getitem__(self, idx):
        return self.X_train[idx], self.y_train[idx]

    def get_test_data(self):
        return self.X_test, self.y_test