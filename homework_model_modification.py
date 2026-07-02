import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from sklearn.metrics import roc_auc_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

class LinearRegression(nn.Module):
    def __init__(self, in_features, alpha_l1=0.0, alpha_l2=0.0):
        super().__init__()
        self.linear = nn.Linear(in_features, 1)
        self.alpha_l1 = alpha_l1
        self.alpha_l2 = alpha_l2

    def forward(self, x):
        return self.linear(x)

    def regularization_loss(self):
        l1 = 0.0
        l2 = 0.0
        
        for param in self.parameters():
            l1 += torch.abs(param).sum()   # L1: сумма модулей
            l2 += param.pow(2).sum()       # L2: сумма квадратов
        
        return self.alpha_l1 * l1 + self.alpha_l2 * l2
    
    def MSE_metric(self, y_true, y_pred):
        """Метрики"""
        mse = ((y_pred - y_true) ** 2).mean().item()
        return {'MSE': mse}

class LogisticRegression(nn.Module):
    def __init__(self, in_features, n_classes=3):
        super().__init__()
        self.linear = nn.Linear(in_features, n_classes)
        self.n_classes = n_classes

    def forward(self, x):
        return self.linear(x)

    def precision_recall_f1(self, y_true, y_pred):
        """
        Метрики precision, recall, F1 для многоклассовой классификации.
        """
        metrics = {}
        for c in range(self.n_classes):
            tp = ((y_pred == c) & (y_true == c)).sum().float()
            fp = ((y_pred == c) & (y_true != c)).sum().float()
            fn = ((y_pred != c) & (y_true == c)).sum().float()
            
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            
            metrics[f'class_{c}'] = {
                'precision': precision.item(),
                'recall': recall.item(),
                'f1': f1.item()
            }
        return metrics
    
    def plot_confusion_matrix(self, y_true, y_pred, classes=None):
        """Метод визуализации confusion matrix."""
        y_true_np = y_true.numpy()
        y_pred_np = y_pred.numpy()
        
        if classes is None:
            classes = [str(i) for i in range(self.n_classes)]
        
        cm = confusion_matrix(y_true_np, y_pred_np)
        
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=classes, yticklabels=classes)
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Confusion Matrix')
        plt.show()

    def compute_auc(self, y_true, y_pred_prob):
        """Метод для ROC-AUC."""
        if self.n_classes == 2:
            return roc_auc_score(y_true.numpy(), y_pred_prob[:, 1].detach().numpy())
        else:
            return roc_auc_score(y_true.numpy(), y_pred_prob.numpy(), multi_class='ovr')

    def compute_accuracy(self, y_true, y_pred):
        """Метод для accuracy."""
        return accuracy_score(y_true.numpy(), y_pred.numpy())
    

def train_linear_regression(csv_path, target_col):
    """Обучение линейной регрессии на CSV-датасете."""
    from homework_datasets import CustomDataset

    print(f"\n{'='*60}")
    print(f"Обучение линейной регрессии на {csv_path}")
    print('='*60)

    # Загружаем датасет
    dataset = CustomDataset(csv_path, target_col, task_type='regression')
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

    # Создаём модель
    model = LinearRegression(in_features=dataset.X_train.shape[1], alpha_l1=0.01, alpha_l2=0.01)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # Обучение
    best_loss = float('inf')
    patience = 10
    wait = 0

    for epoch in range(1, 101):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch) + model.regularization_loss()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        if avg_loss < best_loss:
            best_loss = avg_loss
            wait = 0
            torch.save(model.state_dict(), 'models/linear_best.pth')
            print(f"Epoch {epoch:3d}: loss={avg_loss:.4f}")
        else:
            wait += 1
            print(f"Epoch {epoch:3d}: loss={avg_loss:.4f} (wait {wait}/{patience})")
            if wait >= patience:
                print("Early stopping")
                break

    # Загрузка лучшей модели и тестирование
    model.load_state_dict(torch.load('models/linear_best.pth', weights_only=False))
    model.eval()

    X_test, y_test = dataset.get_test_data()
    with torch.no_grad():
        y_pred = model(X_test)

    if hasattr(dataset, 'scaler_y'):
        metrics_pred = dataset.scaler_y.inverse_transform(y_pred.numpy())
        metrics_true = dataset.scaler_y.inverse_transform(y_test.numpy())
    else:
        metrics_pred = y_pred.numpy()
        metrics_true = y_test.numpy()

    metrics = model.MSE_metric(torch.tensor(metrics_true), torch.tensor(metrics_pred))
    print(f"\nТестовые метрики: MSE = {metrics['MSE']:.4f}")

    return model, metrics


def train_logistic_regression(csv_path, target_col):
    """Обучение логистической регрессии на CSV-датасете."""
    from homework_datasets import CustomDataset

    print(f"\n{'='*60}")
    print(f"Обучение логистической регрессии на {csv_path}")
    print('='*60)

    # Загружаем датасет
    dataset = CustomDataset(csv_path, target_col, task_type='classification')
    n_classes = len(dataset.label_encoder.classes_)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

    # Создаём модель
    model = LogisticRegression(in_features=dataset.X_train.shape[1], n_classes=n_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # Обучение
    best_acc = 0.0
    patience = 10
    wait = 0

    for epoch in range(1, 101):
        model.train()
        total_loss = 0
        total_correct = 0
        total_samples = 0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            y_pred = logits.argmax(dim=1)
            total_correct += (y_pred == y_batch).sum().item()
            total_samples += y_batch.size(0)

        avg_loss = total_loss / len(train_loader)
        avg_acc = total_correct / total_samples

        if avg_acc > best_acc:
            best_acc = avg_acc
            wait = 0
            torch.save(model.state_dict(), 'models/logistic_best.pth')
            print(f"Epoch {epoch:3d}: loss={avg_loss:.4f}, acc={avg_acc:.4f}")
        else:
            wait += 1
            print(f"Epoch {epoch:3d}: loss={avg_loss:.4f}, acc={avg_acc:.4f} (wait {wait}/{patience})")
            if wait >= patience:
                print("Early stopping")
                break

    # Загрузка лучшей модели и тестирование
    model.load_state_dict(torch.load('models/logistic_best.pth', weights_only=False))
    model.eval()

    X_test, y_test = dataset.get_test_data()
    logits = model(X_test)
    y_pred_prob = torch.softmax(logits, dim=1)
    y_pred_labels = y_pred_prob.argmax(dim=1)

    # Метрики
    print("Метрики: ")
    print(f"accuracy: {model.compute_accuracy(y_test, y_pred_labels):.4f}")

    metrics = model.precision_recall_f1(y_test, y_pred_labels)
    for c in range(n_classes):
        print(f"Класс {c}: precision={metrics[f'class_{c}']['precision']:.2f}, "
              f"recall={metrics[f'class_{c}']['recall']:.2f}, "
              f"F1={metrics[f'class_{c}']['f1']:.2f}")

    auc = model.compute_auc(y_test, y_pred_prob)
    print(f"ROC-AUC: {auc:.4f}")

    # confusion matrix
    classes = dataset.label_encoder.classes_ if n_classes <= 2 else None
    model.plot_confusion_matrix(y_test, y_pred_labels, classes=classes)

    return model, metrics

if __name__ == "__main__":
    try:
        train_linear_regression('data/regression.csv', 'target')
    except FileNotFoundError:
        print("FileNotFoundError")

    try:
        train_logistic_regression('data/classification.csv', 'target')
    except FileNotFoundError:
        print("FileNotFoundError")