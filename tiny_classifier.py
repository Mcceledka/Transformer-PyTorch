import torch
import torch.nn as nn

class TinyClassifier(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, input_size * 2)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(input_size * 2, 1)
        
    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x

class DeepClassifier(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, input_size * 2)
        self.layer2 = nn.Linear(input_size * 2, input_size * 2)
        self.layer3 = nn.Linear(input_size * 2, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        x = self.relu(x)
        x = self.layer3(x)
        
        return x
            
        
# Проверка классов
model = TinyClassifier(4)
model2 = DeepClassifier(4)
dummy_data = torch.randn(1, 4)
result = model(dummy_data)
result2 = model2(dummy_data)

X_train = torch.randn(4, 4)
Y_train = torch.tensor([[1.0], [0.0], [1.0], [0.0]]) # Правильные ответы для каждого примера

# Функция потерь Loss и Оптимизатор
loss_fn = nn.BCEWithLogitsLoss()
optimiser = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(5000): # 100 раз проходим по данным (100 эпох)
    optimiser.zero_grad() # Обязательно очищаем старые градиенты, если бы мы не очищали то можно сравнить с тем как писать на доске, с которой не стерли прошлые записи (градиенты накапливаются)
    prediction = model(X_train) # Прямой проход (проще говоря сеть делает предсказание)
    loss = loss_fn(prediction, Y_train) # считаем ошибку (потери)
    loss.backward() # Обратный проход (pytorch считает производные)
    optimiser.step() # Оптимайзер (Адам) обновляет веса
    
    # Выводим ошибку каждые 10 эпох
    if epoch % 10 == 0:
        print(f"Эпоха: {epoch}, Ошибка (Loss): {loss.item():.4f}")
    

