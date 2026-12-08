import torch
import torch.nn as nn

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.ReLU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )

    # Метод конвеера, который дает инструкцию для работы с векторами
    def forward(self, x):
        # 1. Сначала мы сохраняем исходный X для Skip Connections
        source_x = x
        
        seq_len = x.shape[1]
        
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        
        # 2. Attention (механизм внимания). Передаем не исходный x три раза (query, key, value)
        attn_out, _ = self.attention(x, x, x, attn_mask=mask, need_weights=False)
        
        # 3. Skip Connection + первый слой нормализации
        x = self.norm1(source_x + attn_out)
        
        # 4. Сохраняем результат перед Feed-Forward-Network
        result = x
        
        # 5. Пропускаем через FFN
        ffn_result = self.ffn(result)
        
        # 6. Skip Connections + второй слой нормализации
        # (используем self.norm2!)
        final_x = self.norm2(result + ffn_result)
        
        # Возвращаем финальный результат
        return final_x

class MiniGPT(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(100, embed_dim)
        self.transformer = TransformerBlock(embed_dim, num_heads)
        self.lm_head = nn.Linear(embed_dim, vocab_size)
    
    def forward(self, x):
        x = self.embedding(x)
        positions = torch.arange(x.shape[1])
        x = x + self.pos_embedding(positions)
        x = self.transformer(x)
        output = self.lm_head(x)
        return output
        
tokens = torch.tensor([[0,1,2,3,4]])

X_train = tokens[:, :-1] # Что за странный индекс [:, :-1]

Y_train = tokens[:, 1:] # Тоже странный индекс [:, 1:]

model = MiniGPT(vocab_size=10, embed_dim=4, num_heads=1)

loss_fn = nn.CrossEntropyLoss()

optimiser = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(100):
    optimiser.zero_grad()
    predictions = model(X_train)
    loss = loss_fn(predictions.transpose(1,2), Y_train)
    loss.backward()
    optimiser.step()
    
    if epoch % 10 == 0:
        print(f'Эпоха: {epoch}, loss: {loss.item():.4f}')

print("\n--- Генерация текста! ---")

# Начинаем с токена 0
input_seq = torch.tensor([[0]])

# Генерируем 5 новых слов подряд
with torch.no_grad():
    for _ in range(5):
        # 1. Модель делает предсказание для текущей последовательности
        logits = model(input_seq)
        
        # 2. Берем предсказание для ПОСЛЕДНЕГО слова в последовательности
        last_logits = logits[0, -1]
        
        # 3. Выбираем самое вероятное следующее слово
        next_token = torch.argmax(last_logits).item()
        
        # 4. Приклеиваем новое слово к нашей последовательности
        # .cat склеивает тензоры
        input_seq = torch.cat([input_seq, torch.tensor([[next_token]])], dim=1)
        
        print(f"Сгенерированное слово: {next_token}")

print("Итоговая последовательность:", input_seq.tolist())