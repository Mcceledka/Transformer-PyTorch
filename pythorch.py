import torch
import torch.nn as nn

# Разбивка текста на отдельные слова
text = "Я люблю играть очень сильно"
words = text.split()
start_index = 0
vocab = {}

ids = []

# Токенизация слов с уникальным ID
for word in words:
    if word not in vocab:
        vocab[word] = start_index
        start_index += 1
    ids.append(vocab[word])

# Создание Embedding'a (превращаем ID токенов в векторы смысла)
embedding = nn.Embedding(num_embeddings=len(ids), embedding_dim=4)
token_ids = torch.tensor(ids)
vectors = embedding(token_ids)

# Позиционная токенезация (Добавляем информацию о порядке слов в предложении)
pos_embedding = nn.Embedding(num_embeddings=10, embedding_dim=4)
positions = torch.arange(len(ids))
final_vectors = vectors + pos_embedding(positions)

# Механезм внимания 
attention = nn.MultiheadAttention(embed_dim=4, num_heads=1, batch_first=True)

# Подгатавливаем наши векторы (добавляем размер батча)
input_vectors = final_vectors.unsqueeze(0)

# Подставляем наши входные вектора в механизм внимания (что то типо query, key, value)
attn_ouput, attn_weights = attention(input_vectors, input_vectors, input_vectors)

# Выводим наши веса (кто на кого обратил внимание, ну типо внимание в виде вектора) и выходные данные
print(attn_weights)
print(attn_ouput)
