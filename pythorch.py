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

ffn = nn.Sequential(
    nn.Linear(4, 16), # расширяем вектор с 4 до 16 (даем место для размышленийй нейронки), проще говоря увеличиваем кол-во размышлений с 4 до 16
    # например в том же чат гпт или другой нейронке там может быть расширение с 4096 до умопосрамительных 16384
    
    nn.ReLU(), # Это уже непостредственно функция активации, она добавляет нейросети нелинейность
    # По сути nn.ReLU() -> это фильтр плохих идей, что то типо простой функции которая если видит что число отрицательное, то превращает его
    # в 0, а если число положительное то добавляет ее в сеть.
    
    nn.Linear(16, 4), # обратно сжимаем вектор до 4 с 16 (чтобы совпадало с изначальным размером)
    # Посе отсеивания плохих идей и добавления хороших мы обратно сжимаем вектор до своего изначального размера
)

# А теперь пропускаем через FFN (Feed-Forward-Network) наши векторы

ffn_output = ffn(attn_ouput)

# Выводим наши веса (кто на кого обратил внимание, ну типо внимание в виде вектора) и выходные данные
print(attn_weights)
print()
print(attn_ouput)

print()
# Результат уже после Feed-Forward-Network 
print(ffn_output)
