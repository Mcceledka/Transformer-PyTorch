import torch
import torch.nn as nn

text = 'я люблю играть'

words = text.split()

start_index = 0

vocab = {
    
}

for word in words:
    if word not in vocab:
        vocab[word] = start_index
        start_index += 1

embedding = nn.Embedding(num_embeddings=3, embedding_dim=4)
token_ids = torch.tensor([0,1,2])

vectors = embedding(token_ids)

pos_embedding = nn.Embedding(num_embeddings=10, embedding_dim=4)
positions = torch.tensor([0,1,2])

final_vectors = vectors + pos_embedding(positions)

attention = nn.MultiheadAttention(embed_dim=4, num_heads=1, batch_first=True)

input_vectors = final_vectors.unsqueeze(0)
attn_outputs, attn_weights = attention(input_vectors, input_vectors, input_vectors)


print(attn_weights)
print(attn_outputs)