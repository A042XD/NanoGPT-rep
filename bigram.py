import torch
import torch.nn as nn
from torch.nn import functional as F
import time

device = 'cuda' if torch.cuda.is_available() else 'cpu'
train_val_ratio = 0.9
batch_num = 4
batch_size = 8
torch.manual_seed(114514)

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()
characters = sorted(list(set(text)))
vocab_size = len(characters)
stoi = {s: i for i, s in enumerate(characters)}
itos = ''.join(characters)
encoder = lambda s: [stoi[i] for i in s]
decoder = lambda s: ''.join([itos[i] for i in s])
train_index = int(len(text) * 0.9)
data = torch.Tensor(encoder(text))
train_data = data[:train_index]
val_data = data[train_index:]

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ind = torch.randint(len(data) - batch_size, (batch_num, ))
    x = torch.stack([data[i: i + batch_size] for i in ind])
    y = torch.stack([data[i + 1: i + batch_size + 1] for i in ind])
    x, y = x.to(device), y.to(device)
    return x, y
xb, yb = get_batch('train')
print(xb, yb)

class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Embedding(vocab_size, vocab_size)
    def forward(self):
        pass

model = BigramLanguageModel()
m = model.to(device)
    
