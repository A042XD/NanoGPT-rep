import torch
import torch.nn as nn
from torch.nn import functional as F
import time

device = 'cuda' if torch.cuda.is_available() else 'cpu'
train_val_ratio = 0.9
batch_num = 256
batch_size = 1
epochs = 10000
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
data = torch.tensor(encoder(text), dtype=torch.long, device=device)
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

class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
        
    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
model = BigramLanguageModel()
m = model.to(device)

optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3)
for step in range(epochs):
    xb, yb = get_batch('train')
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if step % 200 == 0:
        print(f"epoch {step}, loss: {loss.item()}")
idx = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decoder(m.generate(idx, 10000)[0].tolist()))