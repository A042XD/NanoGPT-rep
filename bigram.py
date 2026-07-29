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
    data = f.read()
train_index = int(len(data) * 0.9)
train_data = data[:train_index]
val_data = data[train_index:]
def get_batch(split):
    data = train_data if split == 'train' else val_data
    ind = torch.randint(len(data) - batch_size, (batch_num, ))
    x = torch.get()

class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
    
