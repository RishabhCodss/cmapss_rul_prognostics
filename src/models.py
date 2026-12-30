import torch
import torch.nn as nn

class GRUModel(nn.Module) :
  def __init__(
      self,
      input_size,
      hidden_size =64,
      num_layers = 2,
      gru_dropout = 0.5,
      head_dropout = 0.5):

    super().__init__()
    self.gru = nn.GRU (
        input_size = input_size,
        hidden_size = hidden_size,
        num_layers = num_layers,
        dropout = gru_dropout,
        batch_first = True
        )

    self.head = nn.Sequential (
        nn.Linear(hidden_size, 32),
        nn.ELU(alpha =  0.1),
        nn.Dropout(p= head_dropout),
        nn.Linear(32, 1)
        )

  def forward (self,x):
    out, _ = self.gru (x) 
    last_step = out[ :, -1, :] 
    return self.head(last_step) 
