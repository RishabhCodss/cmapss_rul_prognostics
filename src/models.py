import torch
import torch.nn as nn
import numpy as np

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

def train_and_test (model, train_loader, val_loader, test_loader, epochs, loss_fn, lr = 1e-3, weight_decay = 1e-4):
    model = model.to(device)
    print(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr = lr, weight_decay= weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau (optimizer, mode = 'min', factor = 0.5, patience = 4)
    callback = EarlyStopping(patience=15, min_delta=0.01)

    for epoch in range (epochs):
        # Training
        model.train()
        train_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            y_pred = model(x_batch).squeeze(-1)
            loss = loss_fn(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        traintest_loss = 0.0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                y_pred = model(x_batch).squeeze(-1)
                val_loss += loss_fn(y_pred, y_batch).item()
            val_loss /= len(val_loader)

            for x_batch, y_batch in train_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                y_pred = model(x_batch).squeeze(-1)
                traintest_loss += loss_fn(y_pred, y_batch).item()
            traintest_loss /= len(train_loader)

        scheduler.step(val_loss)
        callback(val_loss, model, optimizer)
        

        if epoch % 10 == 0 or epoch == 1:
            print(f" Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss:.3f} | Val Loss: {val_loss:.3f} | TrainTest Loss: {traintest_loss:.3f} ")

        if callback.early_stop:
            print(f"Early stopping triggered at epoch {epoch:02d} (Best Val Loss: {callback.best_loss:.3f})")
            break

    #Testing our model
    model.load_state_dict(callback.best_weights)
    model.eval()
    y_preds, y_true =[], []
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            y_pred = model(x_batch).squeeze(-1)
            y_preds.append (y_pred.cpu().numpy())
            y_true.append (y_batch.cpu().numpy())

    y_preds = np.concatenate(y_preds)
    y_true = np.concatenate(y_true)

    r2 = r2_score(y_true, y_preds)
    rmse = float(np.sqrt(np.mean((y_true - y_preds) ** 2)))
    nasa = nasa_score(y_true, y_preds)

    return {"RMSE": rmse, "R2": r2, "NASA_Score": nasa}, y_preds, y_true, model, optimizer, callback.best_weights, callback.best_optimizer_state