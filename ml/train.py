import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model import UNet1D, get_device
from dataset import LaserPulseDataset

def train():
    device = get_device()
    print(f"Using device: {device}")

    # Hyperparameters
    batch_size = 16
    epochs = 5
    learning_rate = 1e-3

    # Dataset and DataLoader
    print("Generating synthetic dataset (this involves physics simulation)...")
    train_dataset = LaserPulseDataset(num_samples=1000)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Model, Loss, Optimizer
    model = UNet1D().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print("Starting training loop...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for batch_idx, (x, E, dt, y) in enumerate(train_loader):
            # Move to device
            x = x.to(device)
            E = E.to(device)
            dt = dt.to(device)
            y = y.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            pred = model(x, E, dt)
            
            # Loss and backprop
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {running_loss/len(train_loader):.6f}")

    print("Saving model weights...")
    torch.save(model.state_dict(), "unet_awg_seed.pth")
    print("Training complete.")

if __name__ == '__main__':
    train()
