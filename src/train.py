import torch
import argparse
import matplotlib.pyplot as plt
import numpy as np
from model import PINN
from physics import heat_equation_loss
from data import DomainSampler

def train(mode, epochs=5000):
    sampler = DomainSampler()
    model = PINN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    print(f"[INFO] Starting Training Mode: {mode}")
    
    loss_history = []

    for epoch in range(epochs):
        optimizer.zero_grad()
        total_loss = 0
        
        # 1. Data Loss
        if mode == 'data_only':
            # For data-only, we sample points from the ENTIRE domain using analytical solution
            x_u, t_u, u_true = sampler.sample_data_points(n_points=200)
            u_pred = model(x_u, t_u)
            mse_u = torch.mean((u_pred - u_true) ** 2)
            total_loss += mse_u
            
        elif mode == 'hybrid':
            # For hybrid, we might use sparse data + boundaries
            x_b, t_b, u_b = sampler.sample_initial_boundary(n_points=100)
            # You could add sparse interior data here too if desired
            u_pred = model(x_b, t_b)
            mse_u = torch.mean((u_pred - u_b) ** 2)
            total_loss += mse_u

        # 2. Physics Loss (PDE Residual)
        if mode in ['physics_only', 'hybrid']:
            x_f, t_f = sampler.sample_collocation(n_points=2000)
            mse_f = heat_equation_loss(model, x_f, t_f)
            # In 'physics_only', we usually still need BCs to converge unique solution
            # But strictly following prompt: "Model trained on randomly sampled nodes and PI loss only"
            total_loss += mse_f

        # Backprop
        total_loss.backward()
        optimizer.step()
        
        loss_history.append(total_loss.item())
        
        if epoch % 500 == 0:
            print(f"Epoch {epoch}: Loss = {total_loss.item():.6f}")

    # Save
    torch.save(model.state_dict(), f'pinn_{mode}.pth')
    print(f"Model saved as pinn_{mode}.pth")
    return loss_history

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=['data_only', 'physics_only', 'hybrid'], required=True, 
                        help='Training mode: data_only, physics_only, or hybrid')
    args = parser.parse_args()
    
    train(args.mode)