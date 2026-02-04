import torch
import numpy as np

class DomainSampler:
    def __init__(self, k=0.25, x_range=[0, 1], t_range=[0, 1]):
        self.k = k
        self.x_min, self.x_max = x_range
        self.t_min, self.t_max = t_range

    def get_analytical_solution(self, x, t):
        """
        Calculates the exact solution u(x,t) = 100 * exp(-k * pi^2 * t) * sin(pi * x)
        Used to generate 'Ground Truth' data for training or validation.
        """
        # Convert to numpy if tensors passed in, for safer math operations
        if torch.is_tensor(x): x = x.detach().cpu().numpy()
        if torch.is_tensor(t): t = t.detach().cpu().numpy()
        
        u = 100 * np.exp(-self.k * (np.pi**2) * t) * np.sin(np.pi * x)
        return torch.tensor(u, dtype=torch.float32)

    def sample_collocation(self, n_points=10000):
        """
        Random (x, t) points inside the domain. 
        Used for Physics Loss (checking the PDE residual).
        """
        x = torch.FloatTensor(n_points, 1).uniform_(self.x_min, self.x_max)
        t = torch.FloatTensor(n_points, 1).uniform_(self.t_min, self.t_max)
        return x, t

    def sample_data_points(self, n_points=500):
        """
        Generates (x, t, u) tuples from the Analytical Solution.
        Used for the 'Data-Driven' training mode (Mode 1).
        """
        # Random points inside the domain
        x = torch.FloatTensor(n_points, 1).uniform_(self.x_min, self.x_max)
        t = torch.FloatTensor(n_points, 1).uniform_(self.t_min, self.t_max)
        
        # Get the 'Ground Truth' label for these points
        u = self.get_analytical_solution(x, t)
        
        return x, t, u

    def sample_initial_boundary(self, n_points=200):
        """
        Generates points specifically on the borders (t=0, x=0, x=1).
        Used for enforcing BCs/ICs in PINN mode.
        """
        # IC: t=0
        x_ic = torch.FloatTensor(n_points, 1).uniform_(self.x_min, self.x_max)
        t_ic = torch.zeros_like(x_ic)
        u_ic = 100 * torch.sin(np.pi * x_ic)
        
        # BC: x=0 and x=1
        t_bc = torch.FloatTensor(n_points // 2, 1).uniform_(self.t_min, self.t_max)
        x_bc1 = torch.zeros_like(t_bc)
        x_bc2 = torch.ones_like(t_bc)
        u_bc = torch.zeros_like(t_bc)
        
        x = torch.cat([x_ic, x_bc1, x_bc2])
        t = torch.cat([t_ic, t_bc, t_bc])
        u = torch.cat([u_ic, u_bc, u_bc])
        
        return x, t, u