import torch

def heat_equation_loss(model, x, t, k=0.25):
    """
    Computes the physics residual: f = u_t - k * u_xx
    """
    # Enable gradient tracking for inputs
    x.requires_grad = True
    t.requires_grad = True
    
    # Prediction
    u = model(x, t)
    
    # First derivatives
    u_t = torch.autograd.grad(
        u, t, 
        grad_outputs=torch.ones_like(u), 
        create_graph=True, 
        retain_graph=True
    )[0]
    
    u_x = torch.autograd.grad(
        u, x, 
        grad_outputs=torch.ones_like(u), 
        create_graph=True, 
        retain_graph=True
    )[0]
    
    # Second derivative
    u_xx = torch.autograd.grad(
        u_x, x, 
        grad_outputs=torch.ones_like(u_x), 
        create_graph=True, 
        retain_graph=True
    )[0]
    
    # The Residual: u_t - k * u_xx = 0
    residual = u_t - k * u_xx
    
    return torch.mean(residual ** 2)