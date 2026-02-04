import torch
import torch.nn as nn

class PINN(nn.Module):
    def __init__(self, layers=[2, 20, 20, 20, 20, 1]):
        super(PINN, self).__init__()
        self.depth = len(layers) - 1
        self.activation = nn.Tanh()
        
        layer_list = []
        for i in range(self.depth):
            layer_list.append(nn.Linear(layers[i], layers[i+1]))
            if i < self.depth - 1:
                layer_list.append(self.activation)
        
        self.main = nn.Sequential(*layer_list)
        
        # Initialize weights using Xavier/Glorot (good for PINNs)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, t):
        # Concatenate x and t to form input (N, 2)
        inputs = torch.cat([x, t], dim=1)
        return self.main(inputs)