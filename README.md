# Physics-Informed Neural Network (PINN) for Heat Diffusion 🔥

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-1.x-red)
![Science](https://img.shields.io/badge/AI-For%20Science-green)

## 📖 Overview
This repository implements a Physics-Informed Neural Network (PINN) to solve the 1D Heat Equation:

$$\frac{\partial u}{\partial t} = k \frac{\partial^2 u}{\partial x^2}$$

where $k=0.25$. This project investigates the efficacy of incorporating physical laws into the loss function compared to purely data-driven approaches.

## 🧪 Experiments
The repository supports three experimental modes, corresponding to the thesis task requirements:

1.  **Data-Driven Only (`data_only`):** Trained solely on Initial and Boundary conditions using RMSE loss.
2.  **Physics-Driven Only (`physics_only`):** Trained by minimizing the PDE residual on random collocation points.
3.  **Hybrid (`hybrid`):** Combines sparse data supervision with PDE constraints (The PINN approach).

## 📂 Project Structure
```text
pinn-heat-diffusion/
├── src/
│   ├── model.py        # MLP Architecture (tanh activation)
│   ├── physics.py      # Autograd implementation of Heat Equation
│   ├── data.py         # Sampling logic for Domain & Boundaries
│   └── train.py        # Training loop
├── requirements.txt
└── README.md
```
## 🚀 How to Run
1. **Install Dependencies:**
```bash
    pip install -r requirements.txt
```
2. **Run Experiements:**
You can select the mode via the command line argument:
```bash
   python src/train.py --mode data_only
   python src/train.py --mode physics_only
   python src/train.py --mode hybrid
```
## 📊 Methodology
- **Model Architecture:** 5-layer MLP with 20 neurons per layer.
- **Activation Function:** Hyperbolic Tangent (tanh).
- **Optimizer:** Adam with a learning rate of 0.001.
- **Weight Initialization:** Xavier Normal (critical for gradient propagation in PINNs).
- **Physics Loss:** Calculated via Automatic Differentiation (`torch.autograd`).

## 📜 Credits
Implementation by Abhiram Radha Krishna, based on the Master Thesis task for IAS-9 FZJ.