"""Dropout is active in training mode and disabled for evaluation."""
import torch
from torch import nn
m=nn.Sequential(nn.Linear(8,32),nn.ReLU(),nn.Dropout(.3),nn.Linear(32,2))
x=torch.randn(4,8)
m.train(); print("train",m(x))
m.eval(); print("eval",m(x))
