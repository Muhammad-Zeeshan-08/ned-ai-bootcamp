"""Save weights together with the model configuration."""
from pathlib import Path
import torch
from torch import nn
m=nn.Linear(4,2)
path=Path("chapter2-checkpoint.pt")
torch.save({"state_dict":m.state_dict(),"input_features":4,"classes":2},path)
saved=torch.load(path,map_location="cpu",weights_only=True)
restored=nn.Linear(saved["input_features"],saved["classes"])
restored.load_state_dict(saved["state_dict"])
print(restored)
