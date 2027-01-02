import torch
import torch.nn as nn
import math
from typing import List


class Solution:

    def xavier_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        torch.manual_seed(0)
        std=math.sqrt(2.0/(fan_in+fan_out))
        weights=torch.randn(fan_out,fan_in)*std
        return torch.round(weights*10000).div(10000).tolist()
    def kaiming_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        torch.manual_seed(0)
        std=math.sqrt(2.0/fan_in)
        weights=torch.randn(fan_out,fan_in)*std
        return torch.round(weights*10000).div(10000).tolist()
    def check_activations(self, num_layers: int, input_dim: int, hidden_dim: int, init_type: str) -> List[float]:
        torch.manual_seed(0)
        if init_type=="xevier":
            std=math.sqrt(2.0/(input_dim+hidden_dim))
        elif init_type=="kaiming":
            std=math.sqrt(2.0/input_dim)
        else:
            std=1.0
        weights=[]
        for i in range(num_layers):
            if i==0:
                in_dim=input_dim
            else:
                in_dim=hidden_dim
            if init_type == "xavier" and i > 0:
                std = math.sqrt(2.0 / (hidden_dim + hidden_dim))
            elif init_type == "kaiming" and i > 0:
                std = math.sqrt(2.0 / hidden_dim)
            W = torch.randn(hidden_dim, in_dim) * std
            weights.append(W)
        x = torch.randn(1, input_dim)
        results = []
        for W in weights:
            x = torch.relu(x @ W.T)
            results.append(round(x.std().item(), 2))
        return results

                
