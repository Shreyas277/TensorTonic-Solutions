import torch
import numpy as np
def neuron_forward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor) -> tuple:
    """
    Returns a tuple of scalar tensors: preactivation and tanh output.
    """
    a=np.dot(inputs,weights) + bias
    return (a,np.tanh(a))
    pass
