import torch

def scalar_neuron_module(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, nonlinear: bool) -> torch.Tensor:
    """
    Returns a scalar tensor preserving the input dtype and device.
    """
    #output=torch.add(bias,torch.matmul(weights,inputs))
    output=torch.dot(weights,inputs) + bias
    if nonlinear:
        return torch.tanh(output)
    return output #torch.add(bias,torch.matmul(weights,inputs))
    pass
