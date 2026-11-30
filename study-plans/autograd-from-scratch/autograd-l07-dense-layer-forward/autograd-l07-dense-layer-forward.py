import torch
def dense_layer_forward(inputs: torch.Tensor, weight_matrix: torch.Tensor, biases: torch.Tensor, nonlinear: bool) -> torch.Tensor:
    """
    Returns an output vector in neuron order, preserving input dtype and device.
    """
    a=torch.matmul(weight_matrix,inputs)
    print(a)
    sum2=torch.add(a,biases)
    if nonlinear:
        return torch.tanh(sum2)
    return sum2
    pass
