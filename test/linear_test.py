import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))


from my_torch import Tensor
from my_torch.nn import Linear

# Créer une couche
linear = Linear(in_features=3, out_features=2)

# Input: batch de 4 exemples, 3 features
x = Tensor([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
    [7.0, 8.0, 9.0],
    [10.0, 11.0, 12.0]
])
print(f"x.shape = {x.shape}")
# x.shape = (4, 3)

# Forward
y = linear(x)
print(f"y.shape = {y.shape}")
# y.shape = (4, 2)

# Backward (simule un gradient qui vient de la loss)
grad_output = Tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
grad_input = linear.backward(grad_output)

print(f"grad_input.shape = {grad_input.shape}")
# grad_input.shape = (4, 3)

print(f"weight.grad.shape = {linear._parameters['weight'].grad.shape}")
# weight.grad.shape = (2, 3)

print(f"bias.grad.shape = {linear._parameters['bias'].grad.shape}")
# bias.grad.shape = (2,)