import math

import torch
from torch import nn


import math

import torch



class RobustLearnConv2d(torch.nn.Module):
    """
    Custom implementation of 2D convolutional layer

    :param in_channels: number of input channels
    :param out_channels: number of output channels
    :param kernel_size: size of the kernel (filter)
    :param stride: stride of the kernel (filter)
    :param padding: padding of the kernel (filter)
    :param dilation: dilation of the kernel (filter)
    :param groups: number of blocked connections from input channels to output channels
    :param bias: whether to use bias or not
    
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int | tuple,
                 stride: int = 1, padding: int = 0, dilation: int = 1,
                 groups: int = 1, bias: bool = True):
        super(RobustLearnConv2d, self).__init__()

        # Validate inputs
        assert in_channels > 0, "in_channels must be greater than 0"
        assert out_channels > 0, "out_channels must be greater than 0"
        if isinstance(kernel_size, int):
            assert kernel_size > 0, "kernel_size must be greater than 0"
            kH = kW = kernel_size
        elif isinstance(kernel_size, tuple):
            assert all(k > 0 for k in kernel_size), "all kernel_size elements must be > 0"
            kH, kW = kernel_size
        else:
            raise TypeError("kernel_size must be int or tuple of ints")
        if isinstance(kernel_size, int):
            self.kernel_height = self.kernel_width = kernel_size
        else:
            self.kernel_height, self.kernel_width = kernel_size
        

    
        assert dilation > 0, "dilation must be greater than 0"
        assert groups > 0, "groups must be greater than 0"

        # Handle stride
        if isinstance(stride, int):
            assert stride > 0, "stride must be greater than 0"
            self.stride_h = self.stride_w = stride
        elif isinstance(stride, tuple):
            assert all(s > 0 for s in stride), "all stride elements must be > 0"
            self.stride_h, self.stride_w = stride
        else:
            raise TypeError("stride must be int or tuple of ints")
        
        # Handle padding
        if isinstance(padding, int):
            assert padding >= 0, "padding must be >= 0"
            self.pad_h = self.pad_w = padding
        elif isinstance(padding, tuple):
            assert all(p >= 0 for p in padding), "all padding elements must be >= 0"
            self.pad_h, self.pad_w = padding
        else:
            raise TypeError("padding must be int or tuple of ints")
        
        self.dilation = dilation
        self.groups = groups
        self.cache = None
        self.kernel_height = kH
        self.kernel_width = kW

        # Weight and bias
        self.weight = torch.nn.Parameter(
            torch.empty(out_channels, in_channels // groups, kH, kW)
        )
        if bias:
            self.bias = torch.nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)

        # Initialization
        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            torch.nn.init.uniform_(self.bias, -bound, bound)

        # Robust summation layer
        self.robust_sum = RobustSumLearn(K=1, norm="L2", gamma=4.0, delta=3.0, N=1)

    def forward(self, input_data: torch.Tensor):
        """
        Forward pass of the layer

        :param input_data: input data of shape (batch_size, in_channels, height, width)
        :return: output data of shape (batch_size, out_channels, out_height, out_width)
        """
        assert len(input_data.shape) == 4, "Input data must have shape (batch_size, in_channels, height, width)"

        batch_size, in_channels, in_height, in_width = input_data.shape
        out_channels = self.weight.shape[0]

        # Compute output spatial dimensions
        # Compute output spatial dimensions
        out_height = ((in_height + 2 * self.pad_h - self.dilation * (self.kernel_height - 1) - 1) // self.stride_h) + 1
        out_width = ((in_width + 2 * self.pad_w - self.dilation * (self.kernel_width - 1) - 1) // self.stride_w) + 1
        
        padded_input = torch.nn.functional.pad(
            input_data, (self.pad_w, self.pad_w, self.pad_h, self.pad_h)
        )
        
        input_unfold = torch.nn.functional.unfold(
            input_data,
            kernel_size=(self.kernel_height, self.kernel_width),
            padding=(self.pad_h, self.pad_w),
            stride=(self.stride_h, self.stride_w),
            dilation=self.dilation
        )
        
        input_unfold = input_unfold.clone().requires_grad_(True)


        self.cache = (input_data, padded_input, batch_size, out_channels, out_height, out_width)

        weight_unfold = self.weight.view(out_channels, -1)

        output_unfold = self.robust_sum(weight_unfold, input_unfold)
        output = output_unfold.view(batch_size, out_channels, out_height, out_width)

        return output

class RobustSumLearn(nn.Module):
    def __init__(self, K=1, norm="L2", gamma=4.0, delta=3.0, N=1, e=1e-3, beta=0.0):
        super().__init__()
        self.K = K
        self.norm = norm
        self.gamma = gamma
        self.delta = delta
        self.epsilon = e
        self.N = N
        self.beta = nn.Parameter(torch.tensor([beta]), requires_grad=True)

    def median(self, k, x):
        """
        k : (B, C1*KK)
        x : (B, C1*KK, HW)
        """
        N = k.shape[1]
        z = torch.matmul(k, x)
        z0 = z.clone()

        x_k = x.unsqueeze(1) * k.unsqueeze(0).unsqueeze(-1)

        for _ in range(self.K):
            dist = torch.abs(x_k - z.unsqueeze(2) / N)

            if self.norm == "L2":
                w = torch.ones_like(dist, device=x.device)
            elif self.norm in ["L1", "L12"]:
                w = 1 / (dist + self.epsilon)
            elif self.norm == "MCP":
                w = 1 / (dist + self.epsilon) - 1 / self.gamma
                w = torch.clamp(w, min=self.epsilon)
            elif self.norm == "Huber":
                w = self.delta / (dist + self.epsilon)
                w = torch.clamp(w, max=1.0)
            elif self.norm == "HM":
                w = self.delta / (self.gamma - self.delta) * (self.gamma / (dist + self.epsilon) - 1.0)
                w = torch.clamp(w, min=self.epsilon, max=1.0)
            else:
                raise ValueError(f"Unsupported norm: {self.norm}")

            w_norm = torch.nn.functional.normalize(w, p=1, dim=2)
            z = N * (w_norm * x_k).sum(dim=2)

        if self.norm == "L12":
            return self.beta * z0 + (1 - self.beta) * z
        else:
            return z

    def forward(self, k, x):
        outs = []
        b = k.shape[1] // self.N
        for i in range(self.N):
            outs.append(self.median(k[:, i*b:i*b+b], x[:, i*b:i*b+b, :]))
        return sum(outs)
