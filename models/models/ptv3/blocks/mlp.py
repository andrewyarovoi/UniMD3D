import torch.nn as nn

class MLP(nn.Module):
    """
    A Multi-Layer Perceptron (MLP) module used commonly in Transformer architectures.

    This block consists of two linear layers with an activation function and dropout
    applied in between.

    Args:
        in_channels (int): Number of input features.
        hidden_channels (int, optional): Number of hidden features. Defaults to 
            `in_channels` if None.
        out_channels (int, optional): Number of output features. Defaults to 
            `in_channels` if None.
        act_layer (nn.Module, optional): The activation layer class to use. 
            Defaults to ``nn.GELU``.
        drop (float, optional): Dropout probability. Defaults to 0.0.
    """

    def __init__(
        self,
        in_channels,
        hidden_channels=None,
        out_channels=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels
        
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_channels, out_channels)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        """
        Forward pass of the MLP.

        Args:
            x (torch.Tensor): Input tensor of shape ``(batch_size, *, in_channels)``.

        Returns:
            torch.Tensor: Output tensor of shape ``(batch_size, *, out_channels)``.
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x