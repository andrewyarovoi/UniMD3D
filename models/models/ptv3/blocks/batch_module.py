import torch.nn as nn

class BatchModule(nn.Module):
    """
    Subclass for containers which operate directly on the batch dict. All modules that accept the batch dict in their 
    forward function should extend this container. Used for tagging.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)