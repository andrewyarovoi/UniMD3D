import torch
import spconv.pytorch as spconv
from UniMD3D.models.models.ptv3.blocks.batch_module import BatchModule

class AutoDispatchContainer(BatchModule):
    """
    A sequential container which can contain BatchModules (aka. modules that input and output batch), standard 
    nn.Modules (which take in (N, D) point features), and spconv modules
    """

    def __init__(self, *args, **kwargs):
        """
        Initialization function accepts a list (as args) of modules (BatchModule, nn.Module, or spconv module), a dict 
        of modules, or named arguments (must be modules).
        """
        super().__init__()
        if len(args) == 1 and isinstance(args[0], dict):
            for key, module in args[0].items():
                if key in self._modules:
                    raise ValueError(f"Cannot add {key}, it already exists in AutoDispatchContainer")
                self.add_module(key, module)
        else:
            for idx, module in enumerate(args):
                self.add_module(str(idx), module)
        for name, module in kwargs.items():
            if name in self._modules:
                raise ValueError(f"Cannot add {name}, it already exists in AutoDispatchContainer")
            self.add_module(name, module)

    def __getitem__(self, idx):
        try:
            return self._modules[str(idx)]
        except KeyError:
            return list(self._modules.values())[idx]

    def __len__(self):
        return len(self._modules)

    def add(self, module, name=None):
        if name is None:
            name = str(len(self._modules))
            if name in self._modules:
                raise ValueError(f"Cannot add {name}, it already exists in AutoDispatchContainer")
        self.add_module(name, module)

    def forward(self, input):
        """
        Runs a batch through all modules in the AutoDispatchContainer.

        Args:
            batch: Dictionary with all data.
        
        Returns:
            batch with updated 'features' key.
        """
        for module in self._modules.values():
            if isinstance(module, BatchModule):
                # Handle BatchModule by directly passing whole batch dict
                input = module(input)
            elif spconv.modules.is_spconv_module(module):
                # Handle spconv module
                sfeat = input['sparse_conv_feat']
                sfeat = sfeat.replace_feature(input['features'].float())
                sfeat = module(sfeat)
                input['sparse_conv_feat'] = sfeat
                input['features'] = sfeat.features
            else:
                # Handle PyTorch module by passing in feature from batch
                input['features'] = module(input['features'])
        return input