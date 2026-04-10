import enum
import math

class WeightingStrategy(enum.Enum):
    NONE = "none"
    PROPORTIONAL = "proportional"
    SQUARE_ROOT = "square_root"
    LOGARITHMIC_2 = "logarithmic_2"
    LOGARITHMIC_E = "logarithmic_e"
    LOGARITHMIC_10 = "logarithmic_10"

def get_dataset_weights(strategy: WeightingStrategy, dataset_sizes: list) -> list:
    """
    Compute dataset weights based on the specified weighting strategy.

    Parameters
    ----------
    strategy : WeightingStrategy
        The weighting strategy to apply.
    dataset_sizes : list of int
        List containing the sizes of each dataset.
    """
    if strategy == WeightingStrategy.NONE:
        return [1.0 for _ in dataset_sizes]
    
    elif strategy == WeightingStrategy.PROPORTIONAL:
        max_size = max([size for size in dataset_sizes if size > 0], default=1)
        return [max_size / size if size > 0 else 1.0 for size in dataset_sizes]
    
    elif strategy == WeightingStrategy.SQUARE_ROOT:
        normalized = get_dataset_weights(WeightingStrategy.PROPORTIONAL, dataset_sizes)
        return [size ** 0.5 for size in normalized]
    
    elif strategy == WeightingStrategy.LOGARITHMIC_2:
        normalized = get_dataset_weights(WeightingStrategy.PROPORTIONAL, dataset_sizes)
        return [1.0 + math.log2(size) if size > 0 else 0.0 for size in normalized]

    elif strategy == WeightingStrategy.LOGARITHMIC_E:
        normalized = get_dataset_weights(WeightingStrategy.PROPORTIONAL, dataset_sizes)
        return [1.0 + math.log(size) if size > 0 else 0.0 for size in normalized]
    
    elif strategy == WeightingStrategy.LOGARITHMIC_10:
        normalized = get_dataset_weights(WeightingStrategy.PROPORTIONAL, dataset_sizes)
        return [1.0 + math.log10(size) if size > 0 else 0.0 for size in normalized]
    
    else:
        raise ValueError(f"Unknown weighting strategy: {strategy}") 