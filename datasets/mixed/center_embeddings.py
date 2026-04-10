import torch, copy
from UniMD3D.datasets.core.base_dataset import BasePointCloudDataset
from typing import Union, List

def center_label_embeddings(
    train_datasets: Union[BasePointCloudDataset, List[BasePointCloudDataset]], 
    update_datasets: Union[BasePointCloudDataset, List[BasePointCloudDataset]]
):
    """
    Computes the mean label embedding from the train_datasets (removing duplicate metadata)
    and centers the label embeddings for all datasets in update_datasets using that mean.
    
    Args:
        train_datasets: A dataset or list of datasets used to compute the global mean.
        update_datasets: A dataset or list of datasets whose label embeddings will be 
            centered and renormalized.
    """
    if not isinstance(train_datasets, list):
        train_datasets = [train_datasets]
    if not isinstance(update_datasets, list):
        update_datasets = [update_datasets]
        
    # Gather unique label embeddings across the train datasets to compute the global mean
    label_embeddings = torch.cat([ds.metadata.labels.embeddings for ds in train_datasets], dim=0)
    unique_label_embeddings = torch.unique(label_embeddings, dim=0)

    if unique_label_embeddings.shape[0] == 0:
        print("Warning: No label embeddings found in the provided train datasets.")
        return
    
    global_mean = unique_label_embeddings.mean(dim=0, keepdim=True)
            
    # Center and normalize embeddings
    for ds in update_datasets:
        ds.metadata = copy.deepcopy(ds.metadata)  # Avoid modifying original metadata if shared
        centered = ds.metadata.labels.embeddings - global_mean
        ds.metadata.labels.embeddings = torch.nn.functional.normalize(centered.float(), p=2, dim=1, eps=1e-8)