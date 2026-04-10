# PointTransformerV3 Batch Key Documentation

This document describes the keys required in the input `batch` dictionary for `PointTransformerV3` to function correctly. It also lists the keys that are generated internally during the forward pass and those that are modified.

## 1. Required Input Keys
The following keys **must** be present in the requested input directory `batch` dictionary before passing it to `model(batch)`.

| Key | Type | Description |
| :--- | :--- | :--- |
| `features` | `torch.Tensor` (N, C) | Input point features (e.g., color, intensity). $N$ is total points, $C$ is channels. |
| `xyz` | `torch.Tensor` (N, 3) | Input point coordinates (float). |
| `point_counts` | `torch.Tensor` (B,) | Number of points in each sample of the batch. |
| `point_offsets` | `torch.Tensor` (B,) | Cumulative sum of `point_counts` (ending index of each sample). Used for serialization and padding. |
| `grid_size` | `float` | Voxel size used for grid quantization (e.g., 0.01). |

### Optional Input Keys
| Key | Type | Description |
| :--- | :--- | :--- |
| `dataset_metadata` | `DatasetMetadata` | Required if using **PDNorm** with `decouple=True` to select specific normalization statistics by its `.name`. |
| `dataset_context` | `torch.Tensor` | Required if using **PDNorm** with `adaptive=True` for affine modulation. |
| `sample_indices` | `torch.Tensor` (N,) | Batch index for each point (0 to B-1). If missing, automatically generated from `point_counts` during serialization. |

---

## 2. Generated Keys (Internal)
These keys are created during the forward pass by helper functions (e.g., `serialize`, `prepare_for_spconv`) or specific blocks. You generally do not need to provide these manually.

### Serialization & Grid Keys
| Key | Type | Description |
| :--- | :--- | :--- |
| `grid_coord` | `torch.Tensor` (N, 3) | Quantized integer coordinates. Generated from `xyz` and `grid_size` if missing. |
| `serialized_code` | `torch.Tensor` (K, N) | Spatial Morton/Hilbert codes used for sorting points. |
| `serialized_order` | `torch.Tensor` (K, N) | Indices to sort points according to the serialization code. |
| `serialized_inverse` | `torch.Tensor` (K, N) | Indices to restore points to their original order. |
| `serialized_depth` | `int` | The octree depth used for calculating serialization codes. |

### Sparse Convolution Keys
| Key | Type | Description |
| :--- | :--- | :--- |
| `sparse_shape` | `list` | Spatial shape of the sparse tensor (max params + padding). |
| `sparse_conv_feat` | `spconv.SparseConvTensor` | The sparse tensor object used by `spconv` layers. Updated automatically by `AutoDispatchContainer`. |

### Attention & Pooling Keys
| Key | Type | Description |
| :--- | :--- | :--- |
| `pad_indices` | `torch.Tensor` | Indices mapping original points to a padded sequence (divisible by patch size). |
| `unpad_indices` | `torch.Tensor` | Indices mapping padded sequence back to original points. |
| `pooling_parent` | `dict` | (In `SerializedPooling`) Stores the high-res input batch for U-Net connections. |
| `pooling_inverse` | `torch.Tensor` | (In `SerializedPooling`) Cluster indices mapping fine points to coarse points. |

---

## 3. Modified Keys
These keys are updated or overwritten as the data flows through the network.

- **`features`**: Updated by almost every block (Embedding, Transformer Block, MLP, Pooling, Decoding).
- **`sparse_conv_feat`**: Updated whenever `features` changes, to keep the `spconv` tensor synchronized.
- **`xyz`**: Modified in `SerializedPooling` (downsampled via mean aggregation).
- **`grid_coord`**: Modified in `SerializedPooling` (bit-shifted for lower resolution).
- **`sample_indices`**: Modified in `SerializedPooling` (selected for downsampled points).
