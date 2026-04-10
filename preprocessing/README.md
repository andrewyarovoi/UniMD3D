## Data Preparation

This readme details how to download the training datasets. Many of the datasets were sourced from 
[Pointcept](https://github.com/Pointcept/Pointcept), thus please refer to their code if you wish to process the datasets
from source.

Note that some of these datasets require special dependencies to preprocess. We thus recommend creating a dedicated 
conda environment just for preprocessing as follows (run in UNIM3D directory):
```
conda env create -f preprocessing/environment.yaml
```

Note that when you see: `${CODEBASE_DIR}`, this refers to the full path to this UNIM3D directory. 

## ScanNet V2

The preprocessing supports semantic and instance segmentation for both `ScanNet20`, `ScanNet200`, and 
`ScanNet Data Efficient`.
- Download from [[here](https://huggingface.co/datasets/Pointcept/scannet-compressed)]. Please agree to the official 
license before downloading it.
  To unzip, place downloaded file into its own directory (`${SCANNET_DIR}`), navigate inside the directory, and run:
  ```
  tar -xzvf scannet.tar.gz
  ```
- Delete the tar file. Your directory structure should look something like:
  ```
  ${SCANNET_DIR}
  ├── tasks
  │   ├── points
  │   └── scenes
  ├── test
  │   ├── scene0707_00
  |       |── color.npy
  |       |── coord.npy
  |       |── normal.npy
  │   ├── ...
  ├── train
  │   └── ...
  └── val
      └── ... 
  ```
- Run the preprocessing code to generate the bounding boxes from instance labels:
  ```
  conda activate preprocess_unimd3d
  python -m preprocessing.scannet.generate_boxes --root_dir ${SCANNET_DIR}
  ```
- Link processed dataset to codebase:
  ```bash
  mkdir -p data
  ln -s ${SCANNET_DIR} ${CODEBASE_DIR}/data/scannet
  ```

## ScanNet++
- Download the [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/) dataset to `${RAW_SCANNETPP_DIR}`.
- Run preprocessing code for raw ScanNet++ as follows:
  ```bash
  conda activate preprocess_unimd3d
  # SCANNETPP_DIR: the desired directory of the processed ScanNet++ dataset.
  # NUM_WORKERS: the number of workers for parallel preprocessing.
  python preprocessing/scannetpp/preprocess_scannetpp.py --dataset_root ${RAW_SCANNETPP_DIR} --output_root ${SCANNETPP_DIR} --num_workers ${NUM_WORKERS}
  ```
- Run the preprocessing code to generate the bounding boxes from instance labels:
  ```
  conda activate preprocess_unimd3d
  python -m preprocessing.scannetpp.generate_boxes --root_dir ${SCANNETPP_DIR}
  ```
- Link processed dataset to codebase:
  ```bash
  mkdir -p data
  ln -s ${SCANNETPP_DIR} ${CODEBASE_DIR}/data/scannetpp
  ```

## S3DIS

- Download from [[here](https://huggingface.co/datasets/Pointcept/s3dis-compressed)]. Please agree to the official 
  license before downloading it. To unzip, place downloaded file into its own directory (`${S3DIS_DIR}`), navigate 
  inside the directory, and run (or right click and unzip):
  ```
  sudo tar -xzvf s3dis.tar.gz
  ```
- Delete the tar files.
- The file structure should look like this:
  ```
  ${S3DIS_DIR}
  ├── Area_1
  ├── Area_2
  ├── Area_3
  ├── Area_4
  ├── Area_5
  └── Area_6
  ```
- Run the preprocessing code to generate the bounding boxes from instance labels:
  ```
  conda activate preprocess_unimd3d
  python -m preprocessing.s3dis.generate_boxes --root_dir ${S3DIS_DIR}
  ```
- Link processed dataset to codebase.
  ```bash
  mkdir -p data
  ln -s ${S3DIS_DIR} ${CODEBASE_DIR}/data/s3dis
  ```

## ArkitScenes

- Download from [[here](https://huggingface.co/datasets/Pointcept/arkitscenes-compressed)]. Please agree to the 
  [official license](https://github.com/apple/ARKitScenes?tab=License-1-ov-file#readme) before downloading it. To unzip,
  place downloaded files into their own directory (${ARKIT_DIR}), navigate inside the directory, and run:
  ```
  find ./ -name '*.tar.gz' | xargs -n 1 -P 8 -I {} sh -c 'tar -xzvf {}'
  ```
  You can then delete the .tar.gz files.
- Download the remaining annotations with:
  ```
  conda activate preprocess_unimd3d
  python preprocessing/arkitscenes/download_annotations.py ${ARKIT_DIR}
  ```
  This will update all samples with box annotations. If you see any skip messages, rerun the script until all files are downloaded.
- Generate the instance labels (used for training EZ-SP partitioning module) by running the following in the conda environment:
  ```
  python -m preprocessing.arkitscenes.generate_instances --root_dir ${ARKIT_DIR}
  ```
- Link processed dataset to codebase.
  ```bash
  mkdir -p data
  ln -s ${ARKIT_DIR} ${CODEBASE_DIR}/data/arkitscenes
  ```

## Habitat - Matterport 3D (HM3D)
- Download from [[here](https://huggingface.co/datasets/Pointcept/hm3d-compressed)]. Please agree to the 
  [official license](https://matterport.com/legal/matterport-end-user-license-agreement-academic-use-model-data) before 
  downloading it. To unzip, place downloaded files into their own directory (`${HM3D_DIR}`), navigate inside the 
  directory, and run:
  ```
  find ./ -name '*.tar.gz' | xargs -n 1 -P 4 -I {} sh -c 'tar -xzvf {}'
  ```
  Delete all tar files after unpacking.
-- Run the preprocessing code to generate the bounding boxes from instance labels:
  ```
  conda activate preprocess_unimd3d
  python -m preprocessing.hm3d.generate_boxes --root_dir ${HM3D_DIR}
  ```
- Link processed dataset to codebase.
  ```bash
  mkdir -p data
  ln -s ${HM3D_DIR} ${CODEBASE_DIR}/data/hm3d
  ```

## Matterport3D
- Download from [[here](https://huggingface.co/datasets/Pointcept/matterport3d-compressed)]. Please agree to the 
  official license before downloading it. To unzip, place downloaded file into its own directory 
  (`${MATTERPORT3D_DIR}`), navigate inside the directory, and run:
  ```
  find ./ -name '*.tar.gz' | xargs -n 1 -P 4 -I {} sh -c 'tar -xzvf {}'
  ```
  Delete all tar files after unpacking.
- Link processed dataset to codebase.
  ```bash
  mkdir -p data
  ln -s ${MATTERPORT3D_DIR} ${CODEBASE_DIR}/data/matterport3d
  ```

## Structured3D
- Download from [[here](https://huggingface.co/datasets/Pointcept/structured3d-compressed)]. Please agree to the 
  official license before downloading it. To unzip, place downloaded files into its own directory `${STRUCTURED3D_DIR}`,
  navigate inside the directory, and run:
  ```
  find ./ -name '*.tar.gz' | xargs -n 1 -P 15 -I {} sh -c 'tar -xzvf {}'
  ```
- Link processed dataset to codebase.
  ```bash
  mkdir -p data
  ln -s ${STRUCTURED3D_DIR} ${CODEBASE_DIR}/data/structured3d
  ```

## SemanticKITTI
- Download [SemanticKITTI](http://www.semantic-kitti.org/dataset.html#download) dataset into `${SEMANTIC_KITTI_DIR}`.
- Your file structure should look something like this:
  ```
  ${SEMANTIC_KITTI_DIR}
  └── dataset
    ├── ...
    └── sequences
        ├── 00
        | ├── velodyne
        |   ├── 000000.bin
        |   ├── 000001.bin
        |   ├── ...
        | ├── labels
        |   ├── 000000.label
        |   ├── 000001.label
        |   ├── ...
        | └── poses.txt
        ├── 01
        ├── ...
        └── 21
  ```
- Link dataset to codebase.
  ```bash  
  mkdir -p data
  ln -s ${SEMANTIC_KITTI_DIR} ${CODEBASE_DIR}/data/semantic_kitti
  ```

## KITTI
- Download `training labels of object data set`, `camera_calibration_matrices` and `Velodyne point clouds` from [here](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d). Unzip all files and combine them into a new directory `${KITTI_RAW_DIR}`. It should look like this:
  ```
  ${KITTI_RAW_DIR}
  ├── testing
  |   ├── calib                      
  │   └── velodyne                 
  └── training
      ├── calib                         
      ├── label_2                      
      └── velodyne  
  ```
- Run the preprocessing code to generate the train, val, and test splits (splits sourced from [SECOND](https://github.com/traveller59/second.pytorch/tree/master)). Run:
  ```bash
  conda activate preprocess_unimd3d
  python preprocessing/kitti/preprocess_kitti.py --source ${KITTI_RAW_DIR} --dest ${KITTI_DIR}
  ```
- Generate the instance labels (used for training EZ-SP partitioning module) by running the following in the conda environment:
  ```
  python -m preprocessing.kitti.generate_instances --root_dir ${KITTI_DIR}
  ```
- Link processed dataset to codebase.
  ```bash
  mkdir -p data
  ln -s ${KITTI_DIR} ${CODEBASE_DIR}/data/kitti
  ```

## nuScenes
- Download the official [NuScene](https://www.nuscenes.org/nuscenes#download) dataset (with Lidar Segmentation) into 
a new folder at `${NUSCENES_DIR}/raw` and organize the downloaded files as follows:
  ```
  ${NUSCENES_DIR}
  └── raw
      ├── LICENSE
      ├── lidarseg
      │   ├── v1.0-mini
      │   ├── v1.0-test
      │   └── v1.0-trainval
      ├── maps
      │   ├── ...
      ├── samples
      │   ├── CAM_BACK
      │   ├── CAM_BACK_LEFT
      │   ├── CAM_BACK_RIGHT
      │   ├── CAM_FRONT
      │   ├── CAM_FRONT_LEFT
      │   ├── CAM_FRONT_RIGHT
      │   ├── LIDAR_TOP
      │   ├── RADAR_BACK_LEFT
      │   ├── RADAR_BACK_RIGHT
      │   ├── RADAR_FRONT
      │   ├── RADAR_FRONT_LEFT
      │   └── RADAR_FRONT_RIGHT
      ├── sweeps
      │   └── LIDAR_TOP
      ├── v1.0-mini
      │   └── ...
      ├── v1.0-test
      │   └── ...
      └── v1.0-trainval
          └── ...
  ```
- Download the processed nuScenes information files from 
  [here](https://huggingface.co/datasets/Pointcept/nuscenes-compressed), extract the zip file, and place the contained 
  `info` file into `${NUSCENES_DIR}`. Your file directory should look like this:
  ```
  ${NUSCENES_DIR}
  ├── info
  │   ├── nuscenes_infos_10sweeps_test.pkl
  │   ├── nuscenes_infos_10sweeps_train.pkl
  │   └── nuscenes_infos_10sweeps_val.pkl
  └── raw
      └── ...
  ```
- Generate the instance labels (used for training EZ-SP partitioning module) by running the following (directly outside of UniMD3D):
  ```
  conda activate preprocess_unimd3d
  python -m UniMD3D.preprocessing.nuscenes.generate_instances --root_dir ${NUSCENES_DIR}
  ```
- Link processed dataset to codebase.
  ```bash
  mkdir -p data
  ln -s ${NUSCENES_DIR} ${CODEBASE_DIR}/data/nuscenes
  ```

## Waymo
- Download the official [Waymo](https://waymo.com/open/download/) dataset (v1.4.3) into `${RAW_WAYMO_DIR}`. The data 
  will download as a large number of .tar files. Place the files in the same structure as below:
  ```
  ${RAW_WAYMO_DIR}
  ├── training
  ├── validation
  └── testing  #(optional)
  ```
  Then in each directory, run the following command to unpack the .tar files into .tfrecord files:
  ```
  sudo cat *.tar | tar -xvf - -i -C ./ --no-same-owner --no-same-permissions --touch
  ```
  You may delete the .tar files after unpacking.
- Run the preprocessing code as follows:
  ```bash
  conda activate preprocess_unimd3d
  # WAYMO_DIR: the directory of the outputted processed Waymo dataset.
  # NUM_WORKERS: num workers for preprocessing
  python preprocessing/waymo/preprocess_waymo.py --dataset_root ${RAW_WAYMO_DIR} --output_root ${WAYMO_DIR} --splits training validation --num_workers ${NUM_WORKERS}
  ```
- Generate the instance labels (used for training EZ-SP partitioning module) by running the following in the conda environment:
  ```
  python -m preprocessing.waymo.generate_instances --root_dir ${WAYMO_DIR}
  ```
- Link processed dataset to the codebase.
  ```bash
  mkdir -p data
  ln -s ${WAYMO_DIR} ${CODEBASE_DIR}/data/waymo
  ```

### ModelNet
- Download 
  [modelnet40_normal_resampled.zip](https://huggingface.co/datasets/Pointcept/modelnet40_normal_resampled-compressed) 
  and unzip into `${MODELNET_DIR}`.
- Link dataset to the codebase.
  ```bash
  mkdir -p data
  ln -s ${MODELNET_DIR} ${CODEBASE_DIR}/data/modelnet
  ```

### AevaScenes
- Visit [scenes.aeva.com/downloads](https://scenes.aeva.com/downloads). Register and agree to the license terms. 
  You will eventually get a signed_urls.txt file which contains the download links. Place the signed_urls.txt into the 
  `preprocessing/aevascenes` folder.
- Run the script to download the dataset and unzip the files
  ```bash
  # Download the dataset (after signing up and obtaining access)
  mkdir -p ${AEVA_ZIP_DIR}
  cd preprocessing/aevascenes
  bash download_dataset.sh --url-file signed_urls.txt --output ${AEVA_ZIP_DIR}

  # Extract the dataset
  cd ${AEVA_ZIP_DIR}
  mkdir -p ${AEVA_RAW_DIR}
  for f in *.tar.gz; do tar -xvf "$f" -C ${AEVA_RAW_DIR}; done
  ```
- Preprocess the dataset with the following:
  ```bash
  conda activate preprocess_unimd3d
  mkdir -p ${AEVA_DIR}
  python preprocessing/aevascenes/preprocess_aeva.py ${AEVA_RAW_DIR} ${AEVA_DIR}
  ```
- Generate the instance labels (used for training EZ-SP partitioning module) by running the following in the conda environment:
  ```
  python -m preprocessing.aevascenes.generate_instances --root_dir ${AEVA_DIR}
  ```
- Link dataset to the codebase.
  ```bash
  mkdir -p data
  ln -s ${AEVA_DIR} ${CODEBASE_DIR}/data/aevascenes
  ```

### SensatUrban
- Download the ply folder from [here](https://forms.gle/m4HJiqZxnq8rmjc8A) and place it into `${SENSAT_URBAN_DIR}`.
- Preprocess the dataset with the following:
  ```
  conda activate preprocess_unimd3d
  python preprocessing/sensat_urban/preprocess_sensat_urban.py ${SENSAT_URBAN_DIR}/ply
  ```
  This will create a new folder in `${SENSAT_URBAN_DIR}` (parent of ply folder) called numpy.
- Link dataset to the codebase.
  ```bash
  mkdir -p data
  ln -s ${SENSAT_URBAN_DIR}/numpy ${CODEBASE_DIR}/data/sensat_urban
  ```

### Semantic3D
- Downloads the dataset from [here](https://semantic3d.ethz.ch/view_dbase4fdf.html?chl=1#download) and place the training files into `${SEMANTIC3D_DIR}/raw/train` and the testing files into `${SEMANTIC3D_DIR}/raw/test`. Your directory should look something like this:
  ```
  ${SEMANTIC3D_DIR}
  └── raw
    ├── test
    │   ├── birdfountain_station1_xyz_intensity_rgb.7z
    │   ├── ...
    │   ├── semantic-8-test.zip
    │   └── stgallencathedral_station6_intensity_rgb.7z
    └── train
        ├── bildstein_station1_xyz_intensity_rgb.7z
        ├── ...
        ├── sem8_labels_training.7z
        └── untermaederbrunnen_station3_xyz_intensity_rgb.7z
  ```
- Unzip the files by running the following inside each directory:
  ```bash
  sudo apt install p7zip-full -y
  for f in *.7z; do 7z x "$f"; done
  rm *.7z
  ```
  For the test directory, you will also need to unzip the labels by running the following in `${SEMANTIC3D_DIR}/raw/test`:
  ```bash
  unzip -j semantic-8-test.zip && rm semantic-8-test.zip
  ```
- Preprocess the dataset with the following:
  ```
  conda activate preprocess_unimd3d
  python preprocessing/semantic3d/preprocess_semantic3d.py --input_root ${SEMANTIC3D_DIR} --sample_res 0.05
  ```
  This will downsample the cloud to 0.05m resolution to make it more managable to work with.
- Link dataset to the codebase.
  ```bash
  mkdir -p data
  ln -s ${SEMANTIC3D_DIR}/sampled-0_05 ${CODEBASE_DIR}/data/semantic3d
  ```

### RuralMini
- RuralMini is a custom dataset of 70 point clouds collected on an Ouster OS1-64 LiDAR. It covers rural dirt roads and 
was miticulously labeled with 8 classes. Unfortunately, it is not publically available at the moment.

## Acknowledgement
The data preprocessing code heavily borrows from (Pointcept)[https://github.com/Pointcept/Pointcept.git]. Please see 
their original work and feel free to attribute them as well if you find it useful.

```
@misc{pointcept2023,
    title={Pointcept: A Codebase for Point Cloud Perception Research},
    author={Pointcept Contributors},
    howpublished = {\url{https://github.com/Pointcept/Pointcept}},
    year={2023}
}
```