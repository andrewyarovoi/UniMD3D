# Build Errors while Building pointops on Cluster
## Issue
For errors like:
```
g++: fatal error: cannot execute 'cc1plus': execvp: No such file or directory 
```

## Solution
Load gcc on cluster:
```bash
module load gcc/12.3.0
module load cuda/12.6.1
```

Set conda to use system compilers:
```bash
export CC=$(which gcc)
export CXX=$(which g++)
export CUDA_HOME=$CUDA_DIR
```

Clean and rebuild:
```bash
cd UniMD3D/libs/pointops2
rm -rf build/ pointops2.egg-info/
export TORCH_CUDA_ARCH_LIST="9.0"
export FORCE_CUDA=1
pip install --no-build-isolation -e .
```