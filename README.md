
# Project Description: 

This project learns 3D manipulation affordance flows directly from human videos, and maps them to robot actions through ICP-SVD matching, enabling robot action learning with zero robot data. This project is based on <a href="https://general-flow.github.io/"> general flow </a>.


<img width="462" height="284" alt="image" src="https://github.com/user-attachments/assets/ce053509-70a6-4fca-b7ef-2e29d4f91a95" />



# 1. To Train this model: 


1) You can use this way to install

```
conda create -n pointcept python=3.8 -y
conda activate pointcept
conda install ninja -y
# Choose version you want here: https://pytorch.org/get-started/previous-versions/
# We use CUDA 11.8 and PyTorch 2.1.0 for our development of PTv3
conda install pytorch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 pytorch-cuda=11.8 -c pytorch -c nvidia
conda install h5py pyyaml -c anaconda -y
conda install sharedarray tensorboard tensorboardx yapf addict einops scipy plyfile termcolor timm -c conda-forge -y
# try this if you cannot download from conda
# pip install tensorboard tensorboardx yapf addict einops termcolor timm scipy plyfile
conda install pytorch-cluster pytorch-scatter pytorch-sparse -c pyg -y
pip install torch-geometric
# Open3D (visualization, optional)
pip install open3d
pip install multimethod shortuuid easydict transformers
```



2) Or you can just use:
```
# create new env:
conda create -n unified_flow python=3.8 -y
conda activate unified_flow

pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
# or use conda:
# conda install pytorch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 pytorch-cuda=11.8 -c pytorch -c nvidia

pip install -r requirements.txt

```
After that, you should install local third-party packages:

```
# This pytorch version is 11.8, if your cuda version dismatch, you can try:
# conda install -c nvidia/label/cuda-11.8.0 cuda-cccl cuda-cccl_linux-64 cuda-cudart-dev cuda-toolkit cuda-nvcc -y
# export CUDA_HOME=$CONDA_PREFIX
# export PATH=$CUDA_HOME/bin:$PATH
# export LD_LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH

cd openpoints/cpp/pointops/
python setup.py install
cd ../../..

cd openpoints/cpp/pointnet2_batch
python setup.py build_ext --inplace
cd ../../..

cd openpoints/cpp/subsampling
python setup.py build_ext --inplace
cd ../../..

```

#### some mistakes you may account:

a): CUDA Toolkit Mismatch
RuntimeError:
The detected CUDA version (13.x) mismatches the version that was used to compile
PyTorch (11.8).

Solution:
```
conda install -c nvidia/label/cuda-11.8.0 cuda-toolkit cuda-nvcc cuda-cudart-dev cuda-libraries-dev -y

export CUDA_HOME=$CONDA_PREFIX
export CUDAToolkit_ROOT=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib64:$CUDA_HOME/targets/x86_64-linux/lib:$LD_LIBRARY_PATH
```

Then check:
```
which nvcc
nvcc --version
python -c "import torch; print(torch.__version__, torch.version.cuda)"

```

b) Missing CUDA Headers:

```
fatal error: cuda_runtime.h: No such file or directory
fatal error: thrust/complex.h: No such file or directory
```
Solution:

```
conda install -c nvidia/label/cuda-11.8.0 cuda-toolkit cuda-nvcc cuda-cudart-dev cuda-libraries-dev cuda-cccl cuda-cccl_linux-64 -y

export CUDA_HOME=$CONDA_PREFIX
export CUDAToolkit_ROOT=$CONDA_PREFIX

export CPATH=$CUDA_HOME/targets/x86_64-linux/include:$CUDA_HOME/targets/x86_64-linux/include/cccl:$CUDA_HOME/include:$CPATH
export CPLUS_INCLUDE_PATH=$CUDA_HOME/targets/x86_64-linux/include:$CUDA_HOME/targets/x86_64-linux/include/cccl:$CUDA_HOME/include:$CPLUS_INCLUDE_PATH
export C_INCLUDE_PATH=$CUDA_HOME/targets/x86_64-linux/include:$CUDA_HOME/targets/x86_64-linux/include/cccl:$CUDA_HOME/include:$C_INCLUDE_PATH
```

Then check:

```
find $CONDA_PREFIX -name "cuda_runtime.h"
find $CONDA_PREFIX -path "*thrust/complex.h"
```


c) Missing crypt.h:

```
fatal error: crypt.h: No such file or directory
```

Solution:
```
conda install -c conda-forge libxcrypt -y

# or try:
# apt-get update
# apt-get install -y build-essential python3-dev libxcrypt-dev
# If libxcrypt-dev is unavailable, try:
# apt-get install -y libcrypt-dev libc6-dev
```

Then check:

```
find /usr/include $CONDA_PREFIX -name "crypt.h" 2>/dev/null
```

d) GCC Version Incompatibility:
```
error: identifier "_Float32" is undefined
error: identifier "_Float64" is undefined
error: user-defined literal operator not found
```

Solution:
```
conda install -c conda-forge gcc_linux-64=9 gxx_linux-64=9 -y
export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc
export CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX=$CXX
```

check:
```
$CC --version
$CXX --version
```


##  Then, run:
```
python -m train
```


# 2. evluate:

```

You should install GroundingDINO, sam2 and roboengine(see in tool_repos)
# sam2 and groundingdino are for data processing
# You can also use another env for data processing


cd tool_repos # when you are in root dir
# for data processing
# conda create -n pointcept_tools python=3.10
# pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
# git clone https://github.com/facebookresearch/sam2.git
# git clone https://github.com/IDEA-Research/GroundingDINO.git


# roboengine is for evaluation
git clone https://github.com/michaelyuancb/roboengine.git
cd roboengine && pip install -e .

You can run any kinds of the aff_exec_xxx. The example have showed in every files.

```







