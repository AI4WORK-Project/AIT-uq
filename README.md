# MC-CP Library

This library is based on the original implementation of [MC-CP](https://github.com/team-daniel/MC-CP).

## Requirements

This package requires Python 3.8+ and the dependencies listed in [Requirements.txt](Requirements.txt):

```bash
pip install -r Requirements.txt
```

Or install the package directly (which will handle dependencies automatically):

```bash
pip install -e .
```

## Installation

### Option 1: Development Installation (Recommended)

1. Clone the repository:
```bash
git clone https://github.com/alexiatoumpa/mccp_lib.git
cd mccp_lib
```

2. Create and activate virtual environment:
```bash
python -m venv mccp
source mccp/bin/activate  # Linux/Mac
# mccp\Scripts\activate   # Windows
```

3. Install in editable mode:
```bash
pip install -e .
```

### Option 2: Wheel Installation

1. Build the wheel package:
```bash
python setup.py bdist_wheel
```

2. Install the wheel:
```bash
pip install dist/mccp-lib-0.1.0-py3-none-any.whl
```

## Usage

### Verification

Test your installation:

```bash
# Check if package is installed
pip list | grep mccp-lib

# Test console commands
mccp-run --help
mccp-vis --help

# Test import
python -c "from mccp_lib import mccp; print('MCCP Library installed successfully!')"
```

### Dataset Setup

#### COCO2017 data for Yolo detection model
In a terminal:
- enable the Python virtual environment: `source mccp/bin/activate`, 
- open Python: `python`, and
- run the following commands:
```python
from pathlib import Path

from ultralytics.utils import ASSETS_URL
from ultralytics.utils.downloads import download

# Download labels
segments = False
viking = False # set to True if running on Viking cluster
path_to_dir = "/users/mmv530/scratch/viking/data/coco_yolo" if viking else "/home/alexiatoumpa/data/coco_yolo"
dir = Path()  # dataset root dir
urls = [ASSETS_URL + ("/coco2017labels-segments.zip" if segments else "/coco2017labels.zip")]  # labels
download(urls, dir=dir.parent)
# Download data
urls = [
    "http://images.cocodataset.org/zips/train2017.zip",  # 19G, 118k images
    "http://images.cocodataset.org/zips/val2017.zip",  # 1G, 5k images
    "http://images.cocodataset.org/zips/test2017.zip",  # 7G, 41k images (optional)
]
download(urls, dir=dir / "images", threads=3)
```

When running MC-CP, for this dataset on the validation set (5K), set the following arguments like so:
- `test_data "/home/alexiatoumpa/data/coco_yolo/images/val2017"`
- `test_labels "/home/alexiatoumpa/data/coco_yolo/labels/val2017"`
or, if running on Viking:
- `test_data "/users/mmv530/scratch/viking/data/coco_yolo/images/val2017"`
- `test_labels "/users/mmv530/scratch/viking/data/coco_yolo/labels/val2017"`
and:
- `n_samples "2000"`
- `dataset_type "coco80"`
- `data_type "yolo"`

If running on the test set (~40K):
- `test_data "/home/alexiatoumpa/data/coco_yolo/images/test2017"`
- `test_labels "/home/alexiatoumpa/data/coco_yolo/labels/test2017"`
or, if running on Viking:
- `test_data "/users/mmv530/scratch/viking/data/coco_yolo/images/test2017"`
- `test_labels "/users/mmv530/scratch/viking/data/coco_yolo/labels/test2017"`


#### E-Terry data for Yolo detection model
When running MC-CP, for this dataset, set the following arguments like so:
- `"test_data "/home/alexiatoumpa/data/eterry_testing_data/hmo_obp_eterry/hmo_eterry/images"`
- `"test_labels "/home/alexiatoumpa/data/eterry_testing_data/hmo_obp_eterry/hmo_eterry/labels"`
and:
- `n_samples "100"`
- `dataset_type "eterry"`
- `data_type "yolo"`


#### Prediction from E-Terry data for OBP/HMO detection model
When running MC-CP, for this dataset, set the following arguments like so:
- `test_data "/home/alexiatoumpa/data/obp_data/test/predictions.csv"`
- `test_labels "/home/alexiatoumpa/data/obp_data/test/groundtruth.csv"`
and:
- `n_samples "100"`
- `dataset_type "obp"`
- `data_type "csv"`


#### COCO2017 data for DETR detection model
When running MC-CP, for this dataset, set the following arguments like so:
- `test_data "/home/alexiatoumpa/data/coco/val2017"`
- `test_labels "/home/alexiatoumpa/data/coco/annotations/instances_val2017.json"`
and:
- `n_samples "2000"`
- `dataset_type "coco90"`
- `data_type "yolo"`


### Console Commands

After installation, you can use the provided console commands:

```bash
# Run MCCP detection
mccp-run --config configs/config30.yaml \
         --test_data "/path/to/coco/images/val2017" \
         --test_labels "/path/to/coco/labels/val2017" \
         --n_samples 2000 \
         --model_type "yolov5" \
         --mode "det" \
         --inference_mode "tta" \
         --tta_config "configs/tta_p100.json" \
         --label_selection "mode" \
         --conformal_prediction_cls "classthr" \
         --conformal_prediction_bbox "std" \
         --conformal_prediction_condition "boxsize" \
         --dataset_type "coco" \
         --data_type "yolo" \
         --store_data \
         --out_filename "tta" \
         --out_det_filename "tta_detections" \
         --out_img_dir "tta"

# Visualize detection results
mccp-vis --input detections/results.csv --output visualizations/results/
```

## HPC/Viking Deployment

For running on High Performance Computing systems like Viking:

### 1. Setup on HPC

```bash
# Navigate to scratch directory
cd /users/<userid>/scratch/

# Clone repository
git clone https://github.com/alexiatoumpa/mccp_lib.git
cd mccp_lib

# Create virtual environment  
python -m venv mccp
source mccp/bin/activate

# Install package
pip install -e .
```

### 2. SLURM Job Scripts

#### GPU Job Template:
```bash
#!/usr/bin/env bash
#SBATCH --job-name=mccp_gpu                     # Job name
#SBATCH --nodes=1                               # Number of nodes to run on
#SBATCH --ntasks=1                              # Number of MPI tasks to request
#SBATCH --cpus-per-task=16                      # Number of CPU cores per MPI task
#SBATCH --mem=128G                              # Total memory to request
#SBATCH --time=1-01:00:00                       # Time limit (DD-HH:MM:SS)
#SBATCH --account=<account_id>                  # Project account to use
#SBATCH --mail-type=ALL                         # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --mail-user=<user-email>                # Where to send mail
#SBATCH --output=%x-%j.log                      # Standard output log
#SBATCH --error=%x-%j.err                       # Standard error log
#SBATCH --partition=gpu                         # GPU Nvidia A40 enabled, --partition=gpuplus for H100 
#SBATCH --gres=gpu:1                            # Number of GPU per node

# Abort if any command fails
set -e

# Load modules
module purge
module load CUDA/11.8.0
module load cuDNN/8.7.0.84-CUDA-11.8.0
module load Python/3.10.4-GCCcore-11.3.0
module load Miniconda3/4.6.14

# Activate environment and run
source mccp/bin/activate
export PYTHONPATH="/users/<userid>/scratch/mccp_lib/:$PYTHONPATH"

cd /users/<userid>/scratch/mccp_lib/
mccp-run --config configs/config30.yaml --n_samples 1000 --dataset_type coco
```

#### CPU Job Template:
```bash
#!/usr/bin/env bash
#SBATCH --job-name=mccp_cpu                     # Job name
#SBATCH --nodes=1                               # Number of nodes to run on
#SBATCH --ntasks=1                              # Number of MPI tasks to request
#SBATCH --cpus-per-task=16                      # Number of CPU cores per MPI task
#SBATCH --mem=128G                              # Total memory to request
#SBATCH --time=1-01:00:00                       # Time limit (DD-HH:MM:SS)
#SBATCH --account=<account_id>                  # Project account to use
#SBATCH --mail-type=ALL                         # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --mail-user=<user-email>                # Where to send mail
#SBATCH --output=%x-%j.log                      # Standard output log
#SBATCH --error=%x-%j.err                       # Standard error log
#SBATCH --partition=nodes

# Abort if any command fails
set -e

# Load modules
module purge
module load Python/3.10.4-GCCcore-11.3.0
module load Miniconda3/4.6.14

# Activate environment and run
source mccp/bin/activate
export PYTHONPATH="/users/<userid>/scratch/mccp_lib/:$PYTHONPATH"

cd /users/<userid>/scratch/mccp_lib/
mccp-run --config configs/config30.yaml --n_samples 1000 --dataset_type coco
```

### 3. Submit Jobs

```bash
# Submit job to SLURM
sbatch mccp_job.job

# Check job status
squeue -u <userid>

# View job output
cat mccp_<gpu/cpu>-<jobid>.log
cat mccp_<gpu/cpu>-<jobid>.err
```

## Development

### Optional Dependencies

Install development tools:
```bash
pip install -e .[dev]    # Includes pytest, black, mypy, jupyter
```

### Package Information

- **Package Name:** mccp-lib
- **Author:** Alexia Toumpa  
- **Email:** alexia.toumpa@york.ac.uk
- **License:** MIT
- **Repository:** https://github.com/alexiatoumpa/mccp_lib