# vesuvius_challenge_surface_detection


### Data Visualizations
Online 3D visualizer: https://paul-g2.github.io/ScrollSlabViewer/

### Installations
Use the same Python version as your Mac env (3.11)
* `conda create -n ml python=3.11 -y && conda activate ml`
* `pip install -r requirements.txt`
* `python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`


### For Sanity Check:

* `cd /root/project/vesuvius_challenge_surface_detection/training`

* `DATA=/root/project/datasets/vesuvius-challenge-surface-detection/model_training_data`

* `WANDB_MODE=offline python train.py \
  --train_images $DATA/train/images --train_masks $DATA/train/masks \
  --val_images   $DATA/val/images   --val_masks   $DATA/val/masks \
  --patch_size 64 64 64 --batch_size 2 \
  --samples_per_volume 2 --max_epochs 4 \
  --sw_batch_size 8 --sw_overlap 0.5 \
  --num_workers 12 \
  --ckpt_dir ./sanity_ckpts`


### Actual Model Training:
* Install **tmux** first: `sudo apt-get update && sudo apt-get install -y tmux`
  * `tmux new -s train`
  * `conda activate ml`
* `cd ~/project/vesuvius_challenge_surface_detection/training`
* `export WANDB_API_KEY=your-key-here`
* `DATA=/root/project/datasets/vesuvius-challenge-surface-detection/model_training_data`
* `python train.py \
  --train_images $DATA/train/images --train_masks $DATA/train/masks \
  --val_images   $DATA/val/images   --val_masks   $DATA/val/masks \
  --project_name vesuvius-challenge-surface-detection \
  --patch_size 192 192 192 --batch_size 7 \
  --samples_per_volume 8 --max_epochs 400 --patience 35 \
  --sw_batch_size 6 --sw_overlap 0.5 \
  --num_workers 12 \
  --ckpt_dir ./checkpoints` 


### Kaggle Submissions:
* A separate inference directory is created called kaggle_submission.
