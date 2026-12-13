# vesuvius_challenge_surface_detection

For sanity check:

cd /root/project/vesuvius_challenge_surface_detection/training

DATA=/root/project/datasets/vesuvius-challenge-surface-detection/model_training_data

WANDB_MODE=offline python train.py \
  --train_images $DATA/train/images --train_masks $DATA/train/masks \
  --val_images   $DATA/val/images   --val_masks   $DATA/val/masks \
  --patch_size 64 64 64 --batch_size 2 \
  --samples_per_volume 2 --max_epochs 4 \
  --sw_batch_size 8 --sw_overlap 0.5 \
  --num_workers 12 \
  --ckpt_dir ./sanity_ckpts

