# vesuvius_challenge_surface_detection


### Data Visualizations
Online 3D visualizer: https://paul-g2.github.io/ScrollSlabViewer/

### Installations
Create conda environment and install the required libraries:
* `conda create -n ml python=3.11 -y && conda activate ml`
* `pip install -r requirements.txt`
* `python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`


### For Sanity Check:
First model training check without logging in WandB, just to see if model training works without any issue.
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


### Model Training:
* Install **tmux** first: `sudo apt-get update && sudo apt-get install -y tmux`
  * `tmux new -s train`
  * `conda activate ml`
  * To detach from terminal - ctrl + B, then D
  * To attach it back (after detach) - `tmux attach -t train`
  * To kill a session: `tmux kill-session -t session_name`
* All the training code lives here: `cd ~/project/vesuvius_challenge_surface_detection/training`
* Export your wandb key. It is required for training progress loggings: `export WANDB_API_KEY=your-key-here`
* Export your training data path: `DATA=/root/project/datasets/vesuvius-challenge-surface-detection/model_training_data`
* Run the training: `python train.py \
  --train_images $DATA/train/images --train_masks $DATA/train/masks \
  --val_images   $DATA/val/images   --val_masks   $DATA/val/masks \
  --project_name vesuvius-challenge-surface-detection \
  --patch_size 192 192 192 --batch_size 7 \
  --samples_per_volume 8 --max_epochs 400 --patience 35 \
  --sw_batch_size 6 --sw_overlap 0.5 \
  --num_workers 12 \
  --ckpt_dir ./checkpoints` 
* After the training, remove Pytorch-Lightning and save only state_dict: `python convert_ckpt.py path/to/best.ckpt path/to/model.pth --prefix model.`


### Kaggle Submissions:
* A separate inference directory is created called **kaggle_submission** inside of this repository.
* There are three new solutions apart from just inferencing with a model - postprocessing, tta and ensembling.
* Each of them are configurable but postprocessing is generally always enabled. 
* For TTA and ensembling, two separate jupyterbooks are added for the sake of simplicity.


### Use of AI Tools:
* **ChatGPT** Understanding the competition: the task, the metric, and the 3D/volumetric concepts in the domain.
* **Claude**
  * **Data analysis:** helped exploring the training data, plotting intensity distributions and scroll histogram, designing the train/validation split.
  * **Training pipeline:** I wrote the PyTorch Lightning pipeline. Claude was used to cross-check the code and help with debugging.
  * **Architecture ideas:** compared 3D U-Net with nnU-Net. Claude suggested adding nnU-Net design changes to my 3D U-Net.
  * **Losses:** I chose Dice + BCE myself. Claude suggested adding deep supervision losses.
  * **Inference:** Claude mostly wrote the test-time augmentation (TTA) and model ensembling code.
  * **Kaggle workflow:** help with submission/deployment on Kaggle and with competition rules and logistics.
  * **Canva AI (Cora)** Presentation: slide deck design and plots for the slides.

* All final design decisions, experiments and validation were done by me.