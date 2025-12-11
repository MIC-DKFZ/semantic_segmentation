<p align="left">
  <img src="imgs/Logos/HI_Title.png" >
</p>

# NODES

Task Manager:

- Patching
- Augmentation
- Reduction
- Save
- Viz

collect_results

- Group run
- group experiment

Release Plan:

- 0.0 Template

- 1.0 Semantic Segmentation + Benchmarks

- 1.1 Advanced Benchmarks

- 2.0 Multilabel Segmentation

- inference w/o pretrained weights

# Installation

```bash
git clone https://github.com/MIC-DKFZ/semantic_segmentation.git
cd semantic_segmentation
pip install -e ./
```

**Note**: PyTorch may require a manual installation depending on your OS/GPU. Follow the instructions [here](https://pytorch.org/get-started/locally/#start-locally).

# Results

| Model | Dataset        | Ref (w/o tta) | Ref (w/ tta) |
| ----- | -------------- | ------------- | ------------ |
| HRNet | Cityscapes     | 81.6          |              |
| OCR   | Cityscapes     | 81.6          | 82.3         |
| HRNet | PASCAL-Context |               | 54.1         |
| OCR   | PASCAL-Context |               | 56.2         |
| HRNet | ADE20K         | 43.1          | 44.2         |
| OCR   | ADE20K         | 44.5          | 45.5         |
| HRNet | COCO Stuff     | 36.2          | 37.9         |
| OCR   | COCO Stuff     | 39.7          | 40.6         |
| HRNet | LIP            |               | 55.83 (flip) |
| OCR   | LIP            |               | 56.48 (flip) |

| Model | Dataset        | best (w/o tta)            | best (w/ tta)             | last (w/o tta)            | last (w/ tta)             |
| ----- | -------------- | ------------------------- | ------------------------- | ------------------------- | ------------------------- |
| HRNet | Cityscapes     | 81.24 / **82.06** / 81.86 | 82.03 / **82.88** / 82.77 | 82.01 / **82.06** / 81.86 | 82.58 / **82.88** / 82.77 |
| HRNet | PASCAL-Context | 54.60 / 54.57 / **54.96** | 55.52 / 55.38 / **55.93** | 54.68 / 54.62 / **55.04** | 55.56 / 55.52 / **55.97** |
| HRNet | ADE20K         | 45.04 / **45.45** / 45.2  | 47.17 / 47.18 / **47.5**  | 45.24 / **45.61** / 44.97 | 47.44 / 47.37 / **47.52** |
| HRNet | COCO Stuff     | 41.94 / **42.38** / 42.36 | 42.79 / **43.22** / 43.22 | 42.20 / 42.27 / **42.28** | 43.19 / **43.18** / 43.11 |
| HRNet | LIP            | / /                       | / /                       | / /                       | / /                       |

TODO ADE20K w/o tta auch ohne patchwise?

# Models

1. Download the pretrained weights and place them into the `pretrained_weights/` directory.
   By default, we use PaddleClas weights, as they consistently outperform the standard ImageNet weights.
2. In `configs/train.yaml`, update the root_weights entry so it points to your `pretrained_weights/` directory.
3. If you prefer using ImageNet pretrained weights, update the pretrained_on field in the model config file
   or set it directly via the command line: `model.pretrained_on=ImageNet`

| Model                                             | Download Weights                                                                    | Config File                 |
| ------------------------------------------------- | ----------------------------------------------------------------------------------- | --------------------------- |
| HRNet ([Source][hrnet_seg], [Paper][hrnet_paper]) | [`Source`][hrnet_weights] [`ImageNet`][hrnet_imagenet] [`PaddleClas`][hrnet_paddle] | [`hrnet.yaml`][hrnet_cfg]   |
| OCR ([Source][hrnet_seg], [Paper][ocr_paper])     | ⇑ Use HRNet weights above ⇑                                                         | [`hrnet_ocr.yaml`][ocr_cfg] |

# Benchmark Datasets

**Preprocessing Instructions:**

1. **Download the required files** for each dataset and place them together in a single folder
2. **Unzip all files** — note that some datasets may contain **nested ZIP files**, which must also be unzipped.
3. **Run the preprocessing script** corresponding to each dataset: `python preprocess_{dataset}.py -i {input_dir} -o {output_dir} `
   - `--input_dir`, `-i`: Path to the folder containing the downloaded and extracted files.
   - `--output_dir`, `-o`: Path to the folder where the preprocessed dataset will be saved.
   - **Note**: preprocessing scripts are located in `src/semantic_segmentation/datasets/preprocessing`
4. **After preprocessing**, each dataset will follow the structure below:
   ```
   dataset_name
   ├── images
   │   ├── train
   │   └── val
   └── labels
       ├── train
       └── val
   ```
5. **(Optional) Delete raw data** - it is not needed anymore
6. **Adopt the root_data argument** in the config files (config/datasets/{dataset_name}.yaml) to output_dir used in the preprocessing script

| Dataset                                                                       | Download                                                                                               | Config File                       | Preprocessing Script                      | Size (train/val) | Classes | Image Size (height/width) |
| ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | --------------------------------- | ----------------------------------------- | ---------------- | ------- | ------------------------- |
| **Cityscapes** ([Source][cs], [Paper][cs_ref])                                | [`Images`][cs_images] [`Labels`][cs_labels]                                                            | [`cityscapes.yaml`][cs_cfg]       | [`preprocess_cityscapes.py`][cs_ps]       | 2.975 / 500      | 19      | 1024 / 2048               |
| **PASCAL-Context** ([Source1][voc], [Source2][voc_context], [Paper][voc_ref]) | [`Images`][voc_images] [`Labels`][voc_labels]                                                          | [`voc2010_context.yaml`][voc_cfg] | [`preprocess_voc2010_context.py`][voc_ps] | 4.998 / 5.105    | 59      | 71-500 / 142-500          |
| **ADE20K** ([Source][ade], [Paper][ade_ref])                                  | [`Images+Labels`][ade_data]                                                                            | [`ade20k.yaml`][ade_cfg]          | [`preprocess_ade20k.py `][ade_ps]         | 20.210 / 2.000   | 150     | 96-2100 / 130-2100        |
| **COCO Stuff** ([Source][coco], [Paper][coco_ref])                            | [`Images(train)`][coco_train] [`Images(val)`][coco_val] [`Labels`][coco_labels]                        | [`coco_stuff.yaml`][coco_cfg]     | [`preprocess_cocostuff.py`][coco_ps]      | 118.287 / 5.000  | 171     | 51-640 / 59-640           |
| **LIP** ([Source][lip], [Paper][lip_ref])                                     | [`Images`][lip_images] (trainVal_Images.zip) [`Labels`][lip_labels] (TrainVal_parsing_annotations.zip) | [`lip.yaml`][lip_cfg]             | [`preprocess_lip.py`][lip_ps]             | 30.462 / 10.000  | 19      | 36-640 / 21-640           |

**Training:**

```bash
python src/semantic_segmentation/train.py experiment=ade20k/baseline
python src/semantic_segmentation/train.py experiment=cityscapes/baseline
python src/semantic_segmentation/train.py experiment=coco_stuff/baseline
python src/semantic_segmentation/train.py experiment=lib/baseline
python src/semantic_segmentation/train.py experiment=voc2010_context/baseline
```

# Custom Datasets and Training

1. Create a dataset configuration
   - copy `config/dataset/_template_.yaml`, place it in the `config/dataset/` folder and give it a unique name.
   - Fill in the template. For a detailed explanation, see the [dataset config documentation](https://github.com/MIC-DKFZ/ViData?tab=readme-ov-file#config-template) or check the examples in `config/dataset/`.
     - Specify the `Images` and `Labels` layer information (keep the layer names unchanged).
     - Define the splits adjusting paths and filename patterns, or providing a custom split file.
2. Create an experiment configuration
   - copy `config/experiment/_template_.yaml`, place it in the `config/experiment/` folder and give it a unique name.
   - Fill in the template, using the examples in `config/experiment/` as reference.
     - Select your dataset (the one you created under `config/dataset/`).
     - Set the target size and choose an augmentation policy.
     - All remaining fields are optional and can override default hyperparameters.
3. (Optional) adopt the `output_dir` in `configs/train.yaml`
4. Train a model
   ```
   src/semantic_segmentation/train.py experiment=my_experiment
   ```
5. Your results and checkpoints will be stored in `output_dir/Dataset_Name/Model_Name/Experiment_ID/Run_ID`

# Configuration Overview

Overview about all available config group options and how to apply them:

| **Config Group** | **Options (YAML files)**                                                                                    |
| ---------------- | ----------------------------------------------------------------------------------------------------------- |
| **logger**       | `tensorboard`, `wandb`                                                                                      |
| **model**        | `hrnet`, `hrnet_ocr`,                                                                                       |
| **optimizer**    | `SGD`, `ADAM`, `ADAMW`, `MADGRAD`                                                                           |
| **lr_scheduler** | `PolynomialLR`, `CosineAnnealing`, `CosineAnnealing_step`                                                   |
| **loss**         | `CE`, `wCE`, `RMI`, `wRMI`                                                                                  |
| **metric**       | `IoU`, `Dice`                                                                                               |
| **dataset**      | `cityscapes`, `ade20k`, `coco_stuff`, `lip`, `voc2010_context`,                                             |
| **experiment**   | `cityscapes/baseline`, `ade20k/baseline`, `coco_stuff/baseline`, `lip/baseline`, `voc2010_context/baseline` |
| **hydra**        | `default`, `quiet`                                                                                          |

```bash
python src/semantic_segmentation/train.py model=hrnet_ocr loss=RMI metric=Dice ...
```

# Logging and Checkpointing

Results and Checkpoints will be stored under `output_dir/Dataset_Name/Model_Name/Experiment_ID/Run_ID` and a typical run directory contains the following structure::

```yaml
logs/Cityscapes/hrnet/experiment_cityscapes.baseline__epochs_300__lr_0.04/2025-12-10_15-32-48_TTXAfd9y
    ├── .hydra                             # Hydra configuration
    │     ├── config.yaml                       # Final composed config for this run
    │     ├── hydra.yaml                        # Hydra-specific configuration
    │     └── overrides.yaml                    # List of overrides used for this run
    │
    ├── checkpoints                       # Model checkpoints
    │     ├── best_epoch200_IoU_epoch_0.79.ckpt # Checkpoint with the best validation metric
    │     └── last_epoch299_IoU_epoch_0.78.ckpt # Checkpoint from the final training epoch
    │
    ├── eval_2025-12-11_15-15-20_7uFjCvpS       # Optional evaluation run
    │     ├── eval.log                          # Evaluation log file
    │     ├── events.out.tfevents....           # TensorBoard log
    │     ├── hparams.yaml
    │     ├── metric_log_test.jsonl             # Logged test metrics
    │     └── test_results.csv                  # Metrics per input file
    ├── eval_...                          # Additional evaluation runs
    │     └── ...
    │
    ├── events.out.tfevents....           # TensorBoard log
    ├── hparams.yaml                      # Hyperparameters for this training run
    ├── metric_log_val.jsonl              # Validation metrics logged each epoch
    └── train.log                         # Training log file
```

To view the Tensorboard logs run:

```bash
tensorboard --logdir=<ckpt/dir>
```

# Evaluation and Inference

Output directories follow the structure:

```yaml
ckpt_dir = output_dir/Dataset_Name/Model_Name/Experiment_ID/Run_ID
# Example
ckpt_dir = logs/Cityscapes/hrnet/experiment_cityscapes.baseline__epochs_300__lr_0.04/2025-12-10_15-32-48_TTXAfd9y
```

**Evaluation**\
You can run evaluation by passing these checkpoint directories (replace ckpt/dir with the full path to the output directory of your training):

```bash
python src/semantic_segmentation/eval.py ckpt_dir=<ckpt/dir>
# Specify which checkpoint to use
python src/semantic_segmentation/eval.py ckpt_dir=<ckpt/dir> inference.ckpt_type=last
python src/semantic_segmentation/eval.py ckpt_dir=<ckpt/dir> inference.ckpt_type=best
# Disable TTA and patch wise inference
python src/semantic_segmentation/eval.py ckpt_dir=<ckpt/dir> inference.use_patch_inference=False
python src/semantic_segmentation/eval.py ckpt_dir=<ckpt/dir> inference.use_tta=True
```

**Inference**\
Prediction works similarly, but additionally requires specifying an input directory and an output directory:

```bash
python src/semantic_segmentation/predict.py ckpt_dir=<ckpt/dir> -i <input/dir> -o <output/dir>
# Specify which checkpoint to use
python src/semantic_segmentation/predict.py ckpt_dir=<ckpt/dir> -i <input/dir> -o <output/dir> inference.ckpt_type=last
python src/semantic_segmentation/predict.py ckpt_dir=<ckpt/dir> -i <input/dir> -o <output/dir> inference.ckpt_type=best # Default
# Disable/Enable TTA and patch wise inference
python src/semantic_segmentation/predict.py ckpt_dir=<ckpt/dir> -i <input/dir> -o <output/dir> inference.use_patch_inference=False
python src/semantic_segmentation/predict.py ckpt_dir=<ckpt/dir> -i <input/dir> -o <output/dir> inference.use_patch_inference=True # Default
python src/semantic_segmentation/predict.py ckpt_dir=<ckpt/dir> -i <input/dir> -o <output/dir> inference.use_tta=True
python src/semantic_segmentation/predict.py ckpt_dir=<ckpt/dir> -i <input/dir> -o <output/dir> inference.use_tta=False # Default
```

# Acknowledgements

<p align="left">
  <img src="imgs/Logos/HI_Logo.png" width="150"> &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="imgs/Logos/DKFZ_Logo.png" width="500">
</p>

This repository is developed and maintained by the Applied Computer Vision Lab (ACVL)
of [Helmholtz Imaging](https://www.helmholtz-imaging.de/).

This repository plugin was generated with [copier] using the [napari-plugin-template].

[ade]: http://sceneparsing.csail.mit.edu/
[ade_cfg]: config/dataset/ade20k.yaml
[ade_data]: http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip
[ade_ps]: src/semantic_segmentation/datasets/preprocessing/process_ade20k.py
[ade_ref]: https://openaccess.thecvf.com/content_cvpr_2017/papers/Zhou_Scene_Parsing_Through_CVPR_2017_paper.pdf
[coco]: https://github.com/nightrome/cocostuff?tab=readme-ov-file
[coco_cfg]: config/dataset/coco_stuff.yaml
[coco_labels]: http://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip
[coco_ps]: src/semantic_segmentation/datasets/preprocessing/preprocess_cocostuff.py
[coco_ref]: https://arxiv.org/pdf/1612.03716
[coco_train]: http://images.cocodataset.org/zips/train2017.zip
[coco_val]: http://images.cocodataset.org/zips/val2017.zip
[copier]: https://copier.readthedocs.io/en/stable/
[cs]: https://www.cityscapes-dataset.com/
[cs_cfg]: config/dataset/cityscapes.yaml
[cs_images]: https://www.cityscapes-dataset.com/file-handling/?packageID=3
[cs_labels]: https://www.cityscapes-dataset.com/file-handling/?packageID=1
[cs_ps]: src/semantic_segmentation/datasets/preprocessing/process_cityscapes.py
[cs_ref]: https://openaccess.thecvf.com/content_cvpr_2016/papers/Cordts_The_Cityscapes_Dataset_CVPR_2016_paper.pdf
[hrnet_cfg]: config/model/hrnet.yaml
[hrnet_imagenet]: https://1drv.ms/u/s!Aus8VCZ_C_33dKvqI6pBZlifgJk
[hrnet_paddle]: https://github.com/HRNet/HRNet-Image-Classification/releases/download/PretrainedWeights/HRNet_W48_C_ssld_pretrained.pth
[hrnet_paper]: https://arxiv.org/pdf/1904.04514
[hrnet_seg]: https://github.com/HRNet/HRNet-Semantic-Segmentation
[hrnet_weights]: https://github.com/HRNet/HRNet-Image-Classification?tab=readme-ov-file#imagenet-pretrained-models
[lip]: https://drive.google.com/drive/folders/1ZjNrTb7T_SsOdck76qDcd5OHkFEU0C6Q
[lip_cfg]: config/dataset/lip.yaml
[lip_images]: https://drive.google.com/drive/folders/1ZjNrTb7T_SsOdck76qDcd5OHkFEU0C6Q
[lip_labels]: https://drive.google.com/drive/folders/1ZjNrTb7T_SsOdck76qDcd5OHkFEU0C6Q
[lip_ps]: src/semantic_segmentation/datasets/preprocessing/process_lip.py
[lip_ref]: https://openaccess.thecvf.com/content_cvpr_2017/papers/Gong_Look_Into_Person_CVPR_2017_paper.pdf
[napari-plugin-template]: https://github.com/napari/napari-plugin-template
[ocr_cfg]: config/model/hrnet_ocr.yaml
[ocr_paper]: https://arxiv.org/pdf/1909.11065
[voc]: http://host.robots.ox.ac.uk/pascal/VOC/voc2010/index.html#devkit
[voc_cfg]: config/dataset/voc2010_context.yaml
[voc_context]: https://cs.stanford.edu/~roozbeh/pascal-context/
[voc_images]: http://host.robots.ox.ac.uk/pascal/VOC/voc2010/VOCtrainval_03-May-2010.tar
[voc_labels]: https://cs.stanford.edu/~roozbeh/pascal-context/trainval.tar.gz
[voc_ps]: src/semantic_segmentation/datasets/preprocessing/process_voc2010_context.py
[voc_ref]: https://www.cv-foundation.org/openaccess/content_cvpr_2014/papers/Mottaghi_The_Role_of_2014_CVPR_paper.pdf
