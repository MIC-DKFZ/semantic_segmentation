<p align="left">
  <img src="imgs/Logos/HI_Title.png" >
</p>

# Installation

```bash
git clone https://github.com/MIC-DKFZ/semantic_segmentation.git
cd semantic_segmentation
pip install -e ./
```

**Note**: PyTorch may require a manual installation depending on your OS/GPU. Follow the instructions [here](https://pytorch.org/get-started/locally/#start-locally).

# TODOS

Task Manager:

- Patching
- Augmentation
- Reduction
- Save
- Viz

Release Plan:

- 0.0 Template

- 1.0 Semantic Segmentation + Benchmarks

- 1.1 Advanced Benchmarks

- 2.0 Multilabel Segmentation

- inference w/o pretrained weights

- organize output:

  - what is needed for testing/inference?
  - what's is validation?
  - what is logging?
  - logging: Dataset/Model/Experiment/ID/...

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

| Model | Dataset             | best (w/o tta)       | best (w/ tta)         | last (w/o tta)        | last (w/ tta)        |
| ----- | ------------------- | -------------------- | --------------------- | --------------------- | -------------------- |
| HRNet | Cityscapes          | 80.30 / 81.05 /      | 80.83 / 81.72 /       | 80.04 / 80.95 /       | 80.79 / 81.77 /      |
| HRNet | Cityscapes (npatch) | 80.60 / 81.65 /80.88 | 81.25 / 82.26 /       | 80.34 / 81.51 / 81.2  | 81.19/ 82.28 /       |
| HRNet | PASCAL-Context      | 54.75 /54.36 /54.31  | 54.75 / 54.36 / 54.31 | 54.66 / 54.78 / 54.96 | 54.66 / 54.78/ 54.96 |
| HRNet | ADE20K              | / /                  | / /                   | / /                   | / /                  |
| HRNet | COCO Stuff          | / /                  | / /                   | / /                   | / /                  |
| HRNet | LIP                 | / /                  | / /                   | / /                   | / /                  |

# Models

1. Download the weights a place them in the `pretrained_weights` folder
2. Change the

| Model                                             | Download Weights                                                                    | Config File                 |
| ------------------------------------------------- | ----------------------------------------------------------------------------------- | --------------------------- |
| HRNet ([Source][hrnet_seg], [Paper][hrnet_paper]) | [`Source`][hrnet_weights] [`ImageNet`][hrnet_imagenet] [`PaddleClas`][hrnet_paddle] | [`hrnet.yaml`][hrnet_cfg]   |
| OCR ([Source][hrnet_seg], [Paper][ocr_paper])     | ⇑ Use HRNet weights above ⇑                                                         | [`hrnet_ocr.yaml`][ocr_cfg] |

# Datasets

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
| **COCO Stuff** ([Source][coco], [Paper][coco_ref])                            | [`Images(train)`][coco_train] [`Images(val)`][coco_val] [`Labels`][coco_labels]                        | [`coco_stuff.yaml`][coco_cfg]     | [`preprocess_cocostuff.py`][coco_ps]      | 118.287 / 5.000  | 172     | 51-640 / 59-640           |
| **LIP** ([Source][lip], [Paper][lip_ref])                                     | [`Images`][lip_images] (trainVal_Images.zip) [`Labels`][lip_labels] (TrainVal_parsing_annotations.zip) | [`lip.yaml`][lip_cfg]             | [`preprocess_lip.py`][lip_ps]             | 30.462 / 10.000  | 19      | 36-640 / 21-640           |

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
