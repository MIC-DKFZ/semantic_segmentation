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

| Dataset            | Reference                                                  | Download                                                                                               | Size (train/val) | Classes | preprocessing_script          |
| ------------------ | ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ---------------- | ------- | ----------------------------- |
| **Cityscapes**     | [Website][cs], [Paper][cs_ref]                             | [`Images`][cs_images] [`Labels`][cs_labels]                                                            | 2.975 / 500      | 19      | preprocess_cityscapes.py      |
| **PASCAL-Context** | [Website1][voc], [Website2][voc_context], [Paper][voc_ref] | [`Images`][voc_images] [`Labels`][voc_labels]                                                          | 4.998 / 5.105    | 59      | preprocess_voc2010_context.py |
| **ADE20K**         | [Website][ade], [Paper][ade_ref]                           | [`Images+Labels`][ade_data]                                                                            | 20.2010/2.000    | 150     | preprocess_ade20k.py          |
| **COCO Stuff**     | [Website][coco], [Paper][coco_ref]                         | [`Images(train)`][coco_train] [`Images(val)`][coco_val] [`Labels`][coco_labels]                        | 118.287/5.000    | 182     | preprocess_cocostuff.py       |
| **LIB**            | [Website][lib], [Paper][lib_ref]                           | [`Images`][lib_images] (trainVal_Images.zip) [`Labels`][lib_labels] (TrainVal_parsing_annotations.zip) | 30.462/10.000    | 19      | preprocess_lib.py             |

# Acknowledgements

<p align="left">
  <img src="imgs/Logos/HI_Logo.png" width="150"> &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="imgs/Logos/DKFZ_Logo.png" width="500">
</p>

This repository is developed and maintained by the Applied Computer Vision Lab (ACVL)
of [Helmholtz Imaging](https://www.helmholtz-imaging.de/).

This repository plugin was generated with [copier] using the [napari-plugin-template].

[ade]: http://sceneparsing.csail.mit.edu/
[ade_data]: http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip
[ade_ref]: https://openaccess.thecvf.com/content_cvpr_2017/papers/Zhou_Scene_Parsing_Through_CVPR_2017_paper.pdf
[coco]: https://github.com/nightrome/cocostuff?tab=readme-ov-file
[coco_labels]: http://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip
[coco_ref]: https://arxiv.org/pdf/1612.03716
[coco_train]: http://images.cocodataset.org/zips/train2017.zip
[coco_val]: http://images.cocodataset.org/zips/val2017.zip
[copier]: https://copier.readthedocs.io/en/stable/
[cs]: https://www.cityscapes-dataset.com/
[cs_images]: https://www.cityscapes-dataset.com/file-handling/?packageID=3
[cs_labels]: https://www.cityscapes-dataset.com/file-handling/?packageID=1
[cs_ref]: https://openaccess.thecvf.com/content_cvpr_2016/papers/Cordts_The_Cityscapes_Dataset_CVPR_2016_paper.pdf
[lib]: https://drive.google.com/drive/folders/1ZjNrTb7T_SsOdck76qDcd5OHkFEU0C6Q
[lib_images]: https://drive.google.com/drive/folders/1ZjNrTb7T_SsOdck76qDcd5OHkFEU0C6Q
[lib_labels]: https://drive.google.com/drive/folders/1ZjNrTb7T_SsOdck76qDcd5OHkFEU0C6Q
[lib_ref]: https://openaccess.thecvf.com/content_cvpr_2017/papers/Gong_Look_Into_Person_CVPR_2017_paper.pdf
[napari-plugin-template]: https://github.com/napari/napari-plugin-template
[voc]: http://host.robots.ox.ac.uk/pascal/VOC/voc2010/index.html#devkit
[voc_context]: https://cs.stanford.edu/~roozbeh/pascal-context/
[voc_images]: http://host.robots.ox.ac.uk/pascal/VOC/voc2010/VOCtrainval_03-May-2010.tar
[voc_labels]: https://cs.stanford.edu/~roozbeh/pascal-context/trainval.tar.gz
[voc_ref]: https://www.cv-foundation.org/openaccess/content_cvpr_2014/papers/Mottaghi_The_Role_of_2014_CVPR_paper.pdf
