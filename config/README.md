<p align="left">
  <img src="../imgs/Logos/HI_Title.png" >
</p>

# Walkthrough of the Config Jungle

This repository uses [Hydra](https://hydra.cc/) for experiment configuration and management.
Because Hydra is central to how models, datasets, and training runs are configured, this section provides an overview of how to work with it effectively.
Hydra simplifies experiment management and makes it easy to add new models, datasets, and settings without modifying core code.
Hydra builds on [OmegaConf](https://omegaconf.readthedocs.io/en/2.1_branch/) , which provides the underlying YAML handling.
Both are briefly introduced below.

## Hydra Basics

<details><summary>Click to expand/collapse</summary>
<p>

**Hydra and Config Groups:**
[Hydra](https://hydra.cc/)  automatically loads and composes configuration files and allows dynamic overrides from the command line.
Configuration files in this repository are stored as YAML files in the `config/` directory.
The main training configuration is defined in `config/train.yaml`.
Hydra organizes configuration files into config groups, which are simply folders inside the `config/` directory.
Each folder contains multiple alternative configuration files, and one file from each group is selected when you run an experiment.

```yaml
config/
├── model/   # Contains all available models
│   ├── hrnet.yaml
│   ├── hrnet_ocr.yaml
│   └── …
├── dataset/ # Contains all available datasets
│   ├── cityscapes.yaml
│   ├── coco_stuff.yaml
└── …
```

- `config/model/` → which model definition to use: `python train.py model=hrnet`
- `config/dataset/` → which dataset definition to use:  `python train.py dataset=cityscapes`

**Job Configuration:**
Hydra creates the [job configuration](https://hydra.cc/docs/1.0/configure_hydra/job/) by composing
the configuration files from the different configuration groups.
Basically, one config file from each config group is used in this process
(as an exception, a config group can be declared as optional, this will then only be used if it is
explicitly defined).

**Default List:**
To tell hydra how to compose the job configuration,
a [default list](https://hydra.cc/docs/tutorials/basic/your_first_app/defaults/) is used, which
specifies which configuration file from which configuration group should be used and in which order
they are composed. **The order matters:** files listed later can override values from earlier ones.
The default list in this repository is defined in `config/train.yaml` and the defaults are defined like this:

```yaml
defaults:
  - _self_
  # Global settings
  - hydra: default
  - settings: default
  - environment: local
  # Logging
  - logger: tensorboard
  # Model and Training
  - model: hrnet
  - trainer: default
  - optimizer: SGD
  - lr_scheduler: PolynomialLR
  - loss: CE
  - metric: IoU
  # Dataset
  - dataset: ???
  # Augmentation
  - augmentation/train: shape_flip_color_spatial
  - augmentation/val: shape
  - augmentation/test: norm
  - augmentation/cfg: default
    # Experiment override
  - optional experiment:
```

**Commandline Syntax:**
To change the used config file of a config group, the corresponding entry in the default list can be
changed in the *train.yaml*, or the entry can be overwritten from the commandline.
Hydra's [commandline syntax](https://hydra.cc/docs/advanced/override_grammar/basic/#working-with-your-shell)
is straight forward and elements can be changed, added or removed in the following ways.
Thereby this syntax is the same for single parameters like *batch_size* as well as for config files
from config groups like *model*.

```shell
python training.py  parameter_to_change=<new_value>  +parameter_to_add=<a_value>  ~parameter_to_delete
#Example for single parameters
python training.py  batch_size=3 +extra_lr=0.001 ~momentum
#Example for config groups
python training.py  model=hrnet_ocr +parameter_group=default ~environment
```

**Object Instantiation:**
Another important concept of Hydra is the ability
to [instantiate objects](https://hydra.cc/docs/advanced/instantiate_objects/overview/).
This enables to fully define classes in the config files and then instantiate them in the code.
This makes this repository easy to change and flexible to extend without having to search yourself
through the implementation.

```python3
example.py
─────────────────────────────
my_optimizer = hydra.utils.instantiate(cfg.optimizer)
my_metric = hydra.utils.instantiate(cfg.metric)
```

This was only a short introduction how to use hydra to work with this repository.
For more information on Hydra, check out the official docs or one of the following sources, which
provide some nice insights into Hydra
([source1](https://github.com/lkhphuc/lightning-hydra-template),
[source2](https://www.sscardapane.it/tutorials/hydra-tutorial/),
[source3](https://towardsdatascience.com/complete-tutorial-on-how-to-use-hydra-in-machine-learning-projects-1c00efcc5b9b)
and
[source4](https://github.com/ashleve/lightning-hydra-template)).

</p>
</details>

## OmegaConf in a Nutshell

<details><summary>Click to expand/collapse</summary>
<p>

Hydra uses the package [OmegaConf](https://omegaconf.readthedocs.io/en/2.1_branch/) to handle \*
.yaml\* files.
OnegaConf gives a lot of possibilities to work with *.yaml* files, but since hydra manages this for
you in the background you do not need much of it for a basic use.
If you need further functionality, for example if you manually want to load or save files look
at the official [OmegaConf docs](https://omegaconf.readthedocs.io/en/2.1_branch/).
The [**Access and
Manipulation**](https://omegaconf.readthedocs.io/en/latest/usage.html#access-and-manipulation) of
the cfg in python is straight forward:

```yaml
example.yaml
─────────────────────────────
Parameters:
  lr:     0.01
  epochs: 100
  whatever:
    - 42
    - ...
```

```python3
main.py
─────────────────────────────
from omegaconf import OmegaConf

...
# For the example load the cfg manually, which is normally done automatically by hydra
cfg = OmegaConf.load("example.yaml")

# Access over object and dictionary style
lr = cfg.Parameters.lr
lr = cfg["Parameters"]["lr"]

# Manipulation in the same way
cfg.Parameters.epochs = 300
cfg["Parameters"]["epochs"] = 300

# The same goes for accessing lists
x = cfg.Parameters.whatever[0]
```

[**Variable
interpolation**](https://omegaconf.readthedocs.io/en/latest/usage.html#variable-interpolation) is
another important concept of Hydra and Omegaconf.
When defining config files the situation will occur that variables from other config files are
needed.
For example for defining the last layer of a model, the number of classes, which is defined in the
specific dataset configs, may be needed.
Therefore, variable interpolation is used, which can be seen as a link to a position in the config,
that is resolved at runtime.
Therefore, the variable is resolved from the dataset which used the current job and no conflicts
occur between different dataset configs and the model config.
Variable interpolation is done with the following syntax:`${path.to.another.node.in.the.config}`.
and in that case the value will be the value of that node.

```yaml
dataset/a_dataset.yaml
─────────────────────────────
  #@package _global_
...
dataset:
  num_classes: 24
```

```yaml
model/a_model.yaml
─────────────────────────────
  #@package _global_
...
num_output_classes: ${dataset.number_classes} # num_output_classes will have the value 24 at runtime
```

</p>
</details>

## YAML in a Nutshell

<details><summary>Click to expand/collapse</summary>
<p>

This is only a short introduction to YAML and only shows its basic syntax. This should be enough for
defining your own yaml files, but if you need more information they can be
found [here](https://docs.ansible.com/ansible/latest/reference_appendices/YAMLSyntax.html) for
example.
The following examples are for Yaml in combination with OmegaConf and may not work for yaml alone.

Some  **Basic Assignments** are shown here:

```yaml
example.yaml
─────────────────────────────
# Comments in yaml
number: 10                   # Simple value, works for int and float.
string: Text|"Text"          # Strings, Quotation marks are not necessarily required.
empty: None| |Empty|Null
explicit_Type: !!float 1     # Explicitly defined type. works as well for other types like str etc.
missing_vale: ???            # Missing required value. The  has to be given e.g. from the commandline.
optional opt_value:          # Optional Value. Can be empty or ???, and will only be considered if it has a value.
value2: ${number}            # Value interpolation (takes the value of attribute number, in this
                             # case 10). $ indicates reference and {} is required.
value3: "myvalue ${number}"  # String interpolation, same as value interpolation just with string output.
booleans: on|off|yes|no|true|false|True|False|TRUE|FALSE    #multiple possibilities to define boolean values.
```

**List** are defined in the following way:

```yaml
alist:
  - elem1                      # Elements need to be on the same indentation level
  - elem2                      # There needs to be a space between dash and element
  - ...
samelist: [ elem1, elem2, ... ]               # The same list can also be defined with this syntax

val_interpolation: ${alist[0]}                # Get the value of alist at position 0
```

**Dictionaries** are defined in the following way:

```yaml
adict:
  key1: val1                    # Keys must be indented
  key2: val2                    # There has to be a space between colon and value
  ...                           # Each key may occur at most once
samedict: { key1: val1, key2: val2, ... }     # The same dict can also be defined with this syntax

val_interpolation: ${adict.key1}              # Get the value of adict at key1
```

For more complex files you will end up with lists of dictionaries and dictionaries of list and
mixtures of both. But basically that's it!

</p>
</details>

# Configure the Configuration

## 1. Main Configuration `train.yaml`

This file defines default config groups:

```yaml
defaults:
  - hydra: default
  - settings: default
  - environment: local
  - logger: tensorboard
  - model: hrnet
  - trainer: default
  - optimizer: SGD
  - lr_scheduler: PolynomialLR
  - loss: CE
  - metric: IoU
  - dataset: ???
  - augmentation/train: shape_flip_color_spatial
  - augmentation/val: shape
  - augmentation/test: norm
  - augmentation/cfg: default
  - optional experiment:
```

Hydra merges these from top to bottom.
To switch components:

```bash
python train.py model=hrnet_ocr dataset=Cityscapes optimizer=AdamW
```

## 2. Configuration Groups Overview

| **Config Group** | **Options (YAML files)**                                                                                                             |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| **logger**       | `tensorboard.yaml`, `wandb.yaml`                                                                                                     |
| **trainer**      | `default.yaml`                                                                                                                       |
| **model**        | `hrnet.yaml`, `hrnet_ocr.yaml`,                                                                                                      |
| **optimizer**    | `SGD.yaml`, `ADAM.yaml`, `ADAMW.yaml`, `MADGRAD.yaml`                                                                                |
| **lr_scheduler** | `PolynomialLR.yaml`, `CosineAnnealing.yaml`, `CosineAnnealing_step.yaml`                                                             |
| **loss**         | `CE.yaml`, `wCE.yaml`,                                                                                                               |
| **metric**       | `IoU.yaml`,                                                                                                                          |
| **dataset**      | `cityscapes.yaml`, `ade20k.yaml`, `coco_stuff.yaml`, `lip.yaml`, `voc2010_context.yaml`,                                             |
| **experiment**   | `ade20k/baseline.yaml`, `cityscapes/baseline.yaml`, `coco_stuff/baseline.yaml`, `lip/baseline.yaml`, `voc2010_context/baseline.yaml` |
| **hydra**        | `default.yaml`, `quiet.yaml`                                                                                                         |

## 3. Global Training Hyperparameters

These can be overridden from CLI or experiment configs:

```yaml
lr: 0.01
epochs: 200
momentum: 0.9
weight_decay: 0.0005

batch_size:
  train: 8
  val: 8
  test: 8

num_workers: 10
tag: ""
```

Override example:

```bash
python train.py lr=0.007 batch_size.train=32
```

## 4. Paths

Paths are derived dynamically from Hydra's runtime directory it is recommended to adopt them to your environment:

```yaml
output_dir: ${hydra:runtime.cwd}/logs # saving logs & checkpoints
root_weights: ${hydra:runtime.cwd}/pretrained_weights # locating pretrained model weights
```

## 5. Training Settings

```yaml
training:
  sampling: False
  random_sampling: 0.3
  pseudo_validation: False
  num_steps:
    train: 250
    val: 125
```

## 6. Inference / TTA Settings

```yaml
inference:
  ckpt_type: best # best | last
  mode: batch_parallel
  use_patch_inference: True
  use_tta: True
  batch_size: ${batch_size}
  scales: [0.5, 1.0, 1.5]
```

## 7. Augmentation Pipelines

The Augmentation pipelines are applied automatically, but you have to define the setting:

```yaml
augmentation:
  cfg: #crop_pad | resize | resize_short_crop | null
    target_size: [512, 1024]   # (H, W) of the training crop / resize target
    policy: crop_pad           # Reshape policy (to target_size), one of [crop_pad | resize | resize_short_crop | null]:
                               #   crop_pad          - crop to target_size and pad if needed
                               #   resize            - resize directly to target_size
                               #   resize_short_crop - resize short side to target_size (keep aspect ratio), then crop
                               #   null              - do not reshape
    scale: [0.5, 2.0]          # random scaling range
    vflip: False               # random vertical flip
    hflip: True                # random horizontal flip
    spatial_intensity: 0.4     # strength of spatial augmentations (0.0 = disabled)
    color_intensity: 0.4       # strength of color augmentations (0.0 = disabled)
```

# Acknowledgements

```yaml


```

```bash

```

<p align="left">
  <img src="../imgs/Logos/HI_Logo.png" width="150"> &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="../imgs/Logos/DKFZ_Logo.png" width="500">
</p>

This Repository is developed and maintained by the Applied Computer Vision Lab (ACVL)
of [Helmholtz Imaging](https://www.helmholtz-imaging.de/).
