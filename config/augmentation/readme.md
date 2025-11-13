# Data Augmentation

# Shape Pipeline

> - select a `target_size`
> - select a `policy`

The shape pipeline ensures that all model inputs have a consistent spatial size defined by target_size.
During testing and inference, it also ensures that model predictions are restored to the original image dimensions for correct evaluation or visualization.

| Shape Policy      | Train / Validation Behavior (Image & Label)                                 | Test / Inference Behavior (only Image)                                                               |
| ----------------- | --------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| resize            | `Resize` to target_size                                                     | `Resize` input to target_size, then `Resize` prediction back to original_size                        |
| crop_pad          | `PadIfNeeded`, than `RandomCrop` to target size                             | `PadIfNeeded`, Predict Image `Patchwise`, then `CropIfNeeded` to original_size                       |
| resize_short_crop | `ResizeShort`(shorter side → target_size), then `RandomCrop` to target size | `ResizeShort`(shorter side → target_size), Predict Image `Patchwise`, then `Resize` to original_size |

> - `Resize`: Resizes the image to a fixed `target_size`.
> - `PadIfNeeded`: Pads the image if it is smaller than the `target_size` in any dimension (reflect during train, constant during val).
> - `RandomCrop`: Extracts a random patch of size `target_size` from the image.
> - `ResizeShort`: Resizes the shorter image side to match the `target_size`, preserving aspect ratio.
> - `Patchwise`: Processes the image in overlapping patches of size `target_size` and aggregates the predictions.
> - `CropIfNeeded`: Reverses any prior padding by cropping the image back to its original spatial extent.
