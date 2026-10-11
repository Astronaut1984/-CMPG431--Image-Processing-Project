# Exploratory Analysis

## Per Class Analysis

| Class  | Image Count | min_dimensions | max_dimensions | Imbalance? |
| ------ | ----------- | -------------- | -------------- | ---------- |
| 0      | 210         | 27x26          | 144x148        | T          |
| 1      | 2220        | 25x26          | 164x170        | F          |
| 2      | 2010        | 25x26          | 143x154        | F          |
| 3      | 1320        | 25x27          | 216x203        | F          |
| 4      | 1200        | 25x25          | 155x146        | F          |
| Global | 6960        | 25x25          | 216x203        | T          |

## File Naming

The images are named in a consistent format, with each file containing a unique identifier and the class label. This allows for easy organization and retrieval of images for analysis and training purposes.

Format: `<unique_class_id>_<image_set_number>_<image_number>.png`

Ex:

```
Training_Set/0, the first image of the first set is: 00000_00000_00000.png
Training_Set/1, the first image of the first set is: 00001_00000_00000.png
Training_Set/2, the first image of the first set is: 00010_00000_00000.png
Training_Set/3, the first image of the first set is: 00011_00000_00000.png
Training_Set/4, the first image of the first set is: 00035_00000_00000.png
```

## File Format

All images are in PNG format

## Color Mode

All images are in RGB color mode, with three channels representing red, green, and blue. There is no alpha channel present in the images.

## Background Style

The background of the images isn't consistent, the scenery in each image set varies, som images have a plain background (one color), while others have a complex background, the background is consistent within each image set.

# Contact Sheet
<!-- TODO: Fill in the approximate defect counts for each class -->
| Class | uneven lighting | glare | occlusion | blur |
| ----- | --------------- | ----- | --------- | ---- |
| 0     | X               | X     | X         | X    |
| 1     | X               | X     | X         | X    |
| 2     | X               | X     | X         | X    |
| 3     | X               | X     | X         | X    |
| 4     | X               | X     | X         | X    |
