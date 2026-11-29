# Datasets for PJ03 detection training

This project trains a small YOLO detector on the class list in
`configs/training.yaml`. The default list is person plus common animals.
No dataset is downloaded at runtime and no cloud call is made. Download the
public archives once and point `scripts/prepare_dataset.py` at the local files.

## Important class note: tiger is not in COCO

COCO 2017 has 80 classes. It includes `person`, `elephant`, `cow`, `dog`,
`cat`, `bear`, `zebra`, `giraffe`, `horse`, and `sheep`. It does **not**
include `tiger`, `lion`, or `deer`. If those classes matter, mix in Open
Images V7 or a camera trap dataset. The converter skips unknown labels and
prints a count, so a COCO only run will simply have zero tiger boxes.

## Open sources

| Source | What it has | Size and access | License note |
|---|---|---|---|
| COCO 2017 detection | 80 classes, 118k train images, 5k val images | https://cocodataset.org/#download | Annotations are CC BY 4.0. Each image keeps its Flickr license, check before redistribution. |
| Open Images V7 | 600 boxable classes, includes Tiger, Lion, Deer, and most COCO animals | https://storage.googleapis.com/openimages/web/download_v7.html | Annotations are CC BY 4.0. Images are CC BY 2.0 or other open licenses per image. |
| Caltech Camera Traps | Camera trap frames with animals and empty frames | https://lila.science/datasets/caltech-camera-traps | Community Data License Agreement, permissive. Check the dataset page for the exact terms. |
| iWildCam (LILA) | Camera trap species, good for deer, bear, cat, and night frames | https://lila.science/datasets/iwildcam-2020-fgvc7 | Competition style license, research use. Confirm before redistribution. |
| CrowdHuman | Dense person boxes and visible body boxes | https://www.crowdhuman.org/download.html | Non commercial research license. Do not commit images. |

COCO archives used by the config:

```
https://images.cocodataset.org/zips/train2017.zip
https://images.cocodataset.org/zips/val2017.zip
https://images.cocodataset.org/annotations/annotations_trainval2017.zip
```

The annotation zip contains `annotations/instances_train2017.json` and
`annotations/instances_val2017.json`.

Open Images V7 annotations are separate CSVs:

```
class-descriptions-boxable.csv
train-annotations-bbox.csv
validation-annotations-bbox.csv
test-annotations-bbox.csv
```

Place the image files in one folder per source, for example
`data/raw/openimages/train`. The box CSV uses ImageID values that match the
image file stems.

## Class mapping

`scripts/prepare_dataset.py` reads `dataset.classes` from
`configs/training.yaml`. Only labels that resolve to that list are kept.
Matching is case insensitive and ignores underscores and hyphens.

| Config class | COCO category | Open Images display name | Notes |
|---|---|---|---|
| person | person | Person | Also accepts Human through the alias map |
| elephant | elephant | Elephant | In COCO and Open Images |
| cow | cow | Cattle | Open Images uses Cattle |
| tiger | missing | Tiger | COCO cannot supply this class |
| lion | missing | Lion | COCO cannot supply this class |
| deer | missing | Deer | COCO cannot supply this class |
| dog | dog | Dog | Both sources |
| cat | cat | Cat | Both sources |
| bear | bear | Bear | Both sources |
| zebra | zebra | Zebra | Both sources |
| giraffe | giraffe | Giraffe | Both sources |
| horse | horse | Horse | Both sources |
| sheep | sheep | Sheep | Both sources |

Edit the alias map inside `scripts/prepare_dataset.py` if a source uses a
different display name. Unknown labels are skipped and counted in the summary.

## Convert COCO

```powershell
python scripts/prepare_dataset.py `
  --config configs/training.yaml `
  --coco-json data/raw/coco/annotations/instances_train2017.json `
  --images data/raw/coco/train2017 `
  --output data/datasets/humans_animals `
  --dry-run
```

Remove `--dry-run` to write files. The script writes:

```
data/datasets/humans_animals/
  data.yaml
  images/train
  images/val
  images/test
  labels/train
  labels/val
  labels/test
```

## Convert Open Images

```powershell
python scripts/prepare_dataset.py `
  --config configs/training.yaml `
  --openimages-csv data/raw/openimages/train-annotations-bbox.csv `
  --images data/raw/openimages/train `
  --output data/datasets/humans_animals
```

The Open Images reader is best effort. It expects normalized `XMin`, `XMax`,
`YMin`, and `YMax` columns. If `class-descriptions-boxable.csv` sits next to
the annotation CSV it is used to turn label ids such as `/m/01g317` into
display names. Labels that still do not match a config class are skipped.

## Mixing sources

Run the converter once per source into the same output. Labels are rewritten
for files already copied, so use different output folders if you want to keep
sources separate, then merge the split folders. Keep the class order identical
because YOLO class ids are positional.

## Split policy

`dataset.val_fraction` and `dataset.test_fraction` control the split. The
split is deterministic with a fixed seed, so the same input gives the same
files. Images with zero mapped boxes are dropped. Images listed in the
annotations but missing on disk are reported and skipped.

## Privacy and git

`data/` is ignored by git. Do not commit dataset images, labels, or face
evidence. Keep raw archives outside the repository when possible.
