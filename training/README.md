# Training the FRC 2026 detection model

The Jetson runtime routes every detection by **class name**, and two label
schemas are supported. `DetectorConfig.model_schema` in
`frc_perception/config.py` must name the schema the weights were trained
with; `run.py --check` FAILs if the model's class names do not match.

| schema | indices | data yaml | use it for |
|---|---|---|---|
| `legacy3` (default, unchanged) | `0 fuel`, `1 bumper_blue`, `2 bumper_red` | `data.yaml` | colour cameras; existing weights keep working |
| `fuel_robot` | `0 fuel`, `1 robot` | `data_fuel_robot.yaml` | mono cameras, or any setup where alliance colour is not trusted |

Do not rename classes and keep the index order stable across retrains so old
label files stay valid.

**Collision avoidance does not depend on colour.** Every robot, including
teammates and robots of unknown alliance, is an obstacle at runtime. With
`legacy3` weights the bumper colour is only a *vote* towards an alliance
(several consistent frames are needed before a robot counts as a confirmed
opponent). With `fuel_robot` weights, or with any **mono** camera, the
`bumper_*` predictions are collapsed to `robot` with **unknown** alliance
before tracking. A grayscale image carries no reliable red/blue signal, so
alliance is never inferred from brightness.

---

---

## 1. Dataset layout

Ultralytics requires exactly this structure. `labels/` mirrors `images/`
file-for-file, with `.txt` instead of the image extension.

```
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Label format, one line per object, coordinates **normalized to 0..1**
relative to image width/height:

```
<class_index> <x_center> <y_center> <width> <height>
```

```
0 0.4531 0.7120 0.0562 0.0900     # fuel
1 0.2010 0.6640 0.1800 0.0700     # bumper_blue
```

A rough starting point: **70% train / 20% val / 10% test**, split by
*scene* rather than by frame. Frames pulled from the same video clip are
nearly identical; putting some in train and some in val makes your
validation score a lie.

Aim for at least a few hundred instances per class, from more than one
venue and more than one lighting condition. Two thousand near-identical
frames from one practice field are worth less than three hundred varied
ones.

---

## 2. Labeling rules

Consistency matters more than perfection. An inconsistent dataset teaches
the model that the boundary is arbitrary, and it will produce boxes whose
bottom edge wanders — which directly corrupts range, because ranging uses
the **bottom edge** as the object's ground contact point.

### `fuel`

- Box the **visible extent** of the game piece, tight, no padding.
- The bottom edge is the most important edge in the dataset. It is what
  the range estimate is computed from. If the piece rests on the carpet,
  the bottom edge is where it meets the carpet.
- Do not "complete" a piece that is partly hidden — box what you can see.

### `bumper_blue` / `bumper_red`

- Box the **bumper region**, not the whole robot. The bumper is the part
  whose color identifies the alliance and whose bottom edge is a known
  height above the floor.
- One box per visible bumper face. A robot showing a corner presents two
  faces; a single box around both is acceptable if they are contiguous in
  the image, but be consistent about which you do.
- Never label a bumper you cannot determine the color of. Skip it, or make
  that image a background image.

### Hard cases — decide once, then be consistent

| situation | rule |
|---|---|
| **Partial visibility** | Label if roughly a third or more is visible and the class is unambiguous. Box only the visible part. |
| **Occlusion** | Box the visible portion. Do not guess the hidden extent. If a ball is split into two visible pieces by a bumper, one box around the visible whole. |
| **Cut off by the image edge** | Label it, boxed to the frame edge. The runtime rejects detections whose bottom edge touches the frame (`usable_bottom_max_frac`), so they cost nothing and their presence teaches the detector not to ignore edge objects. |
| **Multiple robots** | One box per robot bumper, even when robots overlap. Do not merge two robots into one box. |
| **Distant / tiny objects** | Label down to roughly 10–12 px. Below that, skip — sub-10 px boxes mostly teach noise, and the runtime's `max_range_m` throws them out anyway. |
| **Motion blur** | Label if the class is still recognizable to you. If you cannot tell, neither can the model. The OV9782 is global shutter, so heavy blur means the exposure is too long — fix that instead. |
| **Ambiguous color** | Skip the object entirely. A `bumper_red` labeled on a purple-looking bumper under stage lighting teaches the model to confuse alliances, which is the single worst failure this system can have. |
| **Reflections / screens** | Do not label a ball on a video screen or a reflection in the glass. Include such images as background images. |
| **Field elements that resemble fuel** | Do not label. Include them as background images so the model learns the difference. |

### Background images

Images with **no** objects of interest are valuable — they suppress false
positives. To use one, create an **empty `.txt` file** for it.

> An image with **no label file at all** is *skipped entirely* by YOLO. It
> is not a negative example. `validate_yolo.py` flags this because it is
> the most common silent dataset bug.

Aim for roughly 5–15% background images: empty carpet, the pit, crowds,
other field elements, red and blue objects that are not bumpers.

---

## 3. Train in Google Colab

Set **Runtime → Change runtime type → GPU** first.

```python
# Cell 1
!pip install -q ultralytics

# Cell 2 (optional — if the dataset lives in Drive)
from google.colab import drive
drive.mount('/content/drive')

# Cell 3
!git clone https://github.com/<your-team>/<this-repo>.git
%run <this-repo>/training/train_yolo_colab.py

# Cell 4 — the whole pipeline
run_all(dataset_zip='/content/drive/MyDrive/frc2026_dataset.zip',
        epochs=100,
        drive_dir='/content/drive/MyDrive/frc2026_models')
```

`run_all` performs, in order: install → extract → **validate the dataset**
→ write `data.yaml` → visualize sample annotations → train → validate →
confusion matrix and PR curves → verify class names → sample predictions
→ export `best.pt`.

Run the steps individually if you want to look at each one:

```python
root      = extract_dataset('/content/dataset.zip')
validate_dataset(root)          # raises on structural problems
visualize_samples(root)         # LOOK AT THIS. It catches half of all bugs.
data_yaml = write_data_yaml(root)
train(data_yaml, epochs=100, model='yolov8n.pt')
weights   = find_best_weights()
validate_model(weights, data_yaml)
verify_model_classes(weights)   # must print OK
predict_samples(weights, root)
export_best(weights, drive_dir='/content/drive/MyDrive/frc2026_models')
```

**Colab runtimes are deleted without warning.** Copy `best.pt` to Drive
*and* download it.

### Which model size

Start with `yolov8n`. It is the size that comfortably runs two camera
streams in real time on an Orin Nano. Move to `yolov8s` only after you
have measured actual FPS on the actual Jetson and found headroom — see
the TensorRT section of the top-level README.

### Reading the results

- **mAP50** is the honest headline number for this task.
- Per-class recall matters more than overall mAP: a model that finds every
  ball but half the bumpers is dangerous, because bumpers are obstacles.
- The **confusion matrix** is where `bumper_blue` ↔ `bumper_red` confusion
  shows up. Since every robot is now an obstacle, this confusion no longer
  decides what the robot drives into, but it still corrupts the confirmed
  opponent count used for strategy. **Robot recall** (any colour) is the
  safety number.

---

## 4. Validate before deploying

Locally, without Colab:

```bash
python training/validate_yolo.py --dataset ./dataset
python training/validate_yolo.py --model models/best.pt --data training/data.yaml
```

Then on the Jetson:

```bash
cp best.pt models/best.pt
python scripts/test_yolo_image.py --model models/best.pt --image data/samples/
python run.py --check          # confirms the class names match the runtime
```

`run.py --check` reports `model.classes` as FAIL if the names do not match
exactly. Fix that before anything else — every downstream layer depends on
it.

---

## 5. Converting an existing dataset to `fuel_robot` (nondestructive)

```bash
python training/convert_labels.py --src ../dataset --dst ../dataset_fuel_robot
python training/convert_labels.py --src ../dataset --dst ../dataset_mono --grayscale
```

The source is only read. The destination must be new (or empty) and must not
be inside the source. `bumper_blue` and `bumper_red` both become `robot`;
unknown class indices are reported in `conversion_manifest.json`, not
guessed. `--grayscale` writes gray content replicated to three channels,
which is exactly what the runtime feeds a 3-channel model from a mono camera
(`frc_perception/image_format.to_model_input`). Session folders
(`images/<split>/<session>/`) are preserved.

Train it:

```python
run_all(dataset_zip='/content/drive/MyDrive/dataset_fuel_robot.zip',
        epochs=100, schema='fuel_robot',
        drive_dir='/content/drive/MyDrive/frc2026_models')
```

```bash
python training/validate_yolo.py --dataset ../dataset_fuel_robot --schema fuel_robot
```

Then set `detector.model_schema = "fuel_robot"` (and the class names follow)
in the profile you run.

## 6. Held-out evaluation on mono recordings

Record **separate sessions** (another day, room or lighting) with the mono
camera and label them with the `fuel_robot` schema:

```
recordings/heldout/<session>/images/*.png
recordings/heldout/<session>/labels/*.txt
```

```bash
python training/evaluate_heldout.py --weights models/best.pt \
    --heldout recordings/heldout --training-dataset ../dataset_fuel_robot \
    --json heldout_report.json
```

It reports fuel and robot recall (IoU ≥ 0.5) per session and overall. It
refuses sessions whose names also appear in the training dataset, prints
`INSUFFICIENT DATA` below `--min-instances` labelled objects, and prints
**NOT EVALUATED** (exit 2) when weights, ultralytics or data are missing.
**Status in this repository: no trained weights and no held-out mono
recordings are included, so no recall has been measured.** Synthetic
images and the offline demo's simulated detections are not camera evidence.
