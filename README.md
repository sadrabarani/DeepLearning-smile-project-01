# Smile detection on GENKI-4K

A PyTorch smile detector trained on [GENKI-4K](https://inc.ucsd.edu/mplab/398/) (4,000 face images, with yaw, pitch, and roll in `labels.txt`), then run on video. The checkpoint used in the demo is MobileNetV2. Experiments ran on a GTX 1650 Ti with PyTorch 2.5.1+cu121.

The interactive comparison of every run is in [`DeepLearning-smile-project-01/`](https://sadrabarani.github.io/DeepLearning-smile-project-01/).

## Demo

The webcam script draws the SSD face box and the smile score. Detection runs every three frames. Labels are English because `cv2.putText` has no Persian font.

<p align="center">
  <img src="docs/demo-no-smile.png" width="46%" alt="Webcam frame labeled No smile at 0.98" />
  <img src="docs/demo-smile.png" width="46%" alt="Webcam frame labeled Smile at 1.00" />
</p>

```bash
python webcam_demo.py 0 output/annotated.mp4
python webcam_demo.py input.mp4 output/annotated.mp4
```

## Results

The split is fixed before face detection: 2,800 train, 600 validation, 600 test, stratified by smile, seed 42. Each model picks its own decision threshold on validation only (accuracy, with F1 as the tie-break). Test accuracy below is on detected faces. End-to-end also counts a missed face as wrong.

<p align="center">
  <img src="docs/all-runs.png" width="100%" alt="Table of validation accuracy, test accuracy, smile F1, end-to-end accuracy, threshold, and best epoch for every run" />
</p>

| Model | Input | Threshold | Validation | Test | Smile F1 | End-to-end |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CNN, square crop | 96 | 0.50 | 93.5% | 91.2% | 91.5% | 91.2% (600/600) |
| CNN, aligned eyes | 96 | 0.40 | 93.3% | 92.3% | 92.7% | 92.2% (1 missed face) |
| ResNet18 | 224, square | 0.40 | 92.8% | 91.5% | 92.2% | 91.5% |
| DenseNet121 | 224, square | 0.50 | 94.7% | 92.5% | 93.1% | 92.5% |
| EfficientNet-B0 | 224, square | 0.45 | 92.3% | 91.2% | 92.0% | 91.2% |
| MobileNetV2, seed 42 | 224, square | 0.40 | 94.8% | 94.2% | 94.7% | 94.2% |
| MobileNetV2, seed 17 | 224, square | 0.50 | 95.2% | 94.2% | 94.5% | 94.2% |
| MobileNetV2, seed 73 | 224, square | 0.55 | 95.5% | 93.8% | 94.2% | 93.8% |

MobileNetV2 was chosen for the video because, among the seed-42 runs, it had the highest validation accuracy (94.8%). The same training was then repeated at seeds 17 and 73. Mean test accuracy across the three seeds is **94.1%**, standard deviation **0.2%**.

On the selected run the test matrix is 255 true no-smile, 21 false smile, 14 missed smile, 310 true smile. Leaving the threshold at 0.5 would have scored 93.7% on that same test set instead of 94.2%.

<p align="center">
  <img src="docs/selected-mobilenet.png" width="100%" alt="Selected MobileNetV2: confusion matrix, validation threshold sweep, accuracy by yaw and pitch, and eye-alignment comparison" />
</p>

Validation sweep for that model (accuracy is the criterion):

| Threshold | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation accuracy | **94.8%** | 94.3% | 94.5% | 94.3% | 94.3% |

Absolute head pose, selected MobileNet, test set:

| Range | Yaw | Pitch |
| --- | ---: | ---: |
| 0° to 15° | 94.2% of 445 | 94.4% of 557 |
| 15° to 30° | 93.8% of 129 | 92.1% of 38 |
| 30° and above | 96.2% of 26 | 80% of 5 |

Yaw stays close across the three bins. Pitch above 30° is only 5 images, so 80% is too small a sample to conclude from.

Eye alignment did not help this CNN by a meaningful amount. On the 599 test images both crops detected, at a fixed threshold of 0.5, square accuracy is 91.2% and aligned-eyes accuracy is 91.3%. Validation was also higher for the square crop (93.5% vs 92.5%), so the pretrained models were trained on the square crop. A sample pair is in `output/alignment_preview.jpg`.

Charts written by `evaluate.py`:

<p align="center">
  <img src="output/comparison_accuracy.png" width="70%" alt="Bar chart of test accuracy for each model" />
</p>
<p align="center">
  <img src="output/mobilenet_curves.png" width="46%" alt="MobileNetV2 training and validation curves" />
  <img src="output/mobilenet_confusion.png" width="46%" alt="MobileNetV2 confusion matrix" />
</p>
<p align="center">
  <img src="output/yaw_accuracy.png" width="70%" alt="Test accuracy by yaw angle" />
</p>

Per-run logs, including the threshold sweep, are in `output/comparison.json` and `models/runs/*/meta.json`.

### First version

An earlier split dropped images with no face before splitting, stretched the crop to 96×96, and always used a threshold of 0.5. On 600 test images from that split:

| Model | Accuracy | Smile F1 | No-smile F1 |
| --- | ---: | ---: | ---: |
| CNN | 93.8% | 94.1% | 93.5% |
| MobileNetV2 | 79.7% | 82.2% | 76.4% |

Those numbers are in `output/baseline_legacy.json`. They are not comparable to the table above: the test images differ, and the new square crop is not the stretched 96 crop. MobileNet was weak there because 96 is small for ImageNet weights, the head learning rate started too high, and there was no schedule.

## What the code does

1. `prepare_data.py` reads labels and pose, builds the split, and saves one SSD square crop and one YuNet-aligned face per image. Coverage was 3,998 / 4,000 for both methods. The two square-crop failures are listed in `data/failed.txt`.
2. `train/train_cnn.py` trains the same CNN from scratch on each crop at input 96, with the original Adam settings, so the only difference is the crop.
3. `train/train_mobilenet.py` and `train/train_finetune.py` train on the better crop (square) at input 224. ResNet18, DenseNet121, and EfficientNet-B0 start from ImageNet weights. None of those weights were trained on GENKI.
4. `evaluate.py` writes the threshold, accuracy, F1, confusion matrix, end-to-end accuracy, and accuracy by pose.
5. `webcam_demo.py` loads `models/selected.json` and uses the same crop and ImageNet normalization as training.
6. `run_bonus.py` runs the path above in one shot and skips a run that already finished.

The required CNN has four conv blocks (32, 64, 128, 256), BatchNorm, dropout 0.5, and one logit. The pretrained models train the head alone for a few epochs, then unfreeze the last backbone stage, with warmup and cosine decay. Frozen BatchNorm layers stay in eval. Training augmentation is horizontal flip, a small rotation, and brightness and contrast, and it is applied only to the training set.

The square crop uses a 20% margin, replicates the edge when the box hits the border, then resizes. YuNet supplies five landmarks, and a similarity transform puts the eyes horizontal. YuNet is used only for that bonus crop. The detector for the square crop is OpenCV's SSD ResNet-10, confidence 0.5.

## Run

```bash
pip install -r requirements.txt
python prepare_data.py
python run_bonus.py
python evaluate.py
python webcam_demo.py input.mp4 output/annotated.mp4
```

`python evaluate.py legacy cnn` and `python evaluate.py legacy mobilenet` still score the first-version weights on `data/processed.npz`.

Weights, the dataset, and local videos are not in this repository (see `.gitignore`). Put these next to the code before training or running the demo:

- `data/GENKI-4K/files` and `data/GENKI-4K/labels.txt`
- `models/deploy.prototxt` and `models/res10_300x300_ssd_iter_140000.caffemodel` (SSD)
- `models/face_detection_yunet_2023mar.onnx` (eye landmarks)
- ImageNet checkpoints: `models/resnet18-f37072fd.pth`, `models/densenet121-a639ec97.pth`, `models/efficientnet_b0_imagenet-7f5810bc.pth`

MobileNetV2 weights come from torchvision. The EfficientNet-B0 file was taken from a GitHub mirror because `download.pytorch.org` was unavailable, and it is stored under the real hash name (`sha256=7f5810bc…`). It loads into `efficientnet_b0` with no missing keys.

## Layout

```
prepare_data.py          split, square crop, YuNet alignment
train/                   CNN, MobileNetV2, and the other fine-tunes
evaluate.py              metrics, plots, threshold choice
webcam_demo.py           video or webcam
run_bonus.py             one-shot training path
index.html               comparison of every run
models/selected.json     checkpoint and threshold used by the demo
models/runs/             hist.json and meta.json per run
output/                  plots, comparison.json, alignment preview
data/manifest.csv        split plus yaw, pitch, and roll
```

## Sources

- Dataset: GENKI-4K, UCSD MPLab, https://inc.ucsd.edu/mplab/398/
- Square-crop detector: OpenCV DNN, SSD with ResNet-10
- Eye landmarks: OpenCV Zoo, YuNet, MIT license, https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- Initial weights for MobileNetV2, ResNet18, DenseNet121, and EfficientNet-B0: ImageNet via torchvision, not earlier training on GENKI

The CNN, the training loop, and the test logic belong to this project. YuNet and the ImageNet weights are used only in the bonus models.
