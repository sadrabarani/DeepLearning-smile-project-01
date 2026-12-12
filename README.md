# Report: smile detection in video

Deep learning course project. The goal is a smile detector on the GENKI-4K dataset, then a test on video. Training uses PyTorch. Experiments ran on a GTX 1650 Ti with PyTorch 2.5.1+cu121.

GENKI-4K has four thousand face images. In `labels.txt`, next to the smile label, the head pose is stored as yaw, pitch, and roll in radians.

## What the first version was

The first version had six pieces: face detection, cropping, a CNN trained from scratch, MobileNetV2, evaluation, and a video demo.

- Faces were found with OpenCV's pretrained detector: SSD with ResNet-10, confidence threshold 0.5.
- The crop used a 20% margin and was stretched to 96×96.
- The split was built after dropping images with no face: about 70% train, 15% validation, and 15% test, stratified by smile, seed 42.
- Augmentation (horizontal flip, small rotation, brightness and contrast) was applied only to training.
- The CNN had four conv blocks (32, 64, 128, 256) with BatchNorm, dropout 0.5, and one logit. The optimizer was Adam at 0.001 with weight decay 0.0001. Weights were chosen by the lowest validation loss, with early stopping.
- MobileNetV2 started from ImageNet weights. For five epochs only the head trained at 0.001, then the last blocks trained at 1e-5 and the head at 1e-4.
- The smile decision always used a threshold of 0.5.
- `webcam_demo.py` detected a face every three frames and wrote an English label on the frame.

Results of that version on 600 test images from the old split, at threshold 0.5:

| Model | Accuracy | Smile F1 | No-smile F1 |
| --- | ---: | ---: | ---: |
| CNN | 93.8% | 94.1% | 93.5% |
| MobileNetV2 | 79.7% | 82.2% | 76.4% |

Those numbers are in `output/baseline_legacy.json`. The CNN confusion matrix was: 266 true no-smile, 10 false smile, 27 missed smile, 297 true smile. For MobileNetV2: 197, 79, 43, 281.

## What was wrong and what changed

**MobileNet was weak.** An input of 96 is small for ImageNet weights, the head learning rate started too high, and there was no scheduler. The architecture stayed the same and the training changed: 224 crops, a first stage that trains only the classifier at 3e-4, then the full backbone at 3e-5 and the classifier at 3e-4, two warmup epochs followed by cosine decay, AdamW, and weight decay 1e-4. Frozen BatchNorm layers stay in eval so their statistics do not change during training.

**The split depended on the crop.** Changing the crop method changed the sets. The split is now on all 4000 original images, before face detection, with the same ratio and seed. Both crops are built from those rows. The manifest is `data/manifest.csv` and also stores yaw, pitch, and roll. In practice that is 2800 train, 600 validation, and 600 test.

**The crop was stretched.** The new crop is square: 20% margin, edge replication when the box hits the image border, then resize to 224. The old 96 crop remains only for the first-version weights.

**Eye angle was unused.** YuNet provides five facial landmarks, and a similarity transform puts the eyes horizontal at a fixed position. The output is 224×224. That tool is pretrained, its source is listed below, and it is used only in the bonus section. The required CNN is still trained from scratch in `train_cnn.py`.

**The threshold was fixed.** After training, five values from 0.40 to 0.60 are compared on validation only. The criterion is validation accuracy, with F1 as the tie-break. That threshold is then locked for the test set. The model itself is also chosen on validation, not on the test set. The choice is written to `models/selected.json`, and the video demo reads that file.

**Detection failures were outside the score.** Next to accuracy on detected faces, an end-to-end accuracy is also computed: a wrong label and a missed face both count as failures. The denominator is every image in that split.

**One training run was not enough.** The data split uses seed 42, and training is seeded too. The winning model was trained three times with seeds 42, 17, and 73, and the test mean and standard deviation are reported.

**There were only two models.** Next to the CNN and MobileNetV2, ResNet18, DenseNet121, and EfficientNet-B0 were added from ImageNet weights. The head trains alone for a few epochs, then the last backbone layer trains at 1e-4 and the head at 3e-4, with the same warmup and cosine schedule. None of the initial weights were trained on GENKI.

The EfficientNet-B0 weights were taken from a GitHub mirror because `download.pytorch.org` was unavailable, and saved under the real hash name: `models/efficientnet_b0_imagenet-7f5810bc.pth` with `sha256=7f5810bc…`. Two checks confirmed the file: it loaded into torchvision `efficientnet_b0` with no missing keys, and it produced confident predictions on GENKI images (a random model was about 0.5).

## What the system does now

1. `prepare_data.py` reads labels and pose, builds the split, and saves one SSD square crop and one YuNet-aligned face for every image.
2. `train_cnn.py` trains the same CNN once on the square crop and once on the aligned face, both at input 96. This comparison keeps the previous Adam optimizer so the only difference is the crop.
3. The crop with the higher validation score is used for the pretrained models. Here the square crop was better: 93.5% versus 92.5%.
4. `train_mobilenet.py` and `train_finetune.py` train on that crop at input 224.
5. `evaluate.py` writes the threshold, accuracy, F1, confusion matrix, end-to-end accuracy, and accuracy by pose angle.
6. `webcam_demo.py` runs the selected model on a video or webcam with the same crop and the same ImageNet normalization.

Runs live in `models/runs/`. `run_bonus.py` runs this path in one shot. A finished run is not trained again.

Detection coverage on the full dataset was 3998 of 4000 for both methods. Two images had no square crop and two had no alignment. The square-crop failures are listed in `data/failed.txt`.

## Results of the new version

Every number in this section is on the new split. They are not directly comparable to the first-version table, because the test images differ and the new square crop is not the stretched 96 crop.

Each model has its own threshold, chosen only from validation. Test accuracy is on detected faces. The end-to-end column also counts a missed face as wrong.

| Model | Input | Threshold | Validation accuracy | Test accuracy | Smile F1 | End-to-end |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CNN, square crop | 96 | 0.50 | 93.5% | 91.2% | 91.5% | 91.2% (600/600) |
| CNN, aligned eyes | 96 | 0.40 | 93.3% | 92.3% | 92.7% | 92.2% (1 image with no face) |
| ResNet18 | 224, square | 0.40 | 92.8% | 91.5% | 92.2% | 91.5% |
| DenseNet121 | 224, square | 0.50 | 94.7% | 92.5% | 93.1% | 92.5% |
| EfficientNet-B0 | 224, square | 0.45 | 92.3% | 91.2% | 92.0% | 91.2% |
| MobileNetV2, seed 42 | 224, square | 0.40 | 94.8% | 94.2% | 94.7% | 94.2% |

The model selected for video is MobileNetV2 with seed 42, because it had the highest validation accuracy. Its test matrix: 255 true no-smile, 21 false smile, 14 missed smile, 310 true smile. Keeping the threshold at 0.5 would have given this model 93.7% test accuracy instead of 94.2%.

Three seeds of the same MobileNet:

| Seed | Validation threshold | Test accuracy | Smile F1 |
| --- | ---: | ---: | ---: |
| 17 | 0.50 | 94.2% | 94.5% |
| 42 | 0.40 | 94.2% | 94.7% |
| 73 | 0.55 | 93.8% | 94.2% |

Mean test accuracy is 94.1% and the standard deviation is 0.2%.

### Eye alignment

To keep a different threshold from changing the result, the crop comparison uses the 599 shared test images at a fixed threshold of 0.5.

| Crop | Accuracy on shared images |
| --- | ---: |
| Square | 91.2% |
| Aligned eyes | 91.3% |

The gap is about 0.2 percentage points. The square crop was also higher on validation, so the pretrained models were trained on the square crop. Alignment is implemented and measured, but on this CNN and this data it did not raise accuracy by a meaningful amount. A side-by-side sample is in `output/alignment_preview.jpg`.

### Head pose

For the selected MobileNet, absolute angle in degrees:

| Range | yaw | pitch |
| --- | ---: | ---: |
| 0 to 15 | 94.2% of 445 | 94.4% of 557 |
| 15 to 30 | 93.8% of 129 | 92.1% of 38 |
| 30 and above | 96.2% of 26 | 80% of 5 |

Yaw is close across all three ranges. Pitch above 30 degrees has only 5 images, so 80% is too small a sample to conclude from. The yaw chart is `output/yaw_accuracy.png`.

Model accuracy is `output/comparison_accuracy.png`, the selected model's training curves are `output/mobilenet_curves.png`, and its matrix is `output/mobilenet_confusion.png`. Details of every run, including the threshold sweep, are in `output/comparison.json`.

## How to run

```
pip install -r requirements.txt
python prepare_data.py
python run_bonus.py
python evaluate.py
python webcam_demo.py input.mp4 output/annotated.mp4
python webcam_demo.py 0 output/annotated.mp4
```

The first-version weights can still be evaluated with `python evaluate.py legacy cnn` and `python evaluate.py legacy mobilenet` on `data/processed.npz`.

Files that must sit next to the code:

- `models/deploy.prototxt` and `models/res10_300x300_ssd_iter_140000.caffemodel` for SSD
- `models/face_detection_yunet_2023mar.onnx` for eye landmarks
- `models/resnet18-f37072fd.pth`, `models/densenet121-a639ec97.pth`, and `models/efficientnet_b0_imagenet-7f5810bc.pth` for ImageNet weights
- the dataset in `data/GENKI-4K/files` and `data/GENKI-4K/labels.txt`

Video labels are English, because `cv2.putText` has no Persian font. Face detection runs once every three frames.

## Sources for pretrained parts

- Dataset: GENKI-4K, UCSD MPLab, https://inc.ucsd.edu/mplab/398/
- Square-crop detector: OpenCV DNN, SSD and ResNet-10
- Eye landmarks and the YuNet box: OpenCV Zoo, MIT license, https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- Initial weights for MobileNetV2, ResNet18, DenseNet121, and EfficientNet-B0: ImageNet from torchvision, not earlier training on GENKI. The EfficientNet file came from a GitHub mirror because `download.pytorch.org` was unavailable (`sha256=7f5810bc…`)

The CNN, the training loop, and the test logic belong to this project. YuNet and the ImageNet weights are used only in the bonus section.

## What is left for submission

The code, the training, and the result tables are ready. The course deliverable is a 10 to 20 minute video: explain the training, these accuracies, and a test run on video. The link must be public and registered on Quera with name and student number.
