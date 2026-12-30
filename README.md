# Nigerian embroidery motif recognition

Code for the paper *Transfer learning for automated recognition of Nigerian embroidery motifs in digital textile heritage documentation* (Jimoh, Tewogbade, Ajayi, Adegoke-Elijah, and Bello).

The study classifies five named motifs (20u, Tinko, Dida, Coil, and Tita) from 1,313 garment images. It compares five ImageNet-pretrained networks with a custom CNN trained from scratch, using one leakage-controlled split and one training protocol.

## Results

Test set, n = 196 unmodified originals. Brackets show 95% bootstrap confidence intervals (1,000 resamples).

| Model | Notebook | Accuracy | Macro F1 |
|---|---|---|---|
| EfficientNetB0 | `05-efficientnetb0.ipynb` | 0.8112 [0.7551, 0.8673] | 0.7752 [0.6288, 0.8521] |
| ResNet50 | `01-resnet50.ipynb` | 0.8010 [0.7449, 0.8571] | 0.7833 [0.6406, 0.8589] |
| DenseNet121 | `04-densenet121.ipynb` | 0.7704 [0.7142, 0.8316] | 0.7593 [0.6136, 0.8379] |
| MobileNetV2 | `03-mobilenetv2.ipynb` | 0.7347 [0.6784, 0.7908] | 0.7154 [0.5903, 0.8013] |
| InceptionV3 | `02-inceptionv3.ipynb` | 0.7143 [0.6531, 0.7755] | 0.7030 [0.5738, 0.7881] |
| Custom CNN | `06-customcnn.ipynb` | 0.0714 [0.0408, 0.1073] | 0.0657 [0.0393, 0.0931] |

The saved output of each notebook contains these numbers, along with per-class metrics, confusion matrices, calibration, training logs, and timing.

## Files

```
data_preparation/
  augment_images.py          resize the originals and create the augmented copies
  split_dataset.py           stratified 70/15/15 split of the originals (seed 42)
notebooks/
  00-dataset-audit.ipynb     leakage checks, duplicate scan, image statistics
  01-resnet50.ipynb          one notebook per model: training, evaluation,
  02-inceptionv3.ipynb         Grad-CAM, embeddings, and efficiency
  03-mobilenetv2.ipynb
  04-densenet121.ipynb
  05-efficientnetb0.ipynb
  06-customcnn.ipynb
  07_model_comparison.ipynb  side-by-side comparison of finished runs
  exp_utils.py               data indexing, leakage checks, metrics, plots
  exp_tf.py                  input pipeline, models, training, Grad-CAM, profiling
requirements.txt
```

Notebooks 00 to 06 are the runs reported in the paper, exactly as downloaded from Kaggle with their saved outputs. Notebook 07 is supplied without output: it was not run for the paper, which reports no paired significance tests across all models.

## Data

The image dataset is not in this repository. It is available under controlled access from the lead contact, Kudirat Jimoh (Kudirat.jimoh@uniosun.edu.ng), subject to the agreement of the contributing artisans. Some garment images appear as small previews in the saved notebook outputs. They are shown for illustration and are covered by the same conditions.

The notebooks expect this layout:

```
Dataset/
  train/<class>/   originals and their augmented copies
  val/<class>/     originals only
  test/<class>/    originals only
```

Class folders are named `20u`, `Coil`, `Dida`, `Tinko`, and `Tita`. An original has no underscore in its name (`20u165.jpg`). An augmented copy starts with the name of its original (`20u165_sharpen_.jpg`), and the code uses this to detect leakage.

## Installation

The reported runs used Python 3.13.16, TensorFlow 2.21.0, and Keras 3.13.2 on a Kaggle instance with two GPUs.

```bash
pip install -r requirements.txt
```

## Reproducing the study

**1. Prepare the data.** Skip this step if you received the prepared `Dataset/` folder. Otherwise start from the full-size images in `FullSize/<class>/`:

```bash
python data_preparation/augment_images.py --source FullSize --originals Originals --augmented Augmented
python data_preparation/split_dataset.py --originals Originals --augmented Augmented --out Dataset
```

The first script applies ten transforms to every full-size image and resizes the results to 224 × 224 pixels. It makes 10 copies per original for 20u, Tinko, and Dida, 17 for Coil, and 25 for Tita. The second script splits the originals, then adds to the training set only the copies made from training originals. Copies of validation and test originals are left out. With the study's images, this gives 11,260 training, 197 validation, and 196 test images.

**2. Audit the split** with `00-dataset-audit.ipynb`.

**3. Train and evaluate** with notebooks 01 to 06, in any order. Each one runs on its own.

- On Kaggle: upload the notebook, attach the dataset as an input, select a GPU, and turn the internet on so that the ImageNet weights can be downloaded. The dataset is found automatically.
- Locally: point the notebooks to the data and run them from the `notebooks/` folder.

```bash
cd notebooks
export EXP_DATA_DIR=/path/to/Dataset
jupyter lab
```

Each run writes its tables, figures, predictions, configuration, and model to `results/<model>/`.

**4. Compare the models (optional)** with `07_model_comparison.ipynb`, which reads the finished runs in `results/`.

For a quick check of the installation, set `EXP_SMOKE=1` before starting Jupyter. This trains for two epochs per phase on small images, so its scores mean nothing.

## Training protocol

| | Pretrained networks | Custom CNN |
|---|---|---|
| Phase 1 | new head only, up to 15 epochs, learning rate 1e-3 | all layers, up to 60 epochs, learning rate 1e-3 |
| Phase 2 | last 30 backbone layers, up to 20 epochs, learning rate 3e-5, batch normalization frozen | none |
| Early-stopping patience | 4 epochs, then 6 | 10 epochs |

All models use 224 × 224 inputs, Adam, a batch size of 32, class-weighted cross-entropy, and seed 42. The weights with the lowest validation loss are evaluated on the test set.

## Known limitations

- **Duplicates.** The audit found seven groups of identical files that sit in different splits, two of them with conflicting labels, and 45 near-duplicate pairs between evaluation and training originals. The reported results include these files.
- **Transform names.** The transforms labelled `hue` and `saturation` both change brightness (the V channel of HSV), not hue or saturation. The labels are kept because the image files carry them.
- **Audit on other datasets.** The code is kept as it was run. Notebook 00 stops with `KeyError: 'hamming'` if a dataset contains no near-duplicate pairs at all; this does not happen with the study's data.
- **Exact reproduction.** The split is deterministic. Retraining on a GPU can give slightly different scores, and regenerated augmented images can differ slightly from the study's files because of JPEG and library versions.

## Citation

> Jimoh, K., Tewogbade, A., Ajayi, A., Adegoke-Elijah, A., and Bello, I. Transfer learning for automated recognition of Nigerian embroidery motifs in digital textile heritage documentation. Manuscript submitted for publication.

## Acknowledgment

The augmentation transforms are adapted from the Aisangam tutorial [Image Augmentation Using OpenCV and Python](http://www.aisangam.com/).
