# AI-Based Handwritten Character and Symbol Recognition System

Streamlit website + CNN (TensorFlow/Keras) that turns handwriting images into text.

**Supported (50 classes):** 0-9, A-Z, a b d e f g h n q r t, and + - ×.
The other lowercase letters share a class with their capital. **Not supported:** @ # $ % & ÷ =.

## Results (from model/metrics.json)
- Test accuracy: **87.39%** on 19,376 images not used in training (106,123 training images).
- Weak classes: L 25%, q 41%, F 45%, O 50%, I 53%, g 63% (mostly look-alikes).
- + - × score 98-100%, but their split is random by image, not by writer, so this is optimistic.

## Folder structure
```
app.py                  website (Home, Recognition, About, Help)
preprocessing/image.py  cleaning and segmentation
utils/predictor.py      validation, model loading, prediction
training/               download_data.py, train.py
model/                  cnn.keras, labels.json, metrics.json
dataset/                downloaded data goes here
tests/test_app.py       automated checks
.streamlit/config.toml  blue and white theme
requirements.txt
```

## Install and run (Python 3.10-3.13, 64-bit)
Unzip, open the folder in Google Antigravity, open its terminal:
```
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501. The trained model is included.

## Retrain and test (optional)
```
python training/download_data.py    # about 400 MB of traffic
python training/train.py --epochs 12
python tests/test_app.py
```
The included model was trained for only a few epochs (about 2 minutes each on one CPU core),
so 12 epochs may improve it. Retraining overwrites the model; back up `model/` first.

## Manual testing checklist
| Try | Expected |
|---|---|
| Photo of `4 7 + 2` in dark pen | Boxes and recognized text |
| Blank page | "No handwriting found" |
| Text file renamed to .png | "Not a real PNG or JPEG" |
| Copy icon, Download TXT | Text copied / file saved |
| Upload another image | Uploader is cleared |

## Datasets
- EMNIST Balanced (Cohen et al., 2017, derived from NIST SD19), via github.com/retzl4ff/emnist-balanced
- Operators: github.com/sshaayan/Equation-Solver-CNN (originally Kaggle `xainano/handwrittenmathsymbols`).
  Cite both and check their terms before publishing your project.

## Add more symbols
1. Put at least a few hundred handwritten images per symbol in `dataset/extra_symbols/<name>/`,
   one character per image. Names: divide, equals, at, hash, dollar, percent, amp.
2. Run `python training/train.py --epochs 12`.
3. Check that symbol's score in `model/metrics.json` before claiming support.
4. Update the supported list text in `app.py`. Very wide symbols like = need their two bars to
   overlap horizontally to be joined.

## Architecture (for your review)
`Browser → app.py → predictor (validate) → preprocessing (clean, segment) → CNN → text`

1. **Preprocessing:** grayscale, median filter (noise), background subtraction (shadows),
   Otsu threshold (black and white).
2. **Segmentation:** each connected blob of ink is a character; blobs are grouped into lines,
   sorted left to right, and large gaps become spaces.
3. **Normalizing:** each character is centred in 28×28 and scaled to 0-1. Training uses the
   same function, so the model sees the same style of input.
4. **CNN:** 28×28×1 → Conv 32 + pool (14×14) → Conv 64 + pool (7×7) → Conv 128 →
   Flatten → Dropout → Dense 128 → Softmax over 50 classes.

## Viva questions
- **What is convolution?** A small filter slides over the image and responds to a pattern such as an edge.
- **Why pooling?** Shrinks the data and tolerates small shifts.
- **ReLU / Softmax?** ReLU adds non-linearity; softmax turns outputs into probabilities summing to 1.
- **Dropout and augmentation?** They reduce overfitting by switching off neurons and by slightly rotating/shifting images.
- **Batch normalization?** Keeps layer values in a stable range, so training is faster.
- **Loss and optimizer?** Sparse categorical cross-entropy and Adam.
- **Train / validation / test?** Learn / choose the best epoch / final unbiased score.
- **Is confidence the chance of being right?** Not exactly; a network can be confidently wrong.
- **Why not higher accuracy?** 0/O and 1/I/L look almost identical without context.
