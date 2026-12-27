# AI-Based Handwritten Character and Symbol Recognition System

This project is a web-based application developed using **Python, Streamlit, TensorFlow, and CNN**. It recognizes handwritten digits, English letters, and basic mathematical symbols from uploaded images and converts them into text.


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

### Features
- Upload handwritten images.
- Detect and recognize individual characters.
- Convert handwriting into readable text.
- Display detected characters with bounding boxes.
- Copy or download the recognized text.

### Supported Characters
- Digits: 0–9
- Capital letters: A–Z
- Selected lowercase letters
- Symbols: +, −, ×

**Not supported:** @, #, $, %, &, ÷, =.

### Model Performance
- CNN model accuracy: **87.39%**
- Training images: 106,123
- Testing images: 19,376

### Technologies Used
- Python
- Streamlit
- TensorFlow and Keras
- Convolutional Neural Network (CNN)
- OpenCV

### Working Process
1. Upload a handwritten image.
2. Preprocess the image to remove noise.
3. Detect and separate individual characters.
4. Resize characters to 28×28 pixels.
5. Use the CNN model to recognize characters.
6. Display the recognized text.

### CNN Architecture
The model uses convolution, pooling, dropout, and dense layers to identify handwritten characters.

### Applications
- Digitizing handwritten notes.
- Recognizing handwritten text.
- Reading basic mathematical symbols.

### Limitations
Recognition accuracy depends on handwriting quality. Similar-looking characters such as O, 0, I, and L may be confused.

### Future Enhancement
Improve accuracy, support more symbols, and recognize complete handwritten words and sentences.
