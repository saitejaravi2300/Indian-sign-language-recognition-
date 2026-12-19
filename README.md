# Indian Sign Language Recognition and Translation

A deep learning-based web application for recognizing Indian Sign Language (ISL) alphabet gestures and converting text and speech into corresponding ISL alphabet signs.

The project uses a Convolutional Neural Network (CNN) for alphabet recognition and Flask to provide an interactive web interface.

## Project Overview

Communication can be challenging between people who use sign language and those who are unfamiliar with it. This project aims to support communication by providing three functionalities:

- Real-time Indian Sign Language alphabet recognition using a webcam.
- Conversion of text into corresponding ISL alphabet images.
- Conversion of speech into text and display of corresponding ISL alphabet images.

## Features

### 1. Real-Time Sign Language Recognition
- Captures hand gestures using a webcam.
- Processes captured frames using OpenCV.
- Uses a trained CNN model to recognize alphabet gestures.
- Displays the predicted alphabet through the web interface.

### 2. Text-to-ISL Conversion
- Accepts text entered by the user.
- Separates the input into individual characters.
- Displays the corresponding ISL alphabet images.

### 3. Speech-to-ISL Conversion
- Accepts speech input through a microphone.
- Converts speech into text.
- Displays the corresponding ISL alphabet images for the recognized text.

### 4. Web-Based Interface
- Developed using Flask.
- Provides separate interfaces for recognition, text conversion, and speech conversion.
- Allows users to access the functionalities through a web browser.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | OpenCV |
| Numerical Processing | NumPy |
| Frontend | HTML, CSS, JavaScript |

## CNN Model Information

The application uses a trained Convolutional Neural Network (CNN) model for Indian Sign Language alphabet classification.

| Parameter | Details |
|---|---|
| Model | Convolutional Neural Network (CNN) |
| Model File | `model.h5` |
| Input Image Size | 50 × 50 pixels |
| Image Format | Grayscale |
| Number of Classes | 26 |
| Classification Labels | A–Z |

The input image is resized to 50 × 50 pixels, converted to grayscale, and normalized before being passed to the model for prediction.

## Dataset

The project uses ISL alphabet image data for training and recognition.

| Dataset Information | Details |
|---|---|
| Total Samples | 31,200 |
| Number of Classes | 26 |
| Alphabet Classes | A–Z |
| Samples per Class | 1,200 |
| Image Dimensions | 50 × 50 |
| Image Format | Grayscale |

The dataset is stored in NumPy format:

- `X_train.npy` – Image data.
- `y_train.npy` – Corresponding labels.

Alphabet images used for text-to-ISL and speech-to-ISL conversion are organized into individual folders from `A` to `Z` inside the `data` directory.

## Project Structure

```text
Indian-sign-language-recognition-/
│
├── app.py
├── model.h5
├── requirements.txt
├── README.md
│
├── X_train.npy
├── y_train.npy
├── prepare_isl_data.py
│
├── data/
│   ├── A/
│   ├── B/
│   ├── C/
│   ├── ...
│   └── Z/
│
├── static/
│   └── isl_output/
│
└── templates/
    ├── index.html
    ├── asl_detection.html
    ├── text_to_isl.html
    └── speech_to_isl.html
```

## Installation and Setup

### Prerequisites

- Python 3.10
- Webcam
- Microphone
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/saitejaravi2300/Indian-sign-language-recognition-.git
```

Navigate to the project directory:

```bash
cd Indian-sign-language-recognition-
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare Alphabet Images

If the alphabet image folders have not been generated, execute:

```bash
python prepare_isl_data.py
```

This creates the alphabet folders containing representative images used for text-to-ISL and speech-to-ISL conversion.

## Running the Application

Start the Flask application:

```bash
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:8080
```

## System Workflow

### Real-Time Sign Recognition

Webcam Input → Image Preprocessing → CNN Model → Alphabet Prediction

### Text-to-ISL

Text Input → Character Separation → Alphabet Image Selection → ISL Image Output

### Speech-to-ISL

Speech Input → Speech Recognition → Text Conversion → Alphabet Image Selection → ISL Image Output

## Limitations

- The recognition system focuses on alphabet-level classification (A–Z).
- Text-to-ISL conversion displays individual alphabet signs letter by letter.
- Speech-to-ISL conversion also displays alphabet signs letter by letter.
- The application does not perform complete sentence-level ISL grammar translation.

## Conclusion

The Indian Sign Language Recognition and Translation project demonstrates how deep learning, computer vision, and web technologies can be combined to develop an accessible sign language application.

By integrating real-time alphabet recognition with text-to-ISL and speech-to-ISL conversion, the application provides multiple ways to interact with Indian Sign Language through a single web-based platform.

## Research Paper Reference

The project is related to the following published research work:

**Title:** Alphabet-Level Indian Sign Language Translation to Text Using Hybrid-AO Thresholding with CNN

**Authors:** Seema Sabharwal and Priti Singla

**Journal:** Intelligent Automation & Soft Computing

**Volume:** 37, Issue 3, Pages 2567–2582

**Year:** 2023

**DOI:** 10.32604/iasc.2023.035497

**Research Paper:** https://www.techscience.com/iasc/v37n3/54116

The paper explores CNN-based alphabet-level Indian Sign Language recognition and image segmentation techniques.

*This publication is included as a related research reference. The implementation described in this repository is not claimed to reproduce every method proposed in the paper.*

## GitHub Repository

https://github.com/saitejaravi2300/Indian-sign-language-recognition-