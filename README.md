# Face Recognition Web App (LFW Dataset)

## Introduction
This project uses **Transfer Learning (MobileNetV2)** to perform face recognition on the **Labeled Faces in the Wild (LFW)** dataset.  
You can upload a face image and the app predicts which person it is from the trained dataset.

---

## Features
- Trains a face recognition model using MobileNetV2
- Web interface built with Streamlit
- Predicts the person’s name based on trained identities

---

## How to Clone and Run
### 1.  Clone repository
    git clone https://github.com/yourusername/face_recognition_app.git
   
### 2. Install dependencies
   pip install -r requirements.txt

### 3. Download & extract LFW dataset
   mkdir -p data/lfw

### 4. Train model
   jupyter notebook train_model.ipynb
   (Generates model/face_recognition_model.h5 and model/label_map.npy)

### 5. Run web app
   streamlit run app.py


---

## License
This project is licensed under the Creative Commons Attribution-NoDerivatives 4.0 International License (CC BY-ND 4.0).  
You may view and share this project but are not allowed to modify or redistribute modified versions.
