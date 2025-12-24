# Facial Emotion Recognition System

A comprehensive deep learning application for real-time facial emotion recognition using CNNs and multi-modal emotion detection.

## 🎯 Features

- **Real-time Emotion Detection** - Detect 7 emotions from facial expressions
- **Multi-face Recognition** - Simultaneously analyze multiple faces
- **High Accuracy** - 90%+ accuracy on test set
- **Web Interface** - Interactive Streamlit dashboard
- **Webcam Integration** - Direct webcam feed processing

## 🏗️ Project Architecture
The project uses a clean, modular layout so that data handling, model training, inference, and the user interface are all separated into their own parts, which makes the codebase easier to understand, maintain, and extend over time. The main deep learning logic lives in the src/ folder, where you keep utilities for loading data, the CNN training pipeline, evaluation scripts, hyperparameter tuning code, and the real‑time webcam inference module, while the actual trained weights are stored in the models/ directory so they can be versioned and reused without touching the core code. Everything that faces the user—like the Streamlit dashboard, the webcam demo, and any HTML/CSS assets—sits inside the web/ folder, letting the same trained model serve both command‑line workflows and interactive web interfaces without duplicating logic. Datasets are split between data/raw, which holds the original FER2013 or custom data, and data/processed, which keeps normalized, augmented, and train/validation/test splits ready for experiments, so runs are easy to reproduce and preprocessing stays consistent. The notebooks/ directory is where you explore the data, try out different CNN architectures, and plot training curves, while the outputs/ folder collects logs, sample predictions, and visualizations that you might want to review later or include in reports. Utility scripts like test_install.py and verify_images.py act as quick checks to be sure dependencies are installed correctly and that input images have the right format, which helps new users catch setup problems early. At the top level, files such as README.md, INSTALL.md, CONTRIBUTING.md, CHANGELOG.md, and LICENSE.txt, together with requirements.txt and .gitignore, cover documentation, installation, contribution rules, version history, licensing, dependencies, and Git hygiene, giving the repository a polished, production‑ready feel that works well for open‑source use, academic projects, and portfolio showcasing.
​

