# Installation Guide

This guide will help you set up the Facial Emotion Recognition System locally.

## System Requirements

- Python 3.8 or higher
- pip (Python package manager)
- Virtual environment tool (venv)
- GPU support (optional, but recommended for training)

## Quick Start

### 1. Clone the Repository
git clone https://github.com/yourusername/facial-emotion-project.git
cd facial-emotion-project

### 2. Create Virtual Environment
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate
### 3. Install Dependencies
pip install -r requirements.txt

### 4. Download Pre-trained Models

Place your trained model files in the `models/` directory:
- `emotion_cnn_best.h5`
- `emotion_cnn_final.h5`

### 5. Run the Application

**For Web Interface (Streamlit):**
streamlit run app.py

**For Webcam Demo:**
python webcam_demo.py

**For Model Training:**
python src/model_training.py

## Troubleshooting

### Issue: Module not found error
**Solution:** Ensure your virtual environment is activated and all dependencies are installed.

### Issue: GPU not detected
**Solution:** Install CUDA-compatible TensorFlow:
deactivate # Deactivate virtual environment
rm -rf facial-emotion-project # Remove project folder

## Next Steps

- Read [CONTRIBUTING.md](CONTRIBUTING.md) to contribute
- Check [README.md](README.md) for project overview
- Review [CHANGELOG.md](CHANGELOG.md) for version history

Happy installation! 🎉



