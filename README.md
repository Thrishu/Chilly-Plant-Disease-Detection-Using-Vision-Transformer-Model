# Chili Disease Classification Application

A comprehensive web application for classifying chili plant diseases using a Vision Transformer (ViT) model. This application provides real-time disease detection with detailed validation metrics and visualizations.

## Features

- **Real-time Disease Classification**: Upload images of chili plant leaves for instant disease detection
- **6 Disease Classes**: Bacterial Spot, Cercospora Leaf Spot, Curl Virus, Healthy Leaf, Nutrition Deficiency, White Spot
- **Advanced Model**: Vision Transformer (ViT-Base) with custom classification head
- **Comprehensive Validation**: Detailed performance metrics and visualizations
- **Modern UI**: Beautiful, responsive web interface with drag-and-drop functionality
- **Probability Visualization**: Interactive charts showing classification confidence

## Model Architecture

- **Base Model**: Vision Transformer (ViT-Base-Patch16-224)
- **Input Size**: 224x224 pixels
- **Classes**: 6 disease categories
- **Custom Head**: Multi-layer perceptron with dropout for regularization
- **Training**: Transfer learning from ImageNet with fine-tuning

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd chili-disease-classifier
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure model file is present**:
   - Make sure `best_advanced_chilly_vit_model.pth` is in the project root directory

## Usage

1. **Start the application**:
   ```bash
   python app.py
   ```

2. **Access the web interface**:
   - Open your browser and go to `http://localhost:5000`
   - The application will be available on all network interfaces

3. **Classify images**:
   - Upload an image of a chili plant leaf
   - View the classification result with confidence scores
   - Explore detailed probability distributions

## Application Structure

```
chili-disease-classifier/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── best_advanced_chilly_vit_model.pth  # Trained model weights
├── templates/            # HTML templates
│   ├── index.html       # Main page with upload functionality
│   ├── validation.html  # Model validation and metrics
│   └── about.html       # Information about the model
└── uploads/             # Temporary upload directory (auto-created)
```

## Disease Classes

1. **Healthy Leaf**: Normal, healthy chili plant leaves
2. **Bacterial Spot**: Caused by Xanthomonas campestris pv. vesicatoria
3. **Cercospora Leaf Spot**: Fungal disease caused by Cercospora capsici
4. **Curl Virus**: Viral disease caused by begomoviruses
5. **Nutrition Deficiency**: Nutrient deficiency affecting plant health
6. **White Spot**: Fungal disease with white spots on leaves

## Model Performance

The Vision Transformer model achieves:
- High accuracy across all disease classes
- Excellent performance on healthy leaf detection
- Robust classification under various conditions
- Fast inference for real-time applications

## Validation Features

- **Confusion Matrix**: Visual representation of classification accuracy
- **Per-class Metrics**: Precision, recall, and F1-score for each disease
- **Class Distribution**: Comparison of actual vs predicted distributions
- **Overall Performance**: Macro and weighted averages

## Technical Details

### Dependencies
- **Flask**: Web framework
- **PyTorch**: Deep learning framework
- **Vision Transformer**: State-of-the-art architecture
- **OpenCV**: Image processing
- **Matplotlib/Seaborn**: Visualization
- **Scikit-learn**: Metrics calculation

### Model Specifications
- **Architecture**: ViT-Base-Patch16-224
- **Embedding Dimension**: 768
- **Number of Heads**: 12
- **Number of Layers**: 12
- **Custom Head**: 768 → 512 → 256 → 6

## API Endpoints

- `GET /`: Main page with image upload
- `POST /predict`: Image classification endpoint
- `GET /validation`: Model validation metrics
- `GET /about`: Information about the model

## File Upload Requirements

- **Supported Formats**: JPG, PNG, JPEG
- **Minimum Resolution**: 224x224 pixels
- **Maximum Size**: 16MB
- **Content**: Clear images of chili plant leaves

## Troubleshooting

1. **Model Loading Error**: Ensure the model file is present and accessible
2. **CUDA Issues**: The application automatically uses CPU if CUDA is not available
3. **Memory Issues**: Reduce image size or use smaller batch sizes
4. **Port Conflicts**: Change the port in `app.py` if 5000 is occupied

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Vision Transformer architecture by Google Research
- PyTorch and timm libraries
- Flask web framework
- Open-source computer vision community

## Contact

For questions or support, please open an issue in the repository. 