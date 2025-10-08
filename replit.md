# AgriPredict - Crop Recommendation & Yield Estimation System

## Overview

AgriPredict is a machine learning-powered web application that helps farmers and agricultural professionals make data-driven decisions. The system provides two core functionalities:

1. **Crop Recommendation**: Suggests the most suitable crop to plant based on soil nutrient composition (N, P, K), pH levels, temperature, and rainfall data
2. **Yield Estimation**: Predicts expected crop yields based on historical agricultural data, including area, fertilizer/pesticide usage, rainfall, and location-specific factors

The application uses pre-trained Random Forest models (classification for crop recommendation, regression for yield estimation) served through a Flask web interface with a modern, responsive UI.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Template Engine**: Jinja2 templates extending from a base layout (`base.html`)
- **Styling**: Custom CSS with modern design patterns including gradients, cards, and responsive layouts
- **Design System**: Uses CSS variables for consistent theming (primary: green, secondary: blue, accent: orange)
- **Pages**: Home landing page, crop recommendation form, yield estimation form, and about page
- **UI/UX**: Form-based interfaces with input validation, results display, and navigation between features

### Backend Architecture
- **Framework**: Flask (Python web framework)
- **Model Serving**: Pre-trained scikit-learn models loaded via pickle at application startup
  - `crop_model.pkl`: RandomForestClassifier for crop recommendation
  - `yield_model.pkl`: RandomForestRegressor for yield prediction
- **Routes**:
  - `/`: Home page with feature overview
  - `/crop`: Crop recommendation form and prediction endpoint (GET/POST)
  - `/yield`: Yield estimation form and prediction endpoint (GET/POST)
  - `/about`: Information page about the application
- **Data Processing**: Uses NumPy for array operations and pandas for potential data manipulation
- **Error Handling**: Try-catch blocks around model predictions with user-friendly error messages

### Machine Learning Models
- **Crop Recommendation Model**:
  - Input features: N, P, K, temperature, pH, rainfall (6 features)
  - Model type: RandomForestClassifier
  - Output: Crop name (categorical prediction)
  - Training data: `Train Dataset.csv` and `Test Dataset.csv`

- **Yield Estimation Model**:
  - Input features: Year, area, rainfall, fertilizer, pesticide, crop (encoded), season (encoded), state (encoded)
  - Model type: RandomForestRegressor
  - Output: Predicted yield value
  - Training data: `crop_yield.csv`

- **Model Training**: Separate training script (`train_models.py`) handles preprocessing, feature engineering, and model serialization
- **Feature Engineering**: Categorical variables (crop, season, state) require encoding for the yield model

### Data Storage
- **Model Storage**: Pickle files stored in `/models` directory
- **Training Data**: CSV files stored in `/data` directory
- **No Database**: Application is stateless; no user data persistence or database integration
- **Session Management**: Flask session secret key configured via environment variable `SESSION_SECRET`

### Configuration & Deployment
- **Environment Variables**: 
  - `SESSION_SECRET`: Flask session key (defaults to hardcoded value if not set)
- **Static Assets**: CSS files served from `/static/css/` directory
- **Model Loading**: Models loaded once at application startup (not per-request)

## External Dependencies

### Python Libraries
- **Flask**: Web framework for routing and request handling
- **scikit-learn**: Machine learning library (RandomForest models)
- **NumPy**: Numerical computing for array operations
- **pandas**: Data manipulation and CSV processing
- **pickle**: Model serialization/deserialization

### Frontend Dependencies
- **Google Fonts**: Poppins font family for typography
- **No JavaScript frameworks**: Pure HTML/CSS with Jinja2 templating

### Data Sources
- Training datasets expected in `/data` directory:
  - `Train Dataset.csv`: Crop recommendation training data
  - `Test Dataset.csv`: Crop recommendation test data
  - `crop_yield.csv`: Historical yield data for regression model

### Supported Crops
The yield estimation model supports 16+ major crops including: Rice, Wheat, Maize, Barley, Soybean, Sunflower, Bajra, Jowar, Cotton, Groundnut, Sugarcane, Coconut, Tur, Gram, Paddy, and Mustard.

### Geographic Coverage
The system is designed to work across 30+ Indian states, with state-specific encoding in the yield prediction model.