# Football Match Prediction System - Specification

## Project Overview
- **Project Name**: Football Predictor (Starlizard-style)
- **Type**: Machine Learning / Sports Analytics Web Application
- **Core Functionality**: A comprehensive football match prediction system using xG (Expected Goals), Poisson distribution, and team strength metrics to predict match outcomes
- **Target Users**: Sports analysts, bettors, football enthusiasts

## Technical Stack
- **Backend**: Python with FastAPI
- **ML Libraries**: Scikit-learn, XGBoost, NumPy, Pandas
- **Data**: Football statistics APIs
- **Frontend**: Modern dashboard with predictions display

## System Architecture

### 1. Data Module (`data/`)
- `collectors.py` - Fetch match data from APIs
- `preprocessors.py` - Clean and prepare data

### 2. Features Module (`features/`)
- `xg_model.py` - Expected Goals model
- `team_strength.py` - Calculate team attack/defense strength
- `form_calculator.py` - Recent form computation

### 3. Prediction Module (`prediction/`)
- `poisson_model.py` - Poisson goal distribution
- `match_predictor.py` - Main prediction engine

### 4. API Module (`api/`)
- `main.py` - FastAPI application
- `endpoints.py` - Prediction endpoints

## Functionality Specification

### Core Features
1. **Pre-match Analysis**
   - Team strength assessment (attack/defense ratings)
   - Home/away performance analysis
   - Recent form calculation (weighted average)
   - Head-to-head statistics

2. **xG Model**
   - Shot-level expected goals calculation
   - Historical xG/xGA integration
   - Calibration using isotonic regression

3. **Poisson Prediction**
   - Goal probability distribution
   - Score matrix generation
   - Win/Draw/Lose probabilities

4. **Market Analysis**
   - Value bet identification
   - Fair odds calculation
   - Comparison with bookmaker odds

### User Interactions
- API endpoint for match predictions
- Real-time probability updates
- Historical prediction accuracy

## UI/UX Specification

### Layout Structure
- **Header**: Logo, navigation
- **Hero Section**: Featured match predictions
- **Matches Grid**: Today's matches with predictions
- **Prediction Cards**: Detailed analysis per match
- **Stats Section**: League statistics

### Visual Design
- **Primary Color**: #1E3A5F (Deep Navy)
- **Secondary Color**: #2ECC71 (Emerald Green)
- **Accent Color**: #E74C3C (Coral Red)
- **Background**: #0D1B2A (Dark Blue)
- **Text**: #ECEFF4 (Off White)
- **Card Background**: #1B2838 (Slate)

### Typography
- **Headings**: Cairo (Arabic support)
- **Body**: IBM Plex Sans
- **Stats**: JetBrains Mono

### Components
- Match cards with live odds
- Probability meters (visual bars)
- Form trend charts
- xG comparison graphs
- Prediction confidence indicators

## Acceptance Criteria
1. System successfully fetches and processes football data
2. xG model produces calibrated probabilities
3. Poisson model generates accurate score distributions
4. API returns prediction probabilities for all match outcomes
5. Dashboard displays predictions with confidence levels
6. Value bet identification works correctly