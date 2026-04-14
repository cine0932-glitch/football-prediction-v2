"""
FastAPI Application for Football Predictions
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict
import uvicorn
import random
import json
import numpy as np

from prediction.poisson_model import (
    MatchPredictor, 
    MatchPrediction,
    ValueBetFinder
)
from features.feature_engineering import (
    XGCalculator,
    TeamStrengthCalculator,
    FormCalculator
)


class NumpyEncoder(json.JSONEncoder):
    """Custom encoder for numpy types"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# Pydantic models for API
class MatchRequest(BaseModel):
    home_team: str
    away_team: str
    home_xg: Optional[float] = None
    away_xg: Optional[float] = None
    home_strength: Optional[float] = None
    away_strength: Optional[float] = None


class MatchResponse(BaseModel):
    prediction: Dict
    value_bets: Optional[Dict] = None


class BatchMatchRequest(BaseModel):
    matches: List[MatchRequest]


app = FastAPI(
    title="Football Prediction API",
    description="Starlizard-style football match prediction system",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Initialize models
predictor = MatchPredictor()
value_finder = ValueBetFinder()


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "name": "Football Prediction API",
        "version": "1.0.0",
        "description": "Starlizard-style prediction system using xG and Poisson models",
        "endpoints": {
            "predict": "/predict",
            "batch_predict": "/predict/batch",
            "demo": "/demo",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}


@app.post("/predict", response_model=MatchResponse)
async def predict_match(request: MatchRequest):
    """Predict a single match"""
    # Use provided values or defaults
    home_xg = request.home_xg if request.home_xg else random.uniform(1.2, 2.2)
    away_xg = request.away_xg if request.away_xg else random.uniform(0.8, 1.6)
    home_strength = request.home_strength if request.home_strength else random.uniform(0.9, 1.2)
    away_strength = request.away_strength if request.away_strength else random.uniform(0.85, 1.15)
    
    prediction = predictor.predict(
        home_team=request.home_team,
        away_team=request.away_team,
        home_xg=home_xg,
        away_xg=away_xg,
        home_strength=home_strength,
        away_strength=away_strength,
    )
    
    # Generate sample bookmaker odds
    bookmaker_odds = {
        "home": round(1 / prediction.home_win_prob, 2),
        "draw": round(1 / prediction.draw_prob, 2),
        "over_25": round(1 / prediction.over_25_prob, 2),
    }
    
    value_bets = value_finder.analyze_match(prediction, bookmaker_odds)
    
    return MatchResponse(
        prediction=prediction.to_dict(),
        value_bets=value_bets
    )


@app.post("/predict/batch", response_model=List[MatchResponse])
async def predict_batch(request: BatchMatchRequest):
    """Predict multiple matches"""
    predictions = []
    
    for match in request.matches:
        home_xg = match.home_xg if match.home_xg else random.uniform(1.2, 2.2)
        away_xg = match.away_xg if match.away_xg else random.uniform(0.8, 1.6)
        
        prediction = predictor.predict(
            home_team=match.home_team,
            away_team=match.away_team,
            home_xg=home_xg,
            away_xg=away_xg,
        )
        
        bookmaker_odds = {
            "home": round(1 / prediction.home_win_prob, 2),
            "draw": round(1 / prediction.draw_prob, 2),
            "over_25": round(1 / prediction.over_25_prob, 2),
        }
        
        value_bets = value_finder.analyze_match(prediction, bookmaker_odds)
        
        predictions.append(MatchResponse(
            prediction=prediction.to_dict(),
            value_bets=value_bets
        ))
    
    return predictions


@app.get("/demo")
async def get_demo_predictions():
    """Get demo predictions for sample matches"""
    demo_matches = [
        {
            "home_team": "مانشستر سيتي",
            "away_team": "أرسنال",
            "home_xg": 2.1,
            "away_xg": 1.4,
        },
        {
            "home_team": "ليفربول",
            "away_team": "تشيلسي",
            "home_xg": 1.8,
            "away_xg": 1.2,
        },
        {
            "home_team": "مانشستر يونايتد",
            "away_team": "توتنهام",
            "home_xg": 1.5,
            "away_xg": 1.6,
        },
        {
            "home_team": "نيوكاسل",
            "away_team": "برايتون",
            "home_xg": 1.4,
            "away_xg": 1.3,
        },
    ]
    
    predictions = []
    
    for match in demo_matches:
        prediction = predictor.predict(
            home_team=match["home_team"],
            away_team=match["away_team"],
            home_xg=match["home_xg"],
            away_xg=match["away_xg"],
        )
        
        bookmaker_odds = {
            "home": round(1 / prediction.home_win_prob, 2),
            "draw": round(1 / prediction.draw_prob, 2),
            "over_25": round(1 / prediction.over_25_prob, 2),
        }
        
        value_bets = value_finder.analyze_match(prediction, bookmaker_odds)
        
        predictions.append({
            "prediction": prediction.to_dict(),
            "value_bets": value_bets
        })
    
    return {
        "matches": predictions,
        "total_matches": len(predictions)
    }


@app.get("/ leagues")
async def get_leagues():
    """Get available leagues"""
    return {
        "leagues": [
            {"code": "PL", "name": "الدوري الإنجليزي", "country": "إنجلترا"},
            {"code": "PD", "name": "لا ليبانا", "country": "إسبانيا"},
            {"code": "BL1", "name": "بوندسليغا", "country": "ألمانيا"},
            {"code": "SA", "name": "السيري أ", "country": "إيطاليا"},
            {"code": "FL1", "name": "ليغ 1", "country": "فرنسا"},
        ]
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)