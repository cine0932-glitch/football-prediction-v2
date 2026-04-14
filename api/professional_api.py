"""
Professional Prediction API v2
With EV Calculation and Market Analysis
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict
import uvicorn
import random
import json

from prediction.professional_model import (
    CalibratedPoissonModel,
    MonteCarloSimulator,
    EVCalculator,
    ModelCalibrator,
    ProfessionalPredictor
)


# ============================================================
# DATA MODELS
# ============================================================

class MatchRequest(BaseModel):
    home_team: str
    away_team: str
    home_xg: Optional[float] = None
    away_xg: Optional[float] = None
    use_mc: bool = True
    league_avg: float = 2.5


class EVMatchRequest(BaseModel):
    home_team: str
    away_team: str
    home_xg: Optional[float] = None
    away_xg: Optional[float] = None
    home_odds: Optional[float] = None
    draw_odds: Optional[float] = None
    away_odds: Optional[float] = None
    over_25_odds: Optional[float] = None
    under_25_odds: Optional[float] = None
    btts_yes_odds: Optional[float] = None
    btts_no_odds: Optional[float] = None
    league_avg: float = 2.5


class BatchMatchRequest(BaseModel):
    matches: List[MatchRequest]


# ============================================================
# API SETUP
# ============================================================

app = FastAPI(
    title="Professional Football Prediction API v2",
    description="Advanced prediction system with EV calculation and Monte Carlo",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Initialize models
predictor = ProfessionalPredictor()
ev_calculator = EVCalculator()
calibrator = ModelCalibrator()
mc_simulator = MonteCarloSimulator()


# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "name": "Professional Football Prediction API v2",
        "version": "2.0.0",
        "features": [
            "xG + Poisson Model",
            "Dixon-Coles Correction",
            "Monte Carlo Simulation",
            "Expected Value (EV) Calculation",
            "Kelly Criterion",
            "Model Calibration",
            "Market Odds Analysis"
        ],
        "endpoints": {
            "predict": "/predict",
            "predict_ev": "/predict/ev",
            "batch": "/predict/batch",
            "leagues": "/leagues",
            "monte_carlo": "/monte-carlo",
            "calibrate": "/calibrate"
        }
    }


@app.get("/health")
async def health():
    """Health check"""
    return {
        "status": "healthy",
        "model": "Professional v2",
        "calibrated": False
    }


@app.post("/predict")
async def predict_match(request: MatchRequest):
    """
    Professional prediction with Monte Carlo
    """
    # Use defaults or provided values
    home_xg = request.home_xg if request.home_xg else random.uniform(1.2, 2.2)
    away_xg = request.away_xg if request.away_xg else random.uniform(0.8, 1.6)
    
    prediction = predictor.predict(
        home_team=request.home_team,
        away_team=request.away_team,
        home_xg=home_xg,
        away_xg=away_xg,
        use_mc=request.use_mc,
        league_avg=request.league_avg
    )
    
    return prediction


@app.post("/predict/ev")
async def predict_with_ev(request: EVMatchRequest):
    """
    Prediction with Expected Value analysis
    """
    # Use defaults or provided values
    home_xg = request.home_xg if request.home_xg else random.uniform(1.2, 2.2)
    away_xg = request.away_xg if request.away_xg else random.uniform(0.8, 1.6)
    
    # Build market odds dict
    market_odds = {}
    if request.home_odds:
        market_odds['home'] = request.home_odds
    if request.draw_odds:
        market_odds['draw'] = request.draw_odds
    if request.away_odds:
        market_odds['away'] = request.away_odds
    if request.over_25_odds:
        market_odds['over_25'] = request.over_25_odds
    if request.btts_yes_odds:
        market_odds['btts'] = request.btts_yes_odds
    
    # If no odds provided, generate realistic ones
    if not market_odds:
        # Estimate from xG
        pred = predictor.predict(
            request.home_team, request.away_team,
            home_xg, away_xg,
            use_mc=False,
            league_avg=request.league_avg
        )
        market_odds = {
            'home': round(1 / pred['outcomes']['home_win'], 2),
            'draw': round(1 / pred['outcomes']['draw'], 2),
            'away': round(1 / pred['outcomes']['away_win'], 2),
            'over_25': round(1 / pred['markets']['over_25'], 2),
            'btts': round(1 / pred['markets']['btts'], 2)
        }
    
    # Generate prediction with EV
    result = predictor.predict_with_ev(
        home_team=request.home_team,
        away_team=request.away_team,
        home_xg=home_xg,
        away_xg=away_xg,
        market_odds=market_odds,
        league_avg=request.league_avg
    )
    
    # Add market odds to response
    result['market_odds_used'] = market_odds
    
    return result


@app.post("/predict/batch")
async def batch_predict(request: BatchMatchRequest):
    """Batch prediction"""
    results = []
    
    for req in request.matches:
        home_xg = req.home_xg if req.home_xg else random.uniform(1.2, 2.2)
        away_xg = req.away_xg if req.away_xg else random.uniform(0.8, 1.6)
        
        pred = predictor.predict(
            home_team=req.home_team,
            away_team=req.away_team,
            home_xg=home_xg,
            away_xg=away_xg,
            use_mc=req.use_mc,
            league_avg=req.league_avg
        )
        results.append(pred)
    
    return {"predictions": results, "count": len(results)}


@app.get("/monte-carlo")
async def monte_carlo_endpoint(
    home_xg: float = 2.1,
    away_xg: float = 1.4,
    n_sims: int = 10000
):
    """Monte Carlo simulation"""
    results = mc_simulator.simulate(home_xg, away_xg, n_sims)
    return results


@app.get("/leagues")
async def leagues():
    """Available leagues"""
    return {
        "leagues": [
            {"code": "PL", "name": "Premier League", "avg_goals": 2.85},
            {"code": "PD", "name": "La Liga", "avg_goals": 2.72},
            {"code": "BL1", "name": "Bundesliga", "avg_goals": 2.95},
            {"code": "SA", "name": "Serie A", "avg_goals": 2.70},
            {"code": "FL1", "name": "Ligue 1", "avg_goals": 2.62},
        ]
    }


@app.get("/demo")
async def demo_predictions():
    """Demo predictions with all features"""
    predictor = ProfessionalPredictor()
    
    matches = [
        {"home_team": "Manchester City", "away_team": "Arsenal",
         "home_xg": 2.1, "away_xg": 1.4},
        {"home_team": "Liverpool", "away_team": "Chelsea",
         "home_xg": 1.8, "away_xg": 1.2},
        {"home_team": "Manchester United", "away_team": "Tottenham",
         "home_xg": 1.5, "away_xg": 1.6},
    ]
    
    results = predictor.batch_predict(matches, use_mc=True)
    
    # Add EV analysis for first match
    market_odds = {
        'home': 1.65,
        'draw': 3.80,
        'away': 5.00,
        'over_25': 1.90,
        'btts': 1.75
    }
    
    ev_result = predictor.predict_with_ev(
        "Manchester City", "Arsenal",
        2.1, 1.4,
        market_odds
    )
    
    return {
        "predictions": results,
        "ev_analysis_example": ev_result.get('best_value'),
        "full_ev": ev_result.get('value_analysis')
    }


@app.get("/ev-demo")
async def ev_demo():
    """Demo with EV calculation"""
    predictor = ProfessionalPredictor()
    
    # Example: Man City vs Arsenal
    home_xg = 2.1
    away_xg = 1.4
    
    # Market odds
    market_odds = {
        'home': 1.65,
        'draw': 3.80,
        'away': 5.00,
        'over_25': 1.90,
        'btts': 1.75
    }
    
    result = predictor.predict_with_ev(
        "Manchester City",
        "Arsenal",
        home_xg,
        away_xg,
        market_odds
    )
    
    return result


# Run server
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)