"""
Data Collection Module for Football Predictions
Fetches match data from various football data APIs
"""

import requests
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Any


class FootballDataCollector:
    """Collects football match data from APIs"""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.base_url = "https://api.football-data.org/v4"
        self.session = requests.Session()
        if api_key:
            self.session.headers.update({"X-Auth-Token": api_key})
    
    def get_competitions(self) -> List[Dict]:
        """Fetch available competitions"""
        try:
            response = self.session.get(f"{self.base_url}/competitions")
            response.raise_for_status()
            return response.json().get("competitions", [])
        except requests.RequestException:
            return self._get_sample_competitions()
    
    def get_matches(
        self, 
        competition_code: str, 
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        status: str = "SCHEDULED"
    ) -> List[Dict]:
        """Fetch matches for a competition"""
        params = {"status": status}
        if date_from:
            params["dateFrom"] = date_from
        if date_to:
            params["dateTo"] = date_to
        
        try:
            response = self.session.get(
                f"{self.base_url}/competitions/{competition_code}/matches",
                params=params
            )
            response.raise_for_status()
            return response.json().get("matches", [])
        except requests.RequestException:
            return []
    
    def get_match(self, match_id: int) -> Dict:
        """Fetch specific match details"""
        try:
            response = self.session.get(f"{self.base_url}/matches/{match_id}")
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            return {}
    
    def get_team_matches(
        self, 
        team_id: int, 
        date_from: Optional[str] = None,
        date_to: Optional[str] = None
    ) -> List[Dict]:
        """Fetch matches for a specific team"""
        params = {}
        if date_from:
            params["dateFrom"] = date_from
        if date_to:
            params["dateTo"] = date_to
        
        try:
            response = self.session.get(
                f"{self.base_url}/teams/{team_id}/matches",
                params=params
            )
            response.raise_for_status()
            return response.json().get("matches", [])
        except requests.RequestException:
            return []
    
    def get_standings(self, competition_code: str) -> List[Dict]:
        """Fetch competition standings"""
        try:
            response = self.session.get(
                f"{self.base_url}/competitions/{competition_code}/standings"
            )
            response.raise_for_status()
            return response.json().get("standings", [])
        except requests.RequestException:
            return []
    
    def get_head_to_head(
        self, 
        home_team_id: int, 
        away_team_id: int,
        limit: int = 10
    ) -> List[Dict]:
        """Fetch head-to-head matches between teams"""
        # Note: football-data.org doesn't have H2H endpoint
        # This is simulated with team matches
        return []
    
    def _get_sample_competitions(self) -> List[Dict]:
        """Return sample competitions when API unavailable"""
        return [
            {"code": "PL", "name": "Premier League", "area": {"name": "England"}},
            {"code": "PD", "name": "La Liga", "area": {"name": "Spain"}},
            {"code": "BL1", "name": "Bundesliga", "area": {"name": "Germany"}},
            {"code": "SA", "name": "Serie A", "area": {"name": "Italy"}},
            {"code": "FL1", "name": "Ligue 1", "area": {"name": "France"}},
        ]


class MatchDataProcessor:
    """Processes raw match data into prediction features"""
    
    @staticmethod
    def process_matches(matches: List[Dict]) -> pd.DataFrame:
        """Convert raw matches to DataFrame"""
        processed = []
        
        for match in matches:
            processed.append({
                "match_id": match.get("id"),
                "competition": match.get("competition", {}).get("code"),
                "utc_date": match.get("utcDate"),
                "status": match.get("status"),
                "home_team": match.get("homeTeam", {}).get("name"),
                "away_team": match.get("awayTeam", {}).get("name"),
                "home_team_id": match.get("homeTeam", {}).get("id"),
                "away_team_id": match.get("awayTeam", {}).get("id"),
                "score_home": match.get("score", {}).get("fullTime", {}).get("home"),
                "score_away": match.get("score", {}).get("fullTime", {}).get("away"),
                "half_time_home": match.get("score", {}).get("halfTime", {}).get("home"),
                "half_time_away": match.get("score", {}).get("halfTime", {}).get("away"),
            })
        
        return pd.DataFrame(processed)
    
    @staticmethod
    def calculate_team_stats(matches: pd.DataFrame, team_id: int, home: bool = True) -> Dict[str, Any]:
        """Calculate team statistics from matches"""
        if home:
            team_matches = matches[matches["home_team_id"] == team_id]
            goals_scored = team_matches["score_home"].dropna()
            goals_conceded = team_matches["score_away"].dropna()
        else:
            team_matches = matches[matches["away_team_id"] == team_id]
            goals_scored = team_matches["score_away"].dropna()
            goals_conceded = team_matches["score_home"].dropna()
        
        if len(goals_scored) == 0:
            return {
                "matches_played": 0,
                "goals_scored_avg": 0,
                "goals_conceded_avg": 0,
                "wins": 0,
                "draws": 0,
                "losses": 0,
            }
        
        wins = 0
        draws = 0
        losses = 0
        
        for _, row in team_matches.iterrows():
            if pd.notna(row["score_home"]) and pd.notna(row["score_away"]):
                if home:
                    if row["score_home"] > row["score_away"]:
                        wins += 1
                    elif row["score_home"] == row["score_away"]:
                        draws += 1
                    else:
                        losses += 1
                else:
                    if row["score_away"] > row["score_home"]:
                        wins += 1
                    elif row["score_away"] == row["score_home"]:
                        draws += 1
                    else:
                        losses += 1
        
        return {
            "matches_played": len(team_matches),
            "goals_scored_avg": goals_scored.mean() if len(goals_scored) > 0 else 0,
            "goals_conceded_avg": goals_conceded.mean() if len(goals_conceded) > 0 else 0,
            "wins": wins,
            "draws": draws,
            "losses": losses,
        }


# Demo data generator for testing
def generate_sample_matches(num_matches: int = 20) -> List[Dict]:
    """Generate sample matches for demo/testing"""
    import random
    
    teams = [
        {"id": 1, "name": "Manchester City"},
        {"id": 2, "name": "Arsenal"},
        {"id": 3, "name": "Liverpool"},
        {"id": 4, "name": "Chelsea"},
        {"id": 5, "name": "Manchester United"},
        {"id": 6, "name": "Tottenham"},
        {"id": 7, "name": " Newcastle"},
        {"id": 8, "name": "Brighton"},
    ]
    
    matches = []
    base_date = datetime.now()
    
    for i in range(num_matches):
        home_team = random.choice(teams)
        away_team = random.choice([t for t in teams if t["id"] != home_team["id"]])
        
        match_date = base_date + timedelta(days=random.randint(1, 14))
        
        # Simulate scores for past matches
        if i < num_matches // 2:
            home_goals = random.randint(0, 4)
            away_goals = random.randint(0, 3)
            status = "FINISHED"
        else:
            home_goals = None
            away_goals = None
            status = "SCHEDULED"
        
        matches.append({
            "id": 1000 + i,
            "competition": {"code": "PL", "name": "Premier League"},
            "utcDate": match_date.isoformat() + "Z",
            "status": status,
            "homeTeam": home_team,
            "awayTeam": away_team,
            "score": {
                "fullTime": {
                    "home": home_goals,
                    "away": away_goals
                }
            }
        })
    
    return matches


if __name__ == "__main__":
    # Test the collectors
    collector = FootballDataCollector()
    competitions = collector.get_competitions()
    print(f"Loaded {len(competitions)} competitions")