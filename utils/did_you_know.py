"""
Did You Know? Feature - Educational facts about NASA exoplanet discoveries
"""

import random
import time
from typing import List, Dict

class DidYouKnowFacts:
    """Educational facts about NASA exoplanet discoveries"""
    
    def __init__(self):
        self.facts = [
            {
                "fact": "NASA's Kepler Space Telescope discovered over 2,600 confirmed exoplanets during its 9-year mission!",
                "icon": "🔭",
                "category": "Discovery",
                "source": "NASA Kepler Mission"
            },
            {
                "fact": "The closest known exoplanet is Proxima Centauri b, located just 4.24 light-years away from Earth.",
                "icon": "🌍",
                "category": "Distance",
                "source": "European Southern Observatory"
            },
            {
                "fact": "TESS (Transiting Exoplanet Survey Satellite) can detect planets as small as Earth orbiting nearby stars!",
                "icon": "🛰️",
                "category": "Technology",
                "source": "NASA TESS Mission"
            },
            {
                "fact": "The largest known exoplanet, HAT-P-67b, has a radius 2.085 times that of Jupiter but is less dense than cork!",
                "icon": "🪐",
                "category": "Size",
                "source": "Harvard-Smithsonian Center for Astrophysics"
            },
            {
                "fact": "Kepler-452b is called 'Earth's cousin' - it's in the habitable zone and only 60% larger than Earth!",
                "icon": "🌎",
                "category": "Habitability",
                "source": "NASA Kepler Mission"
            },
            {
                "fact": "The transit method can detect planets that block as little as 0.01% of their star's light - incredibly precise!",
                "icon": "📊",
                "category": "Method",
                "source": "NASA Exoplanet Archive"
            },
            {
                "fact": "TOI-849b is a 'naked' planetary core - a gas giant that lost its atmosphere, revealing its solid interior!",
                "icon": "💎",
                "category": "Composition",
                "source": "University of Warwick"
            },
            {
                "fact": "The James Webb Space Telescope can analyze exoplanet atmospheres and detect water vapor, oxygen, and methane!",
                "icon": "🔬",
                "category": "Atmosphere",
                "source": "NASA JWST Mission"
            },
            {
                "fact": "K2-18b, 124 light-years away, has water vapor in its atmosphere and temperatures suitable for liquid water!",
                "icon": "💧",
                "category": "Water",
                "source": "Hubble Space Telescope"
            },
            {
                "fact": "The TRAPPIST-1 system has 7 Earth-sized planets, with 3 in the habitable zone - a planetary treasure trove!",
                "icon": "🌟",
                "category": "Systems",
                "source": "Spitzer Space Telescope"
            }
        ]
        
        self.current_index = 0
        self.last_rotation_time = time.time()
        self.rotation_interval = 3  # seconds
    
    def get_current_fact(self) -> Dict[str, str]:
        """Get the current fact with automatic rotation"""
        current_time = time.time()
        
        # Auto-rotate every 3 seconds
        if current_time - self.last_rotation_time >= self.rotation_interval:
            self.current_index = (self.current_index + 1) % len(self.facts)
            self.last_rotation_time = current_time
        
        return self.facts[self.current_index]
    
    def get_random_fact(self) -> Dict[str, str]:
        """Get a random fact"""
        return random.choice(self.facts)
    
    def get_facts_by_category(self, category: str) -> List[Dict[str, str]]:
        """Get facts filtered by category"""
        return [fact for fact in self.facts if fact['category'].lower() == category.lower()]
    
    def get_all_categories(self) -> List[str]:
        """Get all available categories"""
        return list(set(fact['category'] for fact in self.facts))
    
    def get_total_facts(self) -> int:
        """Get total number of facts"""
        return len(self.facts)
    
    def reset_rotation(self):
        """Reset the rotation timer"""
        self.last_rotation_time = time.time()
    
    def set_rotation_interval(self, seconds: int):
        """Set custom rotation interval"""
        self.rotation_interval = max(1, seconds)  # Minimum 1 second