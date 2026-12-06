"""queue_analytics - trajectory-based retail queue analytics (Phases 8-9).

Input : MOT-format tracks (frame, track_id, x, y, w, h, conf) from ByteTrack / BoT-SORT.
Output: per-customer records (served / abandoned / passerby ...), queue length
        over time, waiting-time statistics.
"""
from .config import AnalyticsConfig, load_config
from .analytics import AnalysisResult, analyze_tracks

__all__ = ["AnalyticsConfig", "load_config", "AnalysisResult", "analyze_tracks"]
__version__ = "0.1.0"
