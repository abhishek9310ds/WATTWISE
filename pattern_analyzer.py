"""
Pattern Analysis Module
=======================

Looks for patterns in energy consumption over time.

I analyze:
- Which hours have highest usage
- Weekday vs weekend differences
- Monthly/seasonal changes

This helps understand when energy is being used and identify
times when usage could be reduced.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from scipy import stats


class PatternAnalyzer:
    """
    Finds patterns in energy consumption data.
    Looks at hourly, weekly, and seasonal trends.
    """

    def __init__(self):
        """Initialize the Pattern Analyzer."""
        self.analysis_results = {}

    def analyze(self, consumption_data: pd.DataFrame) -> Dict:
        """
        Run comprehensive pattern analysis.

        Args:
            consumption_data: DataFrame with 'timestamp' and 'consumption'

        Returns:
            Complete pattern analysis results
        """
        if consumption_data.empty or len(consumption_data) < 24:
            return self._empty_result()

        df = consumption_data.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Extract time features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_name'] = df['timestamp'].dt.day_name()
        df['month'] = df['timestamp'].dt.month
        df['date'] = df['timestamp'].dt.date
        df['is_weekend'] = df['day_of_week'].isin([5, 6])

        results = {
            'hourly_patterns': self._analyze_hourly_patterns(df),
            'daily_patterns': self._analyze_daily_patterns(df),
            'weekly_patterns': self._analyze_weekly_patterns(df),
            'seasonal_patterns': self._analyze_seasonal_patterns(df),
            'peak_analysis': self._analyze_peaks(df),
            'statistics': self._calculate_statistics(df),
            'anomalies': self._detect_pattern_anomalies(df),
            'benchmarks': self._calculate_benchmarks(df)
        }

        self.analysis_results = results
        return results

    def _analyze_hourly_patterns(self, df: pd.DataFrame) -> Dict:
        """Analyze consumption by hour of day."""
        hourly = df.groupby('hour')['consumption'].agg(['mean', 'std', 'min', 'max', 'count'])

        # Identify peak and off-peak hours
        peak_hour = hourly['mean'].idxmax()
        off_peak_hour = hourly['mean'].idxmin()

        # Morning/evening patterns
        morning_avg = df[df['hour'].between(6, 11)]['consumption'].mean()
        afternoon_avg = df[df['hour'].between(12, 17)]['consumption'].mean()
        evening_avg = df[df['hour'].between(18, 23)]['consumption'].mean()
        night_avg = df[df['hour'].between(0, 5)]['consumption'].mean()

        # Calculate variability
        hourly_cv = (hourly['std'] / hourly['mean']).mean()

        return {
            'hourly_averages': {
                str(hour): round(row['mean'], 2)
                for hour, row in hourly.iterrows()
            },
            'peak_hour': int(peak_hour),
            'peak_average': round(hourly.loc[peak_hour, 'mean'], 2),
            'off_peak_hour': int(off_peak_hour),
            'off_peak_average': round(hourly.loc[off_peak_hour, 'mean'], 2),
            'period_averages': {
                'morning_6_11': round(morning_avg, 2),
                'afternoon_12_17': round(afternoon_avg, 2),
                'evening_18_23': round(evening_avg, 2),
                'night_0_5': round(night_avg, 2)
            },
            'peak_to_off_peak_ratio': round(
                hourly.loc[peak_hour, 'mean'] / max(hourly.loc[off_peak_hour, 'mean'], 0.01), 2
            ),
            'hourly_variability_cv': round(hourly_cv, 3),
            'chart_data': {
                'hours': [str(h) for h in range(24)],
                'averages': [round(hourly.loc[h, 'mean'], 2) if h in hourly.index else 0 for h in range(24)],
                'std_dev': [round(hourly.loc[h, 'std'], 2) if h in hourly.index else 0 for h in range(24)]
            }
        }

    def _analyze_daily_patterns(self, df: pd.DataFrame) -> Dict:
        """Analyze consumption by day."""
        daily = df.groupby('date')['consumption'].agg(['sum', 'mean', 'std', 'min', 'max'])

        # Day-over-day change
        daily['change_pct'] = daily['sum'].pct_change() * 100

        # Identify patterns
        highest_day = daily['sum'].idxmax()
        lowest_day = daily['sum'].idxmin()

        # Trend analysis
        if len(daily) >= 7:
            recent_trend = daily['sum'].tail(7).mean()
            previous_trend = daily['sum'].head(7).mean()
            trend_direction = 'increasing' if recent_trend > previous_trend else 'decreasing'
            trend_pct = abs((recent_trend - previous_trend) / previous_trend * 100)
        else:
            trend_direction = 'stable'
            trend_pct = 0

        return {
            'daily_totals': {
                str(date): round(row['sum'], 2)
                for date, row in daily.iterrows()
            },
            'highest_consumption_day': str(highest_day),
            'highest_consumption': round(daily.loc[highest_day, 'sum'], 2),
            'lowest_consumption_day': str(lowest_day),
            'lowest_consumption': round(daily.loc[lowest_day, 'sum'], 2),
            'average_daily_consumption': round(daily['sum'].mean(), 2),
            'daily_std_dev': round(daily['sum'].std(), 2),
            'trend_direction': trend_direction,
            'trend_percentage': round(trend_pct, 2),
            'chart_data': {
                'dates': [str(d) for d in daily.index],
                'totals': [round(v, 2) for v in daily['sum'].tolist()],
                'averages': [round(v, 2) for v in daily['mean'].tolist()]
            }
        }

    def _analyze_weekly_patterns(self, df: pd.DataFrame) -> Dict:
        """Analyze consumption by day of week."""
        weekly = df.groupby('day_of_week')['consumption'].agg(['mean', 'sum', 'std'])
        day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

        # Weekday vs weekend
        weekday_avg = df[~df['is_weekend']]['consumption'].mean()
        weekend_avg = df[df['is_weekend']]['consumption'].mean()

        weekday_total = df[~df['is_weekend']]['consumption'].sum()
        weekend_total = df[df['is_weekend']]['consumption'].sum()

        return {
            'day_averages': {
                day_names[i]: round(weekly.loc[i, 'mean'], 2) if i in weekly.index else 0
                for i in range(7)
            },
            'weekday_average': round(weekday_avg, 2),
            'weekend_average': round(weekend_avg, 2),
            'weekday_total': round(weekday_total, 2),
            'weekend_total': round(weekend_total, 2),
            'weekday_weekend_ratio': round(weekday_avg / max(weekend_avg, 0.01), 2),
            'peak_day': day_names[weekly['mean'].idxmax()] if not weekly.empty else 'N/A',
            'lowest_day': day_names[weekly['mean'].idxmin()] if not weekly.empty else 'N/A',
            'chart_data': {
                'days': day_names,
                'averages': [round(weekly.loc[i, 'mean'], 2) if i in weekly.index else 0 for i in range(7)]
            }
        }

    def _analyze_seasonal_patterns(self, df: pd.DataFrame) -> Dict:
        """Analyze seasonal consumption patterns."""
        if 'month' not in df.columns:
            return {'available': False, 'message': 'Insufficient data for seasonal analysis'}

        monthly = df.groupby('month')['consumption'].agg(['mean', 'sum', 'count'])

        seasons = {
            'winter': [12, 1, 2],
            'spring': [3, 4, 5],
            'summer': [6, 7, 8],
            'fall': [9, 10, 11]
        }

        season_avgs = {}
        for season, months in seasons.items():
            season_data = df[df['month'].isin(months)]
            if not season_data.empty:
                season_avgs[season] = round(season_data['consumption'].mean(), 2)

        # Find peak season
        peak_season = max(season_avgs, key=season_avgs.get) if season_avgs else 'N/A'

        return {
            'available': True,
            'monthly_averages': {
                str(month): round(row['mean'], 2)
                for month, row in monthly.iterrows()
            },
            'seasonal_averages': season_avgs,
            'peak_season': peak_season,
            'seasonal_variation': round(
                max(season_avgs.values()) - min(season_avgs.values()), 2
            ) if season_avgs else 0,
            'chart_data': {
                'months': ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
                'averages': [round(monthly.loc[i, 'mean'], 2) if i in monthly.index else 0 for i in range(1, 13)]
            }
        }

    def _analyze_peaks(self, df: pd.DataFrame) -> Dict:
        """Analyze peak consumption patterns."""
        # Overall peak
        peak_consumption = df['consumption'].max()
        peak_timestamp = df.loc[df['consumption'].idxmax(), 'timestamp']

        # Peak hours definition (typically 8 AM - 10 PM)
        peak_hours = df[df['hour'].between(8, 22)]
        peak_hours_consumption = peak_hours['consumption'].sum()
        peak_hours_pct = peak_hours_consumption / df['consumption'].sum() * 100

        # Top 10% consumption events
        threshold_90 = df['consumption'].quantile(0.9)
        high_consumption_events = df[df['consumption'] >= threshold_90]

        # Peak duration (hours above average)
        avg_consumption = df['consumption'].mean()
        peak_duration = len(df[df['consumption'] > avg_consumption])

        return {
            'peak_consumption': round(peak_consumption, 2),
            'peak_timestamp': str(peak_timestamp),
            'peak_hours_total_consumption': round(peak_hours_consumption, 2),
            'peak_hours_percentage': round(peak_hours_pct, 2),
            'high_consumption_events_count': len(high_consumption_events),
            'high_consumption_threshold': round(threshold_90, 2),
            'peak_duration_hours': peak_duration,
            'peak_intensity_ratio': round(peak_consumption / avg_consumption, 2)
        }

    def _calculate_statistics(self, df: pd.DataFrame) -> Dict:
        """Calculate comprehensive statistics."""
        consumption = df['consumption']

        return {
            'count': len(consumption),
            'mean': round(consumption.mean(), 2),
            'median': round(consumption.median(), 2),
            'std_dev': round(consumption.std(), 2),
            'variance': round(consumption.var(), 2),
            'min': round(consumption.min(), 2),
            'max': round(consumption.max(), 2),
            'range': round(consumption.max() - consumption.min(), 2),
            'iqr': round(consumption.quantile(0.75) - consumption.quantile(0.25), 2),
            'coefficient_of_variation': round(consumption.std() / consumption.mean(), 4),
            'skewness': round(stats.skew(consumption), 4),
            'kurtosis': round(stats.kurtosis(consumption), 4),
            'quartiles': {
                'q1': round(consumption.quantile(0.25), 2),
                'q2': round(consumption.quantile(0.50), 2),
                'q3': round(consumption.quantile(0.75), 2)
            }
        }

    def _detect_pattern_anomalies(self, df: pd.DataFrame) -> Dict:
        """Detect anomalies in consumption patterns."""
        consumption = df['consumption']
        mean = consumption.mean()
        std = consumption.std()

        if std == 0:
            return {'anomalies': [], 'count': 0}

        # Z-score based detection
        z_scores = (consumption - mean) / std
        anomaly_threshold = 2.5

        anomalies = []
        for idx, row in df.iterrows():
            z = (row['consumption'] - mean) / std
            if abs(z) > anomaly_threshold:
                anomalies.append({
                    'timestamp': str(row['timestamp']),
                    'consumption': round(row['consumption'], 2),
                    'z_score': round(z, 2),
                    'type': 'high' if z > 0 else 'low'
                })

        return {
            'anomalies': anomalies,
            'count': len(anomalies),
            'threshold_z_score': anomaly_threshold,
            'anomaly_rate': round(len(anomalies) / len(df) * 100, 2)
        }

    def _calculate_benchmarks(self, df: pd.DataFrame) -> Dict:
        """Calculate benchmark comparisons."""
        avg_consumption = df['consumption'].mean()

        # Industry benchmarks (typical commercial facility)
        benchmarks = {
            'office_small': 30,      # kWh/hour
            'office_medium': 75,
            'office_large': 150,
            'retail': 100,
            'industrial_light': 250,
            'industrial_heavy': 500
        }

        comparisons = {}
        for facility_type, benchmark in benchmarks.items():
            efficiency_ratio = benchmark / max(avg_consumption, 0.1)
            status = 'above' if avg_consumption > benchmark else 'below'
            comparisons[facility_type] = {
                'benchmark': benchmark,
                'actual': round(avg_consumption, 2),
                'status': status,
                'efficiency_ratio': round(min(efficiency_ratio, 2), 2)
            }

        return {
            'actual_average': round(avg_consumption, 2),
            'facility_comparisons': comparisons,
            'recommended_facility_type': min(
                benchmarks.keys(),
                key=lambda x: abs(benchmarks[x] - avg_consumption)
            )
        }

    def _empty_result(self) -> Dict:
        """Return empty result when insufficient data."""
        return {
            'hourly_patterns': {},
            'daily_patterns': {},
            'weekly_patterns': {},
            'seasonal_patterns': {'available': False},
            'peak_analysis': {},
            'statistics': {},
            'anomalies': {'anomalies': [], 'count': 0},
            'benchmarks': {}
        }

    def get_heatmap_data(self, df: pd.DataFrame) -> Dict:
        """
        Generate data for consumption heatmap.

        Args:
            df: DataFrame with consumption data

        Returns:
            Heatmap data structure
        """
        if df.empty:
            return {'hours': [], 'days': [], 'values': []}

        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.hour
        df['date'] = df['timestamp'].dt.date

        # Pivot for heatmap
        heatmap_data = df.pivot_table(
            values='consumption',
            index='hour',
            columns='date',
            aggfunc='mean'
        )

        return {
            'hours': list(range(24)),
            'days': [str(d) for d in heatmap_data.columns],
            'values': heatmap_data.values.tolist()
        }
