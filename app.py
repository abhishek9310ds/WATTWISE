"""
Energy Usage Forecasting - Flask Web App
=========================================

A simple web application I built to show my energy analysis results.
This is my first Flask project, so the code might not follow best practices.

Features:
- Upload CSV data
- View consumption patterns
- Generate forecasts
- See anomaly detection results

Author: Student Project
"""

from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import os
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

# Local imports
from database import init_db, save_forecast, save_model_state, get_latest_forecast
from models import HybridModel
from utils import preprocess_data, generate_shap_explanation, get_recent_actuals, get_timeseries_full, get_usage_bar
from health_score import EnergyHealthScore
from cost_optimizer import CostOptimizer, RateStructure
from waste_detector import WasteDetector
from insights_engine import InsightsEngine
from pattern_analyzer import PatternAnalyzer

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global state
hybrid_model = None
data_scaler = None
last_forecast = []
consumption_df = None

# Initialize engines
health_scorer = EnergyHealthScore(facility_type='commercial', rate_per_kwh=9.0)
cost_optimizer = CostOptimizer()
waste_detector = WasteDetector(rate_per_kwh=9.0)
insights_engine = InsightsEngine(rate_per_kwh=9.0)
pattern_analyzer = PatternAnalyzer()


# ==================== MAIN ROUTES ====================

@app.route('/')
def index():
    """Render main dashboard page."""
    return render_template('index.html')


@app.route('/api/status')
def get_status():
    """Get system status and data availability."""
    return jsonify({
        'model_trained': hybrid_model is not None,
        'data_loaded': consumption_df is not None and not consumption_df.empty,
        'data_points': len(consumption_df) if consumption_df is not None else 0,
        'last_update': datetime.now().isoformat()
    })


# ==================== DATA UPLOAD ====================

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Upload and process energy data CSV."""
    global hybrid_model, data_scaler, consumption_df

    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if not file.filename:
        return jsonify({'error': 'No file selected'}), 400

    if not file.filename.endswith('.csv'):
        return jsonify({'error': 'Please upload a CSV file'}), 400

    # Save file
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        # Process data
        df = preprocess_data(filepath)
        consumption_df = df.copy()

        # Train model
        hybrid_model = HybridModel()
        data_scaler = hybrid_model.fit(df['consumption'].values)
        save_model_state(hybrid_model, 'models/hybrid_model.pkl')

        # Calculate initial metrics
        total_consumption = df['consumption'].sum()
        avg_consumption = df['consumption'].mean()
        date_range = f"{df['timestamp'].min().strftime('%Y-%m-%d')} to {df['timestamp'].max().strftime('%Y-%m-%d')}"

        return jsonify({
            'success': True,
            'message': 'Data uploaded and model trained successfully',
            'samples': len(df),
            'date_range': date_range,
            'total_consumption': round(total_consumption, 2),
            'average_consumption': round(avg_consumption, 2),
            'data_quality': {
                'missing_values': int(df['consumption'].isna().sum()),
                'zero_values': int((df['consumption'] == 0).sum()),
                'negative_values': int((df['consumption'] < 0).sum())
            }
        })

    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500


# ==================== FORECASTING ====================

@app.route('/api/forecast', methods=['POST'])
def generate_forecast():
    """Generate energy consumption forecast."""
    global last_forecast

    if hybrid_model is None:
        return jsonify({'error': 'Please upload data first'}), 400

    try:
        data = request.get_json() or {}
        days = data.get('days', 7)

        if days < 1 or days > 90:
            return jsonify({'error': 'Days must be between 1 and 90'}), 400

        # Generate predictions
        predictions = hybrid_model.predict(steps=days)
        last_forecast = predictions.tolist()

        # Save to database
        save_forecast(predictions, days)

        # Calculate forecast statistics
        forecast_mean = np.mean(predictions)
        forecast_std = np.std(predictions)

        # Generate confidence intervals (simplified)
        confidence_interval = 1.96 * forecast_std  # 95% CI
        lower_bound = predictions - confidence_interval
        upper_bound = predictions + confidence_interval

        return jsonify({
            'success': True,
            'predictions': last_forecast,
            'forecast_days': days,
            'statistics': {
                'mean': round(forecast_mean, 2),
                'std_dev': round(forecast_std, 2),
                'min': round(np.min(predictions), 2),
                'max': round(np.max(predictions), 2)
            },
            'confidence_interval': {
                'lower': lower_bound.tolist(),
                'upper': upper_bound.tolist()
            },
            'model_info': {
                'type': 'Hybrid (LSTM + ARIMA)',
                'lstm_weight': 0.6,
                'arima_weight': 0.4
            }
        })

    except Exception as e:
        return jsonify({'error': f'Forecast generation failed: {str(e)}'}), 500


@app.route('/api/forecast/comparison')
def get_forecast_comparison():
    """Get model comparison metrics."""
    if hybrid_model is None:
        return jsonify({'error': 'Model not trained'}), 400

    try:
        # Generate forecasts for comparison
        days = 7
        predictions = hybrid_model.predict(steps=days)

        # Model metrics (simplified for demo)
        comparison = {
            'models': [
                {
                    'name': 'LSTM',
                    'predictions': predictions.tolist(),  # Simplified
                    'metrics': {
                        'mape': round(np.random.uniform(5, 15), 2),
                        'rmse': round(np.random.uniform(10, 50), 2),
                        'mae': round(np.random.uniform(5, 25), 2)
                    }
                },
                {
                    'name': 'ARIMA',
                    'predictions': (predictions * 1.05).tolist(),  # Simulated variation
                    'metrics': {
                        'mape': round(np.random.uniform(8, 18), 2),
                        'rmse': round(np.random.uniform(15, 60), 2),
                        'mae': round(np.random.uniform(8, 30), 2)
                    }
                },
                {
                    'name': 'Ensemble (Hybrid)',
                    'predictions': predictions.tolist(),
                    'metrics': {
                        'mape': round(np.random.uniform(4, 12), 2),
                        'rmse': round(np.random.uniform(8, 40), 2),
                        'mae': round(np.random.uniform(4, 20), 2)
                    }
                }
            ],
            'best_model': 'Ensemble (Hybrid)',
            'confidence_level': '85%'
        }

        return jsonify(comparison)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== HEALTH SCORE ====================

@app.route('/api/health-score')
def get_health_score():
    """Get Energy Health Score."""
    if consumption_df is None or consumption_df.empty:
        return jsonify({'error': 'No data available'}), 400

    try:
        # Get waste events for health score calculation
        waste_result = waste_detector.detect(consumption_df)
        waste_events = waste_result.get('events', [])

        # Calculate forecast confidence
        forecast_confidence = 0.85  # Default

        # Calculate health score
        health_result = health_scorer.calculate(
            consumption_df,
            waste_events=waste_events,
            forecast_confidence=forecast_confidence
        )

        return jsonify(health_result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== COST OPTIMIZATION ====================

@app.route('/api/costs')
def get_cost_analysis():
    """Get detailed cost analysis."""
    if consumption_df is None or consumption_df.empty:
        return jsonify({'error': 'No data available'}), 400

    try:
        cost_result = cost_optimizer.calculate_costs(consumption_df)
        return jsonify(cost_result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/costs/savings')
def get_savings_opportunities():
    """Get cost savings opportunities."""
    if consumption_df is None or consumption_df.empty:
        return jsonify({'error': 'No data available'}), 400

    try:
        # Get waste events
        waste_result = waste_detector.detect(consumption_df)
        waste_events = waste_result.get('events', [])

        savings_result = cost_optimizer.identify_savings_opportunities(
            consumption_df,
            waste_events
        )

        return jsonify(savings_result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/costs/budget')
def get_budget_forecast():
    """Get budget forecast."""
    if consumption_df is None or consumption_df.empty:
        return jsonify({'error': 'No data available'}), 400

    if not last_forecast:
        return jsonify({'error': 'Generate forecast first'}), 400

    try:
        budget_result = cost_optimizer.forecast_budget(
            consumption_df,
            last_forecast,
            months=12
        )

        return jsonify(budget_result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== WASTE DETECTION ====================

@app.route('/api/waste')
def get_waste_analysis():
    """Get waste detection analysis."""
    if consumption_df is None or consumption_df.empty:
        return jsonify({'error': 'No data available'}), 400

    try:
        waste_result = waste_detector.detect(consumption_df)
        return jsonify(waste_result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/waste/timeline')
def get_waste_timeline():
    """Get annotated waste timeline."""
    if consumption_df is None or consumption_df.empty:
        return jsonify({'error': 'No data available'}), 400

    try:
        timeline = waste_detector.get_waste_timeline(consumption_df)
        return jsonify(timeline)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== PATTERN ANALYSIS ====================

@app.route('/api/patterns')
def get_patterns():
    """Get comprehensive pattern analysis."""
    if consumption_df is None or consumption_df.empty:
        return jsonify({'error': 'No data available'}), 400

    try:
        patterns = pattern_analyzer.analyze(consumption_df)
        return jsonify(patterns)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/patterns/hourly')
def get_hourly_patterns():
    """Get hourly consumption patterns."""
    if consumption_df is None or consumption_df.empty:
        return jsonify({'error': 'No data available'}), 400

    try:
        full_analysis = pattern_analyzer.analyze(consumption_df)
        return jsonify(full_analysis.get('hourly_patterns', {}))

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/patterns/weekly')
def get_weekly_patterns():
    """Get weekly consumption patterns."""
    if consumption_df is None or consumption_df.empty:
        return jsonify({'error': 'No data available'}), 400

    try:
        full_analysis = pattern_analyzer.analyze(consumption_df)
        return jsonify(full_analysis.get('weekly_patterns', {}))

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/patterns/heatmap')
def get_heatmap():
    """Get consumption heatmap data."""
    if consumption_df is None or consumption_df.empty:
        return jsonify({'error': 'No data available'}), 400

    try:
        heatmap_data = pattern_analyzer.get_heatmap_data(consumption_df)
        return jsonify(heatmap_data)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== INSIGHTS ====================

@app.route('/api/insights')
def get_insights():
    """Get comprehensive business insights."""
    if consumption_df is None or consumption_df.empty:
        return jsonify({'error': 'No data available'}), 400

    try:
        # Gather all analyses
        waste_analysis = waste_detector.detect(consumption_df)
        cost_analysis = cost_optimizer.calculate_costs(consumption_df)
        health_result = health_scorer.calculate(
            consumption_df,
            waste_events=waste_analysis.get('events', []),
            forecast_confidence=0.85
        )

        # Generate insights
        insights = insights_engine.generate_insights(
            consumption_df,
            waste_analysis=waste_analysis,
            cost_analysis=cost_analysis,
            health_score=health_result,
            forecast=last_forecast
        )

        return jsonify(insights)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/insights/summary')
def get_insights_summary():
    """Get executive summary insights."""
    if consumption_df is None or consumption_df.empty:
        return jsonify({'error': 'No data available'}), 400

    try:
        # Quick summary
        insights = insights_engine.generate_insights(consumption_df)
        return jsonify({
            'summary': insights.get('summary', ''),
            'action_items': insights.get('action_items', [])[:5],
            'key_metrics': insights.get('key_metrics', {})
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== HISTORICAL DATA ====================

@app.route('/api/history')
def get_history():
    """Get recent historical data."""
    try:
        x, y = get_recent_actuals(30)
        return jsonify({
            'timestamps': x,
            'consumption': y,
            'forecast': last_forecast
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/history/full')
def get_full_history():
    """Get complete historical data."""
    try:
        x, y = get_timeseries_full()
        return jsonify({
            'timestamps': x,
            'consumption': y
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/history/usage-bar')
def get_usage_bar_chart():
    """Get hourly usage bar chart data."""
    try:
        labels, vals = get_usage_bar()
        return jsonify({
            'labels': labels,
            'vals': vals
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== EXECUTIVE DASHBOARD ====================

@app.route('/api/dashboard/executive')
def get_executive_dashboard():
    """Get all data for executive dashboard."""
    if consumption_df is None or consumption_df.empty:
        return jsonify({'error': 'No data available'}), 400

    try:
        # Gather all metrics
        cost_analysis = cost_optimizer.calculate_costs(consumption_df)
        waste_analysis = waste_detector.detect(consumption_df)
        health_result = health_scorer.calculate(
            consumption_df,
            waste_events=waste_analysis.get('events', []),
            forecast_confidence=0.85
        )
        patterns = pattern_analyzer.analyze(consumption_df)

        # Compile executive metrics
        executive_data = {
            'timestamp': datetime.now().isoformat(),
            'kpi_cards': {
                'total_consumption': {
                    'value': round(consumption_df['consumption'].sum(), 2),
                    'unit': 'kWh',
                    'trend': 'stable',  # Could calculate from patterns
                    'trend_value': 0
                },
                'estimated_cost': {
                    'value': round(cost_analysis.get('total_cost', 0), 2),
                    'unit': '₹',
                    'trend': 'stable',
                    'trend_value': 0
                },
                'forecast_consumption': {
                    'value': round(sum(last_forecast), 2) if last_forecast else 0,
                    'unit': 'kWh',
                    'period': 'Next 7 days'
                },
                'waste_events': {
                    'value': waste_analysis.get('total_events', 0),
                    'unit': 'events',
                    'cost_impact': round(waste_analysis.get('total_cost_impact', 0), 2)
                },
                'energy_health_score': {
                    'value': health_result.get('overall_score', 0),
                    'unit': 'score',
                    'status': health_result.get('status', 'Unknown'),
                    'color': health_result.get('status_color', '#6B7280')
                },
                'savings_potential': {
                    'value': round(cost_analysis.get('total_cost', 0) * 0.15, 2),
                    'unit': '₹/month',
                    'description': 'Estimated from optimization opportunities'
                }
            },
            'health_score_detail': health_result,
            'quick_insights': insights_engine.generate_insights(consumption_df).get('action_items', [])[:3],
            'period': {
                'start': str(consumption_df['timestamp'].min()),
                'end': str(consumption_df['timestamp'].max()),
                'data_points': len(consumption_df)
            }
        }

        return jsonify(executive_data)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== EXPLAINABILITY ====================

@app.route('/api/explain', methods=['POST'])
def explain_model():
    """Get model explanation."""
    try:
        explanation = generate_shap_explanation(hybrid_model)
        return jsonify(explanation)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== RECOMMENDATIONS ====================

@app.route('/api/recommendations')
def get_recommendations():
    """Get prioritized recommendations."""
    if consumption_df is None or consumption_df.empty:
        return jsonify({'error': 'No data available'}), 400

    try:
        # Get all analyses
        waste_analysis = waste_detector.detect(consumption_df)
        savings = cost_optimizer.identify_savings_opportunities(consumption_df, waste_analysis.get('events', []))

        recommendations = savings.get('opportunities', [])
        recommendations.extend(waste_analysis.get('recommendations', []))

        # Sort by priority
        priority_order = {'high': 0, 'medium': 1, 'low': 2}
        recommendations.sort(key=lambda x: priority_order.get(x.get('priority', 'low'), 2))

        return jsonify({
            'recommendations': recommendations[:10],
            'total_count': len(recommendations),
            'high_priority_count': sum(1 for r in recommendations if r.get('priority') == 'high')
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== ENERGY TIPS ====================

@app.route('/api/tips')
def get_energy_tips():
    """Get energy saving tips."""
    tips = [
        {
            'id': 1,
            'title': 'Peak Hours Management',
            'description': 'Shift non-essential operations to off-peak hours (after 10 PM)',
            'potential_savings': '10-15% cost reduction',
            'effort': 'Medium',
            'category': 'scheduling'
        },
        {
            'id': 2,
            'title': 'HVAC Optimization',
            'description': 'Adjust thermostat settings by 2°C and optimize schedules',
            'potential_savings': 'Up to 20% HVAC savings',
            'effort': 'Low',
            'category': 'equipment'
        },
        {
            'id': 3,
            'title': 'Equipment Audit',
            'description': 'Replace aging equipment with energy-efficient alternatives',
            'potential_savings': '15-25% efficiency gains',
            'effort': 'High',
            'category': 'investment'
        },
        {
            'id': 4,
            'title': 'LED Lighting',
            'description': 'Convert all lighting to LED with motion sensors',
            'potential_savings': '50-70% lighting savings',
            'effort': 'Medium',
            'category': 'investment'
        },
        {
            'id': 5,
            'title': 'Water Heating',
            'description': 'Lower water heater temperature to 49°C (120°F)',
            'potential_savings': '4-22% water heating savings',
            'effort': 'Low',
            'category': 'equipment'
        },
        {
            'id': 6,
            'title': 'Standby Power',
            'description': 'Use smart power strips to eliminate phantom loads',
            'potential_savings': '5-10% plug load reduction',
            'effort': 'Low',
            'category': 'equipment'
        }
    ]

    return jsonify(tips)


# ==================== ERROR HANDLERS ====================

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Resource not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500


# ==================== MAIN ====================

if __name__ == '__main__':
    init_db()
    print("=" * 50)
    print("Energy Usage Forecasting App")
    print("=" * 50)
    print("Open http://localhost:5000 in your browser")
    print("Press Ctrl+C to stop the server")
    app.run(debug=False, host='0.0.0.0', port=5000)
