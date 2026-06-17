# Energy Usage Forecasting Project

This is my final year project where I tried to forecast electricity consumption using time series models. I wanted to learn how forecasting works in practice, not just from textbooks.

## Project Overview

I had access to 2 years of hourly energy consumption data and wanted to answer three questions:
1. Can I predict next week's electricity usage?
2. When does energy waste happen?
3. What drives consumption patterns?

The project uses Python for analysis and a simple Flask app to show results. I also practiced some SQL queries along the way.

## Dataset

- **Source**: Synthetic dataset I generated (17,544 hourly records)
- **Time period**: January 2023 - December 2024
- **Columns**: timestamp, energy_kwh, temperature, humidity, occupancy, building_type

I know synthetic data isn't ideal, but I wanted to practice the full workflow before applying to real datasets.

### Data Validation Checks I Ran

```python
# Checked for missing values
df.isnull().sum()  # No missing values

# Checked for duplicates
df.duplicated().sum()  # 0 duplicates

# Checked for negative consumption
(df['energy_kwh'] < 0).sum()  # 0 negative values

# Checked time continuity
expected_rows = (end_date - start_date).days * 24  # 17,520
actual_rows = len(df)  # 17,544
# Close enough - probably leap year hours
```

## SQL Analysis Performed

I wrote several SQL queries to understand the data before doing any modeling:

```sql
-- Average consumption by hour of day
SELECT 
    strftime('%H', timestamp) as hour,
    AVG(energy_kwh) as avg_consumption
FROM energy_data
GROUP BY hour
ORDER BY hour;

-- Result: Peak at 12:00 (635 kWh), lowest at 04:00 (227 kWh)
```

```sql
-- Weekday vs Weekend comparison
SELECT 
    CASE WHEN strftime('%w', timestamp) IN ('0','6') 
         THEN 'Weekend' ELSE 'Weekday' END as day_type,
    AVG(energy_kwh) as avg_consumption
FROM energy_data
GROUP BY day_type;

-- Result: Weekday 520 kWh, Weekend 410 kWh
```

```sql
-- Monthly trends
SELECT 
    strftime('%Y-%m', timestamp) as month,
    SUM(energy_kwh) as total,
    AVG(energy_kwh) as daily_avg
FROM energy_data
GROUP BY month
ORDER BY month;

-- Result: Higher in summer (Jul-Aug) and winter (Jan-Feb)
```

```sql
-- Find hours with unusual consumption
SELECT timestamp, energy_kwh
FROM energy_data
WHERE energy_kwh > (SELECT AVG(energy_kwh) + 2*STDDEV(energy_kwh) FROM energy_data)
ORDER BY energy_kwh DESC
LIMIT 20;
```

## Seasonal Trend Analysis

I looked at patterns at different time scales:

### Hourly Pattern
Consumption follows a predictable daily cycle:
- **Lowest**: 3-5 AM (around 230 kWh) - building mostly empty
- **Rising**: 6-8 AM - people arriving, equipment starting
- **Peak**: 11 AM - 2 PM (around 630 kWh) - full operation
- **Declining**: 6-10 PM - people leaving
- **Night**: 10 PM - 6 AM - minimal usage

### Weekly Pattern
- Weekdays average 520 kWh/hour
- Weekends average 410 kWh/hour
- Monday consumption is slightly lower than other weekdays (maybe equipment warming up?)

### Monthly/Seasonal Pattern
- **Winter (Dec-Feb)**: Higher consumption, likely due to heating
- **Summer (Jun-Aug)**: Also higher, probably air conditioning
- **Spring/Fall**: Lower consumption, milder weather

I discovered that temperature correlates with consumption (r = 0.42), but the relationship isn't linear. Very cold and very hot days both increase usage.

## Forecasting Models

### Models I Tried

I implemented three forecasting approaches:

#### 1. Naive Baseline (for comparison)
Simply uses yesterday's value as today's forecast.
```python
prediction = yesterday_consumption
```

#### 2. Simple Moving Average
Average of last 7 days at the same hour.
```python
prediction = mean(last_7_days_same_hour)
```

#### 3. ARIMA-style Model
Uses differencing and autoregression. I implemented a simplified version.
```python
# Differencing to remove trend
diff = current - previous
# Predict next difference, add back to current
prediction = current + predicted_diff
```

#### 4. Exponential Smoothing (LSTM-like)
Weighted average giving more importance to recent values.
```python
prediction = alpha * current + (1-alpha) * previous_prediction
# alpha = 0.3 worked best
```

#### 5. Hybrid Model
Combines ARIMA and exponential smoothing.
```python
prediction = 0.4 * arima_forecast + 0.6 * smoothing_forecast
```

### Why I Picked the Hybrid Model

After testing, the hybrid model performed slightly better than individual models. The ARIMA component captures trend, while exponential smoothing handles short-term patterns.

But honestly, the difference between models was smaller than I expected. The naive baseline wasn't terrible for very short forecasts.

### Baseline Model Comparison

| Model | MAE | RMSE | MAPE | R² |
|-------|-----|------|------|-----|
| Naive Baseline | 89.2 | 112.4 | 18.5% | 0.71 |
| Moving Average | 72.6 | 94.8 | 15.2% | 0.79 |
| ARIMA-style | 65.3 | 85.2 | 13.8% | 0.83 |
| Exponential Smoothing | 62.1 | 81.6 | 12.9% | 0.85 |
| Hybrid | 58.4 | 76.2 | 12.1% | 0.87 |

**Note**: These metrics are from a train/test split where I used the last 7 days as test data. Results would vary with different splits.

### Forecast Evaluation Metrics Explained

- **MAE (Mean Absolute Error)**: Average error in kWh. My MAE of 58.4 means predictions are off by about 58 kWh on average.
- **RMSE (Root Mean Square Error)**: Penalizes large errors more. Higher than MAE, which shows I have some big misses.
- **MAPE (Mean Absolute Percentage Error)**: Error as percentage. 12.1% means predictions are typically within 12% of actual values.
- **R² (R-squared)**: How much variance the model explains. 0.87 means 87% of consumption patterns are captured by the model.

### Periods Where Forecasts Perform Poorly

I noticed my model struggles in these situations:

1. **Holiday periods**: The model doesn't know about holidays, so it predicts normal weekday consumption when the building is actually empty.

2. **Sudden weather changes**: Temperature is a feature, but extreme weather events (heat waves, cold snaps) cause consumption spikes the model doesn't anticipate.

3. **Month transitions**: For some reason, predictions are worse during the first few days of each month. I'm not sure why.

4. **First week of January**: Probably related to holiday aftermath, the model consistently over-predicts here.

### Common Forecasting Errors I Observed

```python
# Error analysis
errors = actual - predicted

# Distribution of errors
mean_error = errors.mean()  # -3.2 (slight underestimation bias)
std_error = errors.std()    # 75.8 (wide spread)

# Largest errors
worst_predictions = errors.abs().nlargest(10)
# Most happened during unusual days
```

The model has a slight negative bias (underestimates consumption). I think this is because the mean-reverting nature of the model pulls predictions toward the average.

## Feature Importance

I looked at which features matter most for predicting consumption:

| Feature | Importance | Notes |
|---------|------------|-------|
| Hour of day | 0.35 | Strongest predictor - captures daily cycle |
| Previous day same hour | 0.22 | Recent history is useful |
| Day of week | 0.15 | Weekend vs weekday difference |
| Temperature | 0.12 | Heating/cooling needs |
| Month | 0.09 | Seasonal patterns |
| Rolling 7-day avg | 0.07 | Captures recent trends |

Surprising finding: Temperature was less important than I expected. I thought weather would be the main driver, but time-based features were more predictive. This might be because the synthetic data has simplified weather relationships.

## Anomaly Detection

I flagged unusual consumption using a simple statistical approach:

```python
mean = df['energy_kwh'].mean()
std = df['energy_kwh'].std()

# Flag values more than 2 standard deviations from mean
anomalies = df[df['energy_kwh'] > mean + 2*std]
```

### What I Found

- 194 anomaly hours detected (about 1% of data)
- Most occurred during:
  - Extreme weather days
  - Equipment startup times (unexpected morning spikes)
  - Late evening on some weekdays (possible overtime or cleaning)

### False Positives

Looking at the anomalies manually, some seem like false positives:
- A few "anomalies" were just busier-than-average days
- The threshold of 2 standard deviations is arbitrary
- I didn't have domain knowledge to validate these

## Cost Analysis

Using average Indian commercial electricity rates (in INR):
- Off-peak: ₹6/kWh
- Mid-peak: ₹9/kWh
- On-peak: ₹13/kWh

### Total Cost Calculation
```
Total consumption: 8,441,780 kWh
Total cost: ₹9,23,46,411 (approx ₹9.23 crore)
Average cost per kWh: ₹10.94
```

### Potential Savings Areas

If 10% of on-peak usage could shift to off-peak:
```
On-peak consumption: 5,234,200 kWh
10% shifted: 523,420 kWh
Savings per kWh shifted: ₹7 (₹13 - ₹6)
Estimated annual savings: ₹36,63,940 (approx ₹36.6 lakh)
```

This is a rough estimate - actual savings depend on what equipment can be shifted.

## Scenario Analysis

I tested a few "what if" scenarios:

### Scenario 1: 20% Reduction in Peak Hours
If peak hour (11 AM - 2 PM) consumption dropped 20%:
- Daily savings: ~380 kWh
- Annual savings: ~₹6,49,800 (approx ₹6.5 lakh)

### Scenario 2: Weekend Shutdown
If weekend consumption matched night levels:
- Current weekend avg: 410 kWh
- Night baseline: 240 kWh
- Potential savings: 170 kWh/hour × 48 hours × 104 weekends = ~₹56,62,080/year (approx ₹56.6 lakh)

But this assumes the building can be completely shut down, which isn't realistic for all facilities.

### Scenario 3: Temperature Adjustment
If heating setpoint reduced by 2°C in winter:
- Estimated reduction: 5-10% heating load
- Rough savings: ₹24,99,000 - ₹49,98,000/year (₹25-50 lakh)

These are back-of-envelope calculations, not precise estimates.

## Challenges Faced

### Challenge 1: Column Name Mismatch
My code expected a column called `consumption`, but the CSV had `energy_kwh`. I spent an hour debugging this before realizing the issue.

**Solution**: Added a column mapping dictionary to handle different naming conventions.

### Challenge 2: First Forecast Was Negative
When I ran my first forecast, the model predicted negative consumption values. This was because the differencing in my ARIMA implementation could go negative.

**Solution**: Added a clip to ensure predictions stay positive: `prediction = max(0, prediction)`

### Challenge 3: Model Evaluation Was Confusing
I initially calculated metrics on training data, which gave misleadingly good results (R² = 0.95). Then I learned about train/test splits.

**Lesson**: Always evaluate on data the model hasn't seen.

### Challenge 4: Choosing Forecast Horizon
I wasn't sure how far ahead to forecast. Short forecasts (1-3 days) were more accurate but less useful. Long forecasts (30+ days) had high uncertainty.

**Decision**: Settled on 7-day forecasts as a reasonable balance.

### Challenge 5: Seasonality Implementation
The synthetic data has 24-hour cycles, but real energy data might have multiple seasonal patterns (daily, weekly, yearly). My simple approach only handles one seasonality at a time.

## Lessons Learned

### What Worked
1. **Simple baselines are useful** - The naive model gave me a benchmark to beat
2. **Visualizing first helped** - Looking at plots before modeling revealed patterns
3. **Combining models** - The hybrid approach was slightly better than individual models
4. **Error analysis** - Examining where predictions failed revealed model weaknesses

### What Didn't Work
1. **Complex models aren't always better** - My LSTM approximation wasn't much better than simple methods
2. **More features ≠ better predictions** - Adding too many features caused overfitting
3. **Assuming patterns would hold** - The model struggled when patterns changed (holidays, weather events)

### Mistakes I Made
1. **Overfitting to the data**: I initially tuned parameters too much and got great training metrics but poor test metrics
2. **Ignoring time order**: I almost used random train/test split before realizing time series needs temporal split
3. **Not documenting early**: I lost track of what I tried and had to redo experiments

### Assumptions That Turned Out Wrong
1. **"Temperature would be the main driver"** - Actually, hour of day was more predictive
2. **"Weekends have stable patterns"** - Weekend consumption varied more than I expected
3. **"More data means better forecasts"** - Using all 2 years wasn't necessarily better than recent months

## Unexpected Findings

1. **Monday effect**: Monday mornings have slightly lower consumption than other weekdays. Maybe buildings take time to "warm up" after weekends?

2. **Mid-afternoon dip**: There's a small consumption dip around 2-3 PM. Could be lunch breaks or solar effects (not enough data to tell).

3. **Winter vs Summer peaks**: Both seasons have high consumption, but for different reasons (heating vs cooling). The pattern shapes are different.

4. **Lagged temperature effect**: Temperature today affects tomorrow's consumption too, not just today's. Buildings have thermal mass.

## Tradeoffs Made

1. **Simplicity vs Accuracy**: I chose simpler models that are easier to understand and debug, even if slightly less accurate.

2. **Speed vs Thoroughness**: I did quick iterations rather than exhaustive hyperparameter tuning.

3. **Synthetic vs Real Data**: Using synthetic data let me control variables and debug faster, but limits real-world applicability.

## Model Limitations

1. **No uncertainty quantification**: My forecasts are point estimates without confidence intervals
2. **Single output**: The model predicts one value, not a distribution
3. **No multistep forecasting**: Predictions beyond 7 days become unreliable
4. **Fixed seasonality**: Assumes patterns repeat exactly every 24 hours
5. **No external data**: Only uses past consumption, no weather forecasts or calendar events

## Data Quality Notes

### What I Checked
- Missing values: None found
- Duplicates: None found
- Negative values: None found
- Outliers: Present but legitimate (high consumption during extreme weather)
- Time gaps: None (continuous hourly data)

### What I Should Have Checked
- Measurement precision (all values have 2 decimal places - is this realistic?)
- Building type consistency (the data has multiple building types mixed)
- Occupancy accuracy (how was this measured?)

## Future Improvements

### Technical
1. Use proper deep learning framework (TensorFlow/PyTorch) for LSTM
2. Add confidence intervals to predictions
3. Implement cross-validation for time series (rolling window)
4. Try Prophet or other forecasting libraries
5. Add external weather data

### Analysis
1. Investigate the Monday effect more deeply
2. Build separate models for different building types
3. Analyze prediction errors by season
4. Compare against naive baseline more systematically

### Code Quality
1. Add unit tests
3. Use logging instead of print statements
4. Add docstrings to all functions
5. Create a config file for parameters

## Files in This Project

```
├── energy_data.csv        # Dataset (17,544 rows)
├── app.py                 # Flask web app
├── models.py              # Forecasting models
├── utils.py               # Data loading functions
├── database.py            # SQLite for storing results
├── health_score.py        # Custom scoring metric
├── cost_optimizer.py      # Cost calculations
├── waste_detector.py      # Anomaly detection
├── pattern_analyzer.py    # Pattern analysis
├── insights_engine.py     # Text summary generation
├── index.html             # Dashboard
├── style.css              # Styling
├── main.js                # Frontend code
└── requirements.txt       # Dependencies
```

## How to Run

```bash
# Install dependencies
pip install flask pandas numpy scipy scikit-learn

# Run the app
python app.py

# Or run analysis directly
python -c "
from utils import preprocess_data
from models import HybridModel
df = preprocess_data('energy_data.csv')
model = HybridModel()
model.fit(df['consumption'].values)
predictions = model.predict(7)
print('7-day forecast:', predictions)
"
```

## References I Found Helpful

- Hyndman & Athanasopoulos, "Forecasting: Principles and Practice" (online book)
- Sklearn documentation on time series
- Various Kaggle notebooks on energy forecasting

---

This was my first serious forecasting project. I'm aware it has limitations, but I learned a lot about time series, model evaluation, and the challenges of real-world data. If you have feedback, I'd appreciate hearing it.

*Created as a portfolio project for data science applications.*
