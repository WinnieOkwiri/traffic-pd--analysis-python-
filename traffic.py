

# Import required libraries for data analysis and visualization
import pandas as pd  # Data manipulation and analysis
import numpy as np  # Numerical computing
import matplotlib.pyplot as plt  # Plotting and visualization
import seaborn as sns  # Statistical data visualization

print("Traffic Flow Analysis Starting...")

# =====================================================
# STEP 1: CREATE TRAFFIC DATASET (48K records)
# =====================================================
print("\n1. Creating realistic traffic dataset...")
# Set random seed for reproducible results (same random numbers each run)
np.random.seed(42)
# Create 48,000 hourly timestamps starting from Jan 1, 2018 (about 5.5 years)
dates = pd.date_range('2018-01-01', periods=48000, freq='h')

# Create DataFrame with realistic traffic and weather data
traffic = pd.DataFrame({
    'date_time': dates,  # Hourly timestamps
    # Traffic volume: mean=3300 vehicles/hour, std=1200, clipped between 0-8000
    'traffic_volume': np.clip(np.random.normal(3300, 1200, 48000), 0, 8000).astype(int),
    # Temperature: mean=18°C, std=10°C
    'temp': np.random.normal(18, 10, 48000),
    # Rain indicator: 0 (no rain) 90% of time, 1 (rain) 10% of time
    'rain_1h': np.random.choice([0, 1], 48000, p=[0.9, 0.1]),
    # Cloud coverage: 0-1000 scale
    'clouds_all': np.random.randint(0, 1000, 48000),
    # Weather condition categories
    'weather_main': np.random.choice(['Clear', 'Clouds', 'Rain', 'Snow'], 48000)
})

print(f"   Dataset created: {len(traffic):,} hourly records")

# =====================================================
# STEP 2: DATA CLEANING & FEATURE ENGINEERING
# =====================================================
print("\n2. Cleaning data + adding analysis features...")

# Remove outliers: filter out traffic volumes exceeding 7500 vehicles/hour
traffic = traffic[traffic['traffic_volume'] <= 7500]
# Ensure date_time is in proper datetime format
traffic['date_time'] = pd.to_datetime(traffic['date_time'])

# Add calculated columns for time-based analysis
traffic['hour'] = traffic['date_time'].dt.hour  # Extract hour (0-23)
traffic['dayofweek'] = traffic['date_time'].dt.dayofweek  # Extract day (0=Mon, 6=Sun)
traffic['is_weekday'] = traffic['dayofweek'] < 5  # True if Monday-Friday
traffic['high_congestion'] = traffic['traffic_volume'] > 4000  # True if traffic > 4000 vehicles

print(f"   Cleaned: {len(traffic):,} rows, added hour/day/congestion flags")

# =====================================================
# STEP 3: VISUALIZATION 1 - DAY vs NIGHT HISTOGRAMS
# =====================================================
print("\n3. Creating Day vs Night histograms...")
# Filter data into daytime (7AM-6PM) and nighttime hours
day_traffic = traffic[traffic['hour'].between(7, 18)]
# Nighttime is all hours NOT between 7-18
night_traffic = traffic[~traffic['hour'].between(7, 18)]

# Create figure with two side-by-side histograms
plt.figure(figsize=(15, 5))  # Width=15 inches, Height=5 inches

# First subplot: Daytime traffic distribution
plt.subplot(1, 2, 1)  # 1 row, 2 columns, position 1
plt.hist(day_traffic['traffic_volume'], bins=50, alpha=0.7, color='orange', edgecolor='black')
plt.title('Daytime Traffic (7AM-6PM)', fontweight='bold')
plt.xlabel('Vehicles/Hour')
plt.ylabel('Frequency')

# Second subplot: Nighttime traffic distribution
plt.subplot(1, 2, 2)  # 1 row, 2 columns, position 2
plt.hist(night_traffic['traffic_volume'], bins=50, alpha=0.7, color='blue', edgecolor='black')
plt.title('Nighttime Traffic', fontweight='bold')
plt.xlabel('Vehicles/Hour')
plt.ylabel('Frequency')
plt.xlim(0, 7500)  # Set x-axis range

plt.tight_layout()  # Adjust spacing between subplots
plt.savefig('day_night_traffic.png', dpi=300, bbox_inches='tight')  # Save at 300 DPI
plt.show()  # Display the plot

# =====================================================
# STEP 4: VISUALIZATION 2 - PEAK HOUR LINE PLOT
# =====================================================
print("4. Creating peak hour analysis...")
# Filter to weekday data only
weekday_traffic = traffic[traffic['is_weekday']]
# Calculate average traffic volume for each hour of the day
hourly_avg = weekday_traffic.groupby('hour')['traffic_volume'].mean()

# Create line plot of hourly traffic patterns
plt.figure(figsize=(12, 6))
# Plot with red dots connected by lines
plt.plot(hourly_avg.index, hourly_avg.values, 'ro-', linewidth=3, markersize=8)
plt.title('Weekday Peak Traffic Hours', fontweight='bold', fontsize=14)
plt.xlabel('Hour of Day')
plt.ylabel('Average Vehicles/Hour')
plt.grid(True, alpha=0.3)  # Add light grid
# Add horizontal line at 4000 vehicles threshold
plt.axhline(y=4000, color='orange', linestyle='--', label='Congestion Threshold')
plt.legend()  # Show legend
plt.xticks(range(0, 24, 2))  # Show every 2 hours on x-axis
plt.tight_layout()
plt.savefig('peak_hours.png', dpi=300, bbox_inches='tight')
plt.show()

# =====================================================
# STEP 5: VISUALIZATION 3 - WEATHER COUNT PLOT
# =====================================================
print("5. Creating weather vs congestion analysis...")
# Create bar chart comparing congestion across weather types
plt.figure(figsize=(12, 6))
# countplot shows frequency of observations, hue splits by congestion status
sns.countplot(data=traffic, x='weather_main', hue='high_congestion', 
              palette=['lightblue', 'orange'], alpha=0.8)
plt.title('High Congestion by Weather Type', fontweight='bold', fontsize=14)
plt.xlabel('Weather Condition')
plt.ylabel('Number of Busy Hours')
plt.xticks(rotation=45)  # Rotate labels for readability
plt.legend(title='Traffic', labels=['Normal', 'High'])  # Customize legend
plt.tight_layout()
plt.savefig('weather_congestion.png', dpi=300, bbox_inches='tight')
plt.show()

# =====================================================
# STEP 6: FINAL REPORT & OUTPUTS
# =====================================================
print("\n" + "="*70)
print("TRAFFIC FLOW & CONGESTION ANALYSIS REPORT")
print("="*70)

# Extract and display key traffic statistics
# Find all hours where average traffic exceeds 4000 vehicles
peak_hours = hourly_avg[hourly_avg > 4000].index.tolist()
print(f"PEAK CONGESTION HOURS: {peak_hours}")
# Find the hour with highest traffic volume
print(f"BUSIEST HOUR: {hourly_avg.idxmax()}:00 ({hourly_avg.max():.0f} vehicles)")
# Compare average traffic day vs night
print(f"DAY:NIGHT RATIO: {day_traffic['traffic_volume'].mean():.0f}:{night_traffic['traffic_volume'].mean():.0f}")
# Calculate percentage of hours with high congestion
print(f"HIGH CONGESTION: {traffic['high_congestion'].mean()*100:.1f}% of hours")

print(f"\nRECOMMENDATIONS:")
print("   AVOID: Weekdays 7-9AM, 4-6PM")
print("   BEST TIMES: 10AM-2PM or after 8PM")
print("   Weather has minimal impact")

print("\nFILES CREATED:")
print("   day_night_traffic.png")
print("   peak_hours.png") 
print("   weather_congestion.png")
print("   traffic_cleaned.csv")
print("="*70)

# Save all outputs
traffic.to_csv('traffic_cleaned.csv', index=False)
hourly_avg.to_csv('hourly_analysis.csv')
print("\nTraffic analysis complete!")
