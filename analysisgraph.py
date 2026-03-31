import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os

# 1.folder location
DATA_DIR = "d:/NTU/Fyp/data/Event"
excel_file = os.path.join(DATA_DIR, "Final_Events_Eunos.xlsx")
OUTPUT_FOLDER = "d:/NTU/Fyp/data/Event/Eunos_Analysis_Graphs"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# 2. read csv
df_events = pd.read_excel(excel_file, sheet_name="Independent_Events")
df_stats = pd.read_excel(excel_file, sheet_name="Daily_Global_Stats")
print("✅ Read successfully")
# ==========================================
# 3. pre analysis
# ==========================================
# change to hours
df_stats['Hour'] = df_stats['Time_Min'] / 60.0
df_stats['Date_Obj'] = pd.to_datetime(df_stats['Date'].astype(str), format='%Y%m%d')
# dt.dayofweek returns 0-6 (Mon-Sun); >= 5 is weekend
df_stats['Day_Type'] = df_stats['Date_Obj'].dt.dayofweek.apply(lambda x: 'Weekend' if x >= 5 else 'Weekday')

# style
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

# ==========================================
# Graph 1: Peak Hour 
# ==========================================
# # Average by Hour + Day_Type, then apply rolling window smoothing
df_smooth = (
    df_stats
    .groupby(['Day_Type', 'Hour'])['Congestion_Ratio']
    .mean()
    .reset_index()
)

# Rolling window=6 corresponds to 30-min smoothing (6 x 5-min intervals)
for day_type in df_smooth['Day_Type'].unique():
    mask = df_smooth['Day_Type'] == day_type
    df_smooth.loc[mask, 'Smoothed'] = (
        df_smooth.loc[mask, 'Congestion_Ratio']
        .rolling(window=6, center=True, min_periods=1)
        .mean()
    )

plt.figure(figsize=(10, 5))

colors = {'Weekday': '#1565C0', 'Weekend': '#E65100'}
for day_type, color in colors.items():
    subset = df_smooth[df_smooth['Day_Type'] == day_type]
    plt.plot(subset['Hour'], subset['Smoothed'],
             label=day_type, color=color, linewidth=2)

plt.title("Diurnal Congestion Profile (Bedok, 30-min Rolling Average)", fontweight='bold') #Change Region Name
plt.xlabel("Time of Day (Hour)")
plt.ylabel("Congestion Ratio")
plt.xticks(np.arange(0, 25, 2))
plt.xlim(0, 24)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "Graph1_Peak_Hour_Deviation.png"), dpi=300)
plt.close()

# ==========================================
# Graph 2: Heatmap
# ==========================================
# Round Hour to integer for clean heatmap axes
# This gives exactly 24 columns on the x-axis
df_stats['Hour_Int'] = df_stats['Hour'].astype(int)  # 8.083 → 8

pivot_heat = df_stats.pivot_table(
    index='Date',
    columns='Hour_Int',         
    values='Congestion_Ratio',
    aggfunc='mean'               
)

plt.figure(figsize=(14, 6))
sns.heatmap(pivot_heat, cmap="rocket_r",
            cbar_kws={'label': 'Congestion Ratio'},
            xticklabels=True)   # 24 hours

plt.title("Temporal Intensity Heatmap: Identifying Anomalous Days", fontweight='bold')
plt.xlabel("Hour of Day")
plt.ylabel("Date")

# x axis is 0:00, 2:00, 4:00... 
plt.xticks(
    ticks=[i + 0.5 for i in range(0, 24, 2)],   # 2 hours gap
    labels=[f"{h:02d}:00" for h in range(0, 24, 2)],
    rotation=0
)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "Graph2_Temporal_Heatmap.png"), dpi=300)
plt.close()

# ==========================================
# Graph 3: Congestion Duration (Boxplot + Stripplot)
# ==========================================
plt.figure(figsize=(12, 6))

# Truncate at 75th percentile for clearer visualisation of the main distribution
subset = df_events[df_events['Duration'] < df_events['Duration'].quantile(0.75)]

# Base layer: boxplot for distribution statistics
sns.boxplot(
    data=subset,
    x='Congestion_Type',
    y='Duration',
    hue='Day_Type',
    palette={'Weekday': '#1565C0', 'Weekend': '#E65100'},
    width=0.5,
    flierprops=dict(marker='', alpha=0) 
)

# Overlay: stripplot showing actual data points
sns.stripplot(
    data=subset,
    x='Congestion_Type',
    y='Duration',
    hue='Day_Type',
    palette={'Weekday': '#1565C0', 'Weekend': '#E65100'},
    dodge=True,
    alpha=0.25,
    size=3,
    legend=False   
)

plt.title("Distribution of Congestion Duration by Type", fontweight='bold')
plt.xlabel("Congestion Type")
plt.ylabel("Duration (Minutes)")
plt.ylim(0, None)
plt.legend(title='Day Type')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "Graph3_Duration_Violin.png"), dpi=300)
plt.close()

# ==========================================
# Graph 4: Spatial Hotspot map (2D KDE Hotspot Map)
# ==========================================
plt.figure(figsize=(8, 8))
bottlenecks = df_events[df_events['Congestion_Type'] == 'Recurrent Bottleneck']
sns.kdeplot(data=bottlenecks, x='Centroid_X', y='Centroid_Y', cmap="Reds", fill=True, thresh=0.05)
sns.scatterplot(data=bottlenecks, x='Centroid_X', y='Centroid_Y', color="black", s=10, alpha=0.5)
plt.title("Spatial Hotspot Density of Recurrent Bottlenecks", fontweight='bold')
plt.xlabel("Map X Coordinate")
plt.ylabel("Map Y Coordinate")
plt.gca().invert_yaxis() 
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "Graph4_Spatial_Hotspot.png"), dpi=300)
plt.close()

print(f"✅ All analysis figures saved to  {OUTPUT_FOLDER}")