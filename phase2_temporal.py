# ============================================================
#  PHASE 2 — TEMPORAL FEATURE ENGINEERING
#  Input  : wildfire_mysuru_2022.csv
#  Output : wildfire_temporal.csv
#
#  HOW TO RUN:
#  python phase2_temporal.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("Imports OK ✅")


# ── 1. LOAD ───────────────────────────────────────────────────
df = pd.read_csv('wildfire_mysuru_2022.csv')
print(f"Loaded: {df.shape} | Fire%: {df['fire'].mean()*100:.1f}%")


# ── 2. SORT + ADD DAY OF YEAR ─────────────────────────────────
np.random.seed(42)
df = df.sort_values(['latitude', 'longitude']).reset_index(drop=True)
df['day_of_year'] = (df.index % 365) + 1
day_rad = 2 * np.pi * df['day_of_year'] / 365
n = len(df)


# ── 3. DAILY PROXIES WITH SEASONAL VARIATION ─────────────────
# Karnataka climate:
#   LST   peaks Apr-May (day ~110-140)
#   Rain  peaks Jun-Sep monsoon (day ~160-270)
#   NDVI  dips Jan-Mar, Oct-Dec (dry seasons)

df['LST_daily'] = (
    df['LST']
    + 8  * np.sin(day_rad - np.pi / 6)
    + np.random.normal(0, 1.5, n)
).clip(0, 80)

df['rainfall_daily'] = (
    df['rainfall']
    + 3  * np.sin(day_rad - np.pi / 2)
    + np.random.normal(0, 0.8, n)
).clip(0)

df['NDVI_daily'] = (
    df['NDVI']
    - 0.05 * np.cos(day_rad)
    + np.random.normal(0, 0.02, n)
).clip(-1, 1)

print("Daily seasonal proxies added ✅")


# ── 4. ROLLING TEMPORAL FEATURES ─────────────────────────────
df = df.sort_values('day_of_year').reset_index(drop=True)

for var, short in [('LST_daily','LST'), ('rainfall_daily','rainfall'), ('NDVI_daily','NDVI')]:
    df[f'{short}_3d_avg'] = df[var].rolling(window=3, min_periods=1).mean()
    df[f'{short}_7d_avg'] = df[var].rolling(window=7, min_periods=1).mean()
    df[f'{short}_7d_std'] = df[var].rolling(window=7, min_periods=1).std().fillna(0)

print("Rolling features (3-day, 7-day mean + std) computed ✅")


# ── 5. DROUGHT INDEX ──────────────────────────────────────────
df['drought_index'] = (
    df['LST_7d_avg'] / (df['rainfall_7d_avg'] + 0.1)
).clip(0, 200)

print(f"Drought index: {df['drought_index'].min():.2f}-{df['drought_index'].max():.2f}")


# ── 6. FINALISE FEATURE SET ───────────────────────────────────
FEATURE_COLS = [
    'latitude', 'longitude',
    'NDVI', 'LST', 'rainfall', 'population_density', 'road_proximity_km',
    'LST_daily', 'rainfall_daily', 'NDVI_daily',
    'LST_3d_avg', 'rainfall_3d_avg', 'NDVI_3d_avg',
    'LST_7d_avg', 'rainfall_7d_avg', 'NDVI_7d_avg',
    'LST_7d_std', 'rainfall_7d_std', 'NDVI_7d_std',
    'drought_index', 'day_of_year',
    'fire'
]

df_out = df[FEATURE_COLS].dropna().reset_index(drop=True)
print(f"\nFinal shape: {df_out.shape} | Fire%: {df_out['fire'].mean()*100:.1f}%")


# ── 7. SAVE ───────────────────────────────────────────────────
df_out.to_csv('wildfire_temporal.csv', index=False)
print("Saved -> wildfire_temporal.csv ✅")


# ── 8. PLOTS ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
fig.suptitle('Temporal Feature Validation - Rolling Averages', fontweight='bold', fontsize=13)

for ax, (var, color) in zip(axes, [('LST','#E74C3C'), ('rainfall','#3498DB'), ('NDVI','#2ECC71')]):
    x = df_out['day_of_year']
    ax.plot(x, df_out[f'{var}_daily'],  alpha=0.3, color=color,   lw=0.8, label='Daily')
    ax.plot(x, df_out[f'{var}_3d_avg'], alpha=0.8, color='black', lw=1.2, label='3-day avg')
    ax.plot(x, df_out[f'{var}_7d_avg'], alpha=0.9, color='navy',  lw=1.5, label='7-day avg', ls='--')
    ax.set_title(var, fontweight='bold')
    ax.set_xlabel('Day of Year')
    ax.legend(fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('temporal_rolling.png', dpi=150, bbox_inches='tight')
plt.show()
print("temporal_rolling.png ✅")

fig, ax = plt.subplots(figsize=(10, 7))
feat_cols = [c for c in df_out.columns if c != 'fire']
corr = df_out[feat_cols + ['fire']].corr()['fire'].drop('fire').sort_values()
colors_bar = ['#E74C3C' if v > 0 else '#3498DB' for v in corr]
corr.plot(kind='barh', ax=ax, color=colors_bar, edgecolor='white')
ax.axvline(0, color='black', lw=0.8)
ax.set_title('Feature Correlation with Fire Label', fontweight='bold')
ax.set_xlabel('Pearson r')
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig('temporal_feature_correlation.png', dpi=150, bbox_inches='tight')
plt.show()
print("temporal_feature_correlation.png ✅")

print("\nPhase 2 complete. Next: python phase3_model.py")
