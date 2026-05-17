# ============================================================
#  PHASE 3 — ML MODELS + SHAP EXPLAINABILITY
#  Models : Random Forest, XGBoost
#  Input  : wildfire_temporal.csv
#  Output : metrics, plots, saved models
#
#  HOW TO RUN:
#  python phase3_model.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection  import train_test_split, cross_val_score
from sklearn.ensemble         import RandomForestClassifier
from sklearn.metrics          import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score, f1_score
)
from imblearn.over_sampling   import SMOTE
from xgboost                  import XGBClassifier

print("Imports OK ✅")


# ── 1. LOAD ───────────────────────────────────────────────────
df = pd.read_csv('wildfire_temporal.csv')
print(f"Dataset: {df.shape} | Fire%: {df['fire'].mean()*100:.1f}%")


# ── 2. FEATURES ───────────────────────────────────────────────
DROP = ['latitude', 'longitude', 'LST_daily', 'rainfall_daily', 'NDVI_daily']
X = df.drop(columns=DROP + ['fire'])
y = df['fire']
FEATURE_NAMES = X.columns.tolist()
print(f"Features ({len(FEATURE_NAMES)}): {FEATURE_NAMES}")


# ── 3. SPLIT ──────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape} | Test: {X_test.shape}")


# ── 4. SMOTE (handle class imbalance) ─────────────────────────
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
print(f"After SMOTE: {X_train_bal.shape} | Fire%: {y_train_bal.mean()*100:.1f}%")


# ── 5. TRAIN MODELS ───────────────────────────────────────────
print("\n[1/2] Training Random Forest...")
rf = RandomForestClassifier(
    n_estimators=300, max_depth=12,
    min_samples_split=5, min_samples_leaf=2,
    max_features='sqrt', class_weight='balanced',
    random_state=42, n_jobs=-1
)
rf.fit(X_train_bal, y_train_bal)
print("  Random Forest done ✅")

print("\n[2/2] Training XGBoost...")
scale_pos = (y_train_bal == 0).sum() / (y_train_bal == 1).sum()
xgb = XGBClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=scale_pos,
    eval_metric='logloss', random_state=42, n_jobs=-1
)
xgb.fit(X_train_bal, y_train_bal,
        eval_set=[(X_test, y_test)], verbose=False)
print("  XGBoost done ✅")


# ── 6. EVALUATE ───────────────────────────────────────────────
def evaluate(model, name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)
    ap     = average_precision_score(y_test, y_prob)
    f1     = f1_score(y_test, y_pred)
    cv     = cross_val_score(model, X_train_bal, y_train_bal, cv=5, scoring='roc_auc', n_jobs=-1)

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  AUC-ROC    : {auc:.4f}")
    print(f"  AUC-PR     : {ap:.4f}")
    print(f"  F1 Score   : {f1:.4f}")
    print(f"  5-Fold AUC : {cv.mean():.4f} +/- {cv.std():.4f}")
    print(classification_report(y_test, y_pred, target_names=['No Fire','Fire']))
    print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

    return dict(name=name, model=model, y_pred=y_pred, y_prob=y_prob,
                auc=auc, ap=ap, f1=f1, cv_mean=cv.mean(), cv_std=cv.std())

r_rf  = evaluate(rf,  'Random Forest')
r_xgb = evaluate(xgb, 'XGBoost')


# ── 7. COMPARISON PLOTS ───────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Model Comparison — Wildfire Risk Prediction', fontsize=14, fontweight='bold')

# ROC
ax = axes[0]
for r, c in [(r_rf,'#3498DB'), (r_xgb,'#E74C3C')]:
    fpr, tpr, _ = roc_curve(y_test, r['y_prob'])
    ax.plot(fpr, tpr, color=c, lw=2, label=f"{r['name']} (AUC={r['auc']:.3f})")
ax.plot([0,1],[0,1],'k--',lw=0.8)
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve', fontweight='bold'); ax.legend()
ax.spines[['top','right']].set_visible(False)

# PR curve
ax = axes[1]
for r, c in [(r_rf,'#3498DB'), (r_xgb,'#E74C3C')]:
    prec, rec, _ = precision_recall_curve(y_test, r['y_prob'])
    ax.plot(rec, prec, color=c, lw=2, label=f"{r['name']} (AP={r['ap']:.3f})")
ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
ax.set_title('Precision-Recall Curve', fontweight='bold'); ax.legend()
ax.spines[['top','right']].set_visible(False)

# Metric bars
ax = axes[2]
metrics = ['AUC-ROC','AUC-PR','F1']
rf_vals  = [r_rf['auc'],  r_rf['ap'],  r_rf['f1']]
xgb_vals = [r_xgb['auc'], r_xgb['ap'], r_xgb['f1']]
x = np.arange(3)
b1 = ax.bar(x-0.2, rf_vals,  0.35, label='Random Forest', color='#3498DB', alpha=0.9)
b2 = ax.bar(x+0.2, xgb_vals, 0.35, label='XGBoost',       color='#E74C3C', alpha=0.9)
for bar in list(b1)+list(b2):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
            f'{bar.get_height():.3f}', ha='center', fontsize=8, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(metrics)
ax.set_ylim(0,1.12); ax.set_title('Metric Comparison', fontweight='bold'); ax.legend()
ax.spines[['top','right']].set_visible(False)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("model_comparison.png ✅")


# ── 8. RF FEATURE IMPORTANCE ─────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 6))
imp = pd.Series(rf.feature_importances_, index=FEATURE_NAMES).sort_values()
colors_imp = ['#E74C3C' if v > imp.median() else '#3498DB' for v in imp]
imp.plot(kind='barh', ax=ax, color=colors_imp, edgecolor='white')
ax.set_title('Random Forest Feature Importances', fontweight='bold')
ax.set_xlabel('Gini Importance')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig('rf_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("rf_feature_importance.png ✅")


# ── 9. SHAP ───────────────────────────────────────────────────
print("\nComputing SHAP values (XGBoost)...")
explainer  = shap.TreeExplainer(xgb)
shap_vals  = explainer.shap_values(X_test)

# Summary beeswarm
plt.figure(figsize=(10, 7))
shap.summary_plot(shap_vals, X_test, feature_names=FEATURE_NAMES,
                  plot_type='dot', show=False, max_display=15)
plt.title('SHAP Summary — XGBoost', fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig('shap_summary.png', dpi=150, bbox_inches='tight')
plt.show()
print("shap_summary.png ✅")

# Bar chart
plt.figure(figsize=(9, 6))
shap.summary_plot(shap_vals, X_test, feature_names=FEATURE_NAMES,
                  plot_type='bar', show=False, max_display=15)
plt.title('SHAP Global Feature Importance — XGBoost', fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig('shap_bar.png', dpi=150, bbox_inches='tight')
plt.show()
print("shap_bar.png ✅")

# Dependence plots — top 3 features
top3 = [FEATURE_NAMES[i] for i in np.argsort(np.abs(shap_vals).mean(0))[::-1][:3]]
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('SHAP Dependence Plots — Top 3 Features', fontweight='bold', fontsize=13)
for ax, feat in zip(axes, top3):
    shap.dependence_plot(feat, shap_vals, X_test,
                         feature_names=FEATURE_NAMES, ax=ax, show=False, alpha=0.6)
    ax.set_title(feat, fontweight='bold')
    ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig('shap_dependence.png', dpi=150, bbox_inches='tight')
plt.show()
print("shap_dependence.png ✅")

# Force plot for one fire sample
fire_idx = np.where(y_test.values == 1)[0]
if len(fire_idx) > 0:
    shap.force_plot(
        explainer.expected_value, shap_vals[fire_idx[0]],
        X_test.iloc[fire_idx[0]], feature_names=FEATURE_NAMES,
        matplotlib=True, show=False
    )
    plt.title('SHAP Force Plot — Single High-Risk Prediction', fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('shap_forceplot.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("shap_forceplot.png ✅")


# ── 10. SUMMARY ──────────────────────────────────────────────
joblib.dump(rf,  'rf_wildfire_model.joblib')
joblib.dump(xgb, 'xgb_wildfire_model.joblib')

print("\n" + "="*55)
print("  FINAL RESULTS")
print("="*55)
for r in [r_rf, r_xgb]:
    print(f"  {r['name']:20s} AUC={r['auc']:.4f}  F1={r['f1']:.4f}  CV={r['cv_mean']:.4f}+/-{r['cv_std']:.4f}")
print("="*55)
print(f"Top SHAP features: {', '.join(top3)}")
print("\nModels saved: rf_wildfire_model.joblib, xgb_wildfire_model.joblib")
print("Phase 3 complete. All 4 objectives done.")
