from imblearn.over_sampling import SMOTE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, roc_auc_score, f1_score, ConfusionMatrixDisplay, precision_recall_curve)
import xgboost as xgb


FEATURES_CSV = "synthetic_all.csv"
MODEL_OUTPUT = "learner_engagement_model_1.json"

FEATURE_COLUMNS = [
    "ear_mean",
    "ear_std",
    "blink_rate",
    "gaze_vel_x_mean",
    "gaze_vel_x_std",
    "gaze_vel_y_mean",
    "gaze_vel_y_std",
    "gaze_acc_x_mean",
    "gaze_acc_x_std",
    "gaze_acc_y_mean",
    "gaze_acc_y_std",
    "head_pitch_mean",
    "head_pitch_std",
    "head_yaw_mean",
    "head_yaw_std",
    "head_roll_mean",
    "head_roll_std",
    "head_pitch_vel_mean",
    "head_pitch_vel_std",
    "head_yaw_vel_mean",
    "head_yaw_vel_std",
    "head_roll_vel_mean",
    "head_roll_vel_std",
    "head_loc_x_vel_mean",
    "head_loc_x_vel_std",
    "head_loc_y_vel_mean",
    "head_loc_y_vel_std",
    "head_loc_z_vel_mean",
    "head_loc_z_vel_std",
    "posture_score",
    "emo_neutral",
    "emo_happiness",
    "emo_sadness",
    "emo_suprise",
    "emo_fear",
    "emo_disgust",
    "emo_anger",
    "emo_contempt",
    "rule_engagement_score"
]

## Load the data
print("Reading features csv...")
df = pd.read_csv(FEATURES_CSV)
print(f"Shape: {df.shape}")

LABEL_COLUMN = "binary_label_ew2"
print(f"\nUsing label column: {LABEL_COLUMN}")
print(f"Label distribution:\n{df[LABEL_COLUMN].value_counts().sort_index()}\n")

train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "val"].copy()
test_df = df[df["split"] == "test"].copy()

print(f"Train: {len(train_df):,} | Val: {len(val_df)} | Test: {len(test_df):,}")

## Validate feature columns
available = [f for f in FEATURE_COLUMNS if f in df.columns]
missing = set(FEATURE_COLUMNS) - set(available)

if missing:
    print(f"\nWARNING - Missing columns (skipped): {missing}")

print(f"\nFeatures used: {len(available)}")

x_train = train_df[available].fillna(0).values
y_train = train_df[LABEL_COLUMN].values

x_val = val_df[available].fillna(0).values
y_val = val_df[LABEL_COLUMN].values

x_test = test_df[available].fillna(0).values
y_test = test_df[LABEL_COLUMN].values

## Class Imbalance
negative = (y_train == 0).sum()    # disengaged
positive = (y_train == 1).sum()    # engaged

print(f"\nClass counts (train): Disengaged = {negative} | Engaged = {positive}")
print(f"Imbalance ratio: {positive / negative:.1f}:1\n")

## SMOTE oversampling on training split only
print("Applying SMOTE on training split...")
k = min(5, negative - 1)
smote = SMOTE(random_state=42, k_neighbors=k)
x_resampled, y_resampled = smote.fit_resample(x_train, y_train)

negative_r = (y_resampled == 0).sum()
positive_r = (y_resampled == 1).sum()

print(f"After SMOTE - Disengaged: {negative_r:,} | Engaged: {positive_r:,}")

scale_pos_weight = 1.0
print(f"scale_pos_weight = {scale_pos_weight} (SMOTE already balanced classes)\n")

## Train XGBoost
print("Training XGBoost Classifier...")

model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    gamma=1,
    scale_pos_weight=scale_pos_weight,
    eval_metric=["logloss", "auc"],
    early_stopping_rounds=50,
    random_state=42,
    verbosity=0
)

model.fit(
    x_resampled, y_resampled,
    eval_set=[(x_val, y_val)],
    verbose=False
)

print(f"Best Iteration: {model.best_iteration} / {model.n_estimators} trees")
print(f"Training complete\n")

## Evaluate on test set
y_pred_prob = model.predict_proba(x_test)[:, 1]

## Threshold sweep - optimizing for disengaged (class 0)
f1_disengaged = list()
threshold_range = np.arange(0.1, 0.9, 0.01)

for t in threshold_range:
    preds = (y_pred_prob >= t).astype(int)
    f1 = f1_score(y_test, preds, pos_label=0, zero_division=0)
    f1_disengaged.append(f1)


best_threshold_disengaged = threshold_range[np.argmax(f1_disengaged)]
print(f"Optimal threshold for 'Disengaged' F1: {best_threshold_disengaged:.3f}")

## Threshold sweep - optimizing for overall F1
precisions, recalls, thresholds_pr = precision_recall_curve(y_test, y_pred_prob)
f1_scores_pr = 2 * precisions * recalls / (precisions + recalls + 1e-9)
best_idx = np.argmax(f1_scores_pr)
best_threshold_overall = thresholds_pr[best_idx] if best_idx < len(thresholds_pr) else 0.5
print(f"Optimal threshold for overall F1: {best_threshold_overall:.3f}")

best_threshold = best_threshold_disengaged
print(f"Saving threshold: {best_threshold:.3f} (disengaged - optimized)\n")

y_pred_default = (y_pred_prob >= 0.5).astype(int)
y_pred_optimized = (y_pred_prob >= best_threshold).astype(int)

roc_auc = roc_auc_score(y_test, y_pred_prob)
accuracy = accuracy_score(y_test, y_pred_optimized)
f1_opt = f1_score(y_test, y_pred_optimized, zero_division=0)

print("-" * 60)
print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"ROC - AUC: {roc_auc:.4f}")
print(f"F1 Score: {f1_opt:.4f}")
print("-" * 60)
print()

print("--- Classification Report (default threshold is 0.5) ---")
print(classification_report(y_test, y_pred_default, target_names=["Disengaged", "Engaged"]))

print(f"--- Classification Report (optimized threshold {best_threshold:.3f}) ---")
print(classification_report(y_test, y_pred_optimized, target_names=["Disengaged", "Engaged"]))

## Confusion Matrix
matrix = confusion_matrix(y_test, y_pred_optimized)
display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=["Disengaged", "Engaged"])
display.plot()

plt.title(f"Confusion Matrix - XGBoost Engagement Classifier\n(threshold = {best_threshold:.3f})")
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
print("Saved confusion_matrix.png")

## Save model and threshold
model.save_model(MODEL_OUTPUT)

threshold_file = "engagement_threshold.txt"
with open(threshold_file, "w") as f:
    f.write(str(round(best_threshold, 4)))

print(f"\nModel - {MODEL_OUTPUT}")
print(f"Threshold - {threshold_file} (value: {best_threshold:.4f})")
print(f"\nFeature columns used ({len(available)} total):")
for i, feature in enumerate(available):
    print(f"{i:2d}. {feature}")


## Feature Importance plot
importance = model.feature_importances_
feature_imp = pd.Series(importance, index=available).sort_values(ascending=True)

plt.figure(figsize=(10, 8))
colours = ["#e74c3c" if v > feature_imp.median() else "#3498db" for v in feature_imp.values]
feature_imp.plot(kind="barh", color=colours)

plt.title(
    "XGBoost Feature Importance - Learner Engagement\n"
    "(red = above median importance)",
    fontsize=13
)

plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
print("Saved feature_importance.png")