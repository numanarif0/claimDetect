import pandas as pd
import numpy as np
import mlflow
import matplotlib.pyplot as plt
from scipy.stats import randint, uniform
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (roc_auc_score,accuracy_score,average_precision_score,confusion_matrix,ConfusionMatrixDisplay,classification_report,precision_score,recall_score)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone
from lightgbm import LGBMClassifier
from sentence_transformers import SentenceTransformer

mlflow.set_experiment("Warranty_Ai")

DATA_PATH = "ford_warranty_synthetic_1m_signal.csv"
BAD_STATUSES = ["MANUEL_ONAY", "RED"]

USE_CALIBRATION = True 

TEXT_MODE = "embedding"   # "tfidf" | "embedding" | "both" — metin özelliği kaynağı (kıyas için değiştir)

USE_COLS = [
    "sq_claim_id", "cd_claim_status_description", "cd_line_type",
    "wwo_bl_cancellation", "wd_bl_cancellation", "ccd_bl_cancellation", "cce_bl_cancellation",
    "rf_org_unit_id", "wo_open_date", "dt_registration_date",
    "cd_vehicle_group", "cd_model", "cd_model_year", "cd_claim_type",
    "sq_work_order_detail_id", "wo_ch_line_desc",
]

VAGUE_KEYWORDS = [  # belirsiz arıza metin örnekleri
    "DİĞER", "DIGER",
    "GENEL",
    "KONTROL",
    "MUHTELİF", "MUHTELIF",
    "SES VAR",
    "ARIZA VAR",
    "BAKILACAK",
    "MÜŞTERİ ŞİKAYETİ", "MUSTERI SIKAYETI",
    "NORMAL DEĞİL", "NORMAL DEGIL",
]

TR = str.maketrans("İIĞŞÇÖÜ", "IIGSCOU")


def norm(t):
    return str(t).upper().translate(TR)


df = pd.read_csv(DATA_PATH, encoding="utf-8-sig", usecols=USE_COLS)

df["cd_claim_status_description"] = (
    df["cd_claim_status_description"]
    .astype(str)
    .str.upper()
    .str.strip()
    .str.replace(" ", "_", regex=False)
)

df["is_bad"] = df["cd_claim_status_description"].isin(BAD_STATUSES).astype(int)

df["is_part"] = (df["cd_line_type"] == 4).astype(int)
df["is_labor"] = (df["cd_line_type"] == 3).astype(int)

cancellation_cols = [ # İptal kontrol bayrakları burası sizin veriye göre değişebilir
    "wwo_bl_cancellation",
    "wd_bl_cancellation",
    "ccd_bl_cancellation",
    "cce_bl_cancellation",
]
for col in cancellation_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

df["is_cancelled"] = (df[cancellation_cols].max(axis=1) == 1).astype(int)


claim_df = df.groupby("sq_claim_id").agg(
    is_bad=("is_bad", "first"),
    status=("cd_claim_status_description", "first"),
    is_cancelled=("is_cancelled", "max"),
    dealer_id=("rf_org_unit_id", "first"),
    wo_open_date=("wo_open_date", "first"),
    reg_date=("dt_registration_date", "first"),
    vehicle_group=("cd_vehicle_group", "first"),
    model=("cd_model", "first"),
    model_year=("cd_model_year", "first"),
    claim_type=("cd_claim_type", "first"),
    n_lines=("sq_claim_id", "size"),
    n_parts=("is_part", "sum"),
    n_labor=("is_labor", "sum"),
    n_details=("sq_work_order_detail_id", "nunique"),
).reset_index()

claim_df["wo_open_date"] = pd.to_datetime(claim_df["wo_open_date"], errors="coerce")
claim_df["reg_date"] = pd.to_datetime(claim_df["reg_date"], errors="coerce")
claim_df["model_year"] = pd.to_numeric(claim_df["model_year"], errors="coerce")

claim_df["reg_delay_days"] = (claim_df["reg_date"] - claim_df["wo_open_date"]).dt.days #kayıt tarihi - claim açılışı
claim_df["reg_delay_days"] = claim_df["reg_delay_days"].fillna(0).clip(lower=0) 

claim_df["vehicle_age"] = claim_df["wo_open_date"].dt.year - claim_df["model_year"]
claim_df["vehicle_age"] = claim_df["vehicle_age"].fillna(claim_df["vehicle_age"].median()).clip(lower=0)

claim_df["vehicle_age_group"] = pd.cut(
    claim_df["vehicle_age"],
    bins=[-1, 1, 3, 5, 10, 99],
    labels=["0-1", "2-3", "4-5", "6-10", "10+"],
)

claim_df["part_labor_ratio"] = claim_df["n_parts"] / (claim_df["n_labor"] + 1)
claim_df["labor_part_ratio"] = claim_df["n_labor"] / (claim_df["n_parts"] + 1)
claim_df["part_share"] = claim_df["n_parts"] / claim_df["n_lines"].replace(0, 1)
claim_df["is_complex_claim"] = (claim_df["n_lines"] >= 6).astype(int)
claim_df["only_labor"] = ((claim_df["n_labor"] > 0) & (claim_df["n_parts"] == 0)).astype(int)


desc_df = df.groupby("sq_claim_id")["wo_ch_line_desc"].first().reset_index()
claim_df = claim_df.merge(desc_df, how="left", on="sq_claim_id")
claim_df["wo_ch_line_desc"] = claim_df["wo_ch_line_desc"].fillna("")

claim_df["is_dirty_desc"] = (
    claim_df["wo_ch_line_desc"]
    .astype(str)
    .apply(lambda x: any(k in norm(x) for k in VAGUE_KEYWORDS))
).astype(int)

line_desc_df = df.groupby("sq_claim_id")["wo_ch_line_desc"].apply(
    lambda s: " ".join(s.dropna().astype(str).unique())
).reset_index(name="claim_line_desc")

claim_df = claim_df.merge(line_desc_df, on="sq_claim_id", how="left")
claim_df["claim_line_desc"] = claim_df["claim_line_desc"].fillna("")

claim_df["desc_length"] = claim_df["claim_line_desc"].astype(str).str.len()
claim_df["desc_word_count"] = claim_df["claim_line_desc"].astype(str).str.split().str.len().fillna(0)

line_desc_features = ["claim_line_desc"]

claim_df = claim_df.sort_values(["reg_date", "sq_claim_id"]).reset_index(drop=True)

claim_df["is_red"] = (claim_df["status"] == "RED").astype(int)
claim_df["is_manual"] = (claim_df["status"] == "MANUEL_ONAY").astype(int)
claim_df["is_approved"] = (claim_df["status"] == "ONAY").astype(int)

cutoff = claim_df["reg_date"].quantile(0.8)
_train_period = claim_df["reg_date"] <= cutoff

alpha = 20
global_bad_rate = claim_df.loc[_train_period, "is_bad"].mean()
global_red_rate = claim_df.loc[_train_period, "is_red"].mean()
global_manual_rate = claim_df.loc[_train_period, "is_manual"].mean()
global_approved_rate = claim_df.loc[_train_period, "is_approved"].mean()
global_cancel_rate = claim_df.loc[_train_period, "is_cancelled"].mean()

dealer_group = claim_df.groupby("dealer_id")
dealer_prior_count = dealer_group.cumcount()

dealer_prior_bad_sum = dealer_group["is_bad"].cumsum() - claim_df["is_bad"]
dealer_prior_red_sum = dealer_group["is_red"].cumsum() - claim_df["is_red"]
dealer_prior_manual_sum = dealer_group["is_manual"].cumsum() - claim_df["is_manual"]
dealer_prior_approved_sum = dealer_group["is_approved"].cumsum() - claim_df["is_approved"]
dealer_prior_cancel_sum = dealer_group["is_cancelled"].cumsum() - claim_df["is_cancelled"]

claim_df["dealer_prior_bad_count"] = dealer_prior_count
claim_df["dealer_prior_bad_rate_smooth"] = (dealer_prior_bad_sum + alpha * global_bad_rate) / (dealer_prior_count + alpha)
claim_df["dealer_prior_red_rate"] = (dealer_prior_red_sum + alpha * global_red_rate) / (dealer_prior_count + alpha)
claim_df["dealer_prior_manual_rate"] = (dealer_prior_manual_sum + alpha * global_manual_rate) / (dealer_prior_count + alpha)
claim_df["dealer_prior_approval_rate"] = (dealer_prior_approved_sum + alpha * global_approved_rate) / (dealer_prior_count + alpha)
claim_df["dealer_prior_withdrawal_rate"] = (dealer_prior_cancel_sum + alpha * global_cancel_rate) / (dealer_prior_count + alpha)
claim_df["dealer_prior_withdrawal_count"] = dealer_prior_cancel_sum


def add_dealer_window_features(dealer_data):
    dealer_data = dealer_data.sort_values(["reg_date", "sq_claim_id"]).copy()
    dates = dealer_data["reg_date"].values.astype("datetime64[ns]").astype("int64")
    row_position = np.arange(len(dealer_data))
    day_ns = int(pd.Timedelta(days=1).value)

    def window_left(days):
        return np.searchsorted(dates, dates - days * day_ns, side="left")

    left_30 = window_left(30)
    left_90 = window_left(90)
    left_180 = window_left(180)

    count_30 = row_position - left_30
    count_90 = row_position - left_90
    count_180 = row_position - left_180

    def previous_window_sum(column, left_positions):
        values = dealer_data[column].to_numpy()
        cumulative = np.concatenate([[0], np.cumsum(values)])
        return cumulative[row_position] - cumulative[left_positions]

    bad_30 = previous_window_sum("is_bad", left_30)
    bad_180 = previous_window_sum("is_bad", left_180)
    red_30 = previous_window_sum("is_red", left_30)
    red_180 = previous_window_sum("is_red", left_180)
    manual_30 = previous_window_sum("is_manual", left_30)
    manual_180 = previous_window_sum("is_manual", left_180)
    cancel_30 = previous_window_sum("is_cancelled", left_30)
    cancel_180 = previous_window_sum("is_cancelled", left_180)

    previous_count = count_180 - count_30
    previous_bad = bad_180 - bad_30
    previous_red = red_180 - red_30
    previous_manual = manual_180 - manual_30
    previous_cancel = cancel_180 - cancel_30

    window_alpha = 10

    dealer_data["dealer_claim_count_last_30d"] = count_30
    dealer_data["dealer_claim_count_last_90d"] = count_90
    dealer_data["dealer_claim_count_last_180d"] = count_180
    dealer_data["dealer_claim_count_previous_150d"] = previous_count

    dealer_data["dealer_recent_bad_rate_30d"] = (bad_30 + window_alpha * global_bad_rate) / (count_30 + window_alpha)
    dealer_data["dealer_recent_red_rate_30d"] = (red_30 + window_alpha * global_red_rate) / (count_30 + window_alpha)
    dealer_data["dealer_recent_manual_rate_30d"] = (manual_30 + window_alpha * global_manual_rate) / (count_30 + window_alpha)
    dealer_data["dealer_recent_withdrawal_rate_30d"] = (cancel_30 + window_alpha * global_cancel_rate) / (count_30 + window_alpha)

    dealer_data["dealer_previous_bad_rate"] = (previous_bad + window_alpha * global_bad_rate) / (previous_count + window_alpha)
    dealer_data["dealer_previous_red_rate"] = (previous_red + window_alpha * global_red_rate) / (previous_count + window_alpha)
    dealer_data["dealer_previous_manual_rate"] = (previous_manual + window_alpha * global_manual_rate) / (previous_count + window_alpha)
    dealer_data["dealer_previous_withdrawal_rate"] = (previous_cancel + window_alpha * global_cancel_rate) / (previous_count + window_alpha)

    dealer_data["dealer_bad_rate_change"] = dealer_data["dealer_recent_bad_rate_30d"] - dealer_data["dealer_previous_bad_rate"]
    dealer_data["dealer_red_rate_change"] = dealer_data["dealer_recent_red_rate_30d"] - dealer_data["dealer_previous_red_rate"]
    dealer_data["dealer_manual_rate_change"] = dealer_data["dealer_recent_manual_rate_30d"] - dealer_data["dealer_previous_manual_rate"]
    dealer_data["dealer_withdrawal_rate_change"] = dealer_data["dealer_recent_withdrawal_rate_30d"] - dealer_data["dealer_previous_withdrawal_rate"]

    expected_claim_count_30d = previous_count / 5.0
    dealer_data["dealer_volume_ratio_30d"] = (count_30 + 1) / (expected_claim_count_30d + 1)
    dealer_data["dealer_volume_change_log"] = np.log((count_30 + 1) / (expected_claim_count_30d + 1))
    dealer_data["dealer_volume_anomaly_score"] = (count_30 - expected_claim_count_30d) / np.sqrt(expected_claim_count_30d + 1)

    return dealer_data


claim_df = (
    claim_df
    .groupby("dealer_id", group_keys=False, observed=True)
    .apply(add_dealer_window_features, include_groups=False)
    .reset_index(drop=True)
)


claim_df["vehicle_claim_type"] = (
    claim_df["vehicle_group"].astype(str) + "_" + claim_df["claim_type"].astype(str)
)

claim_df["model_age_group"] = (
    claim_df["model"].astype(str) + "_" + claim_df["vehicle_age_group"].astype(str)
)

num_features = [
    "reg_delay_days",
    "is_dirty_desc",
    "n_lines",
    "n_parts",
    "n_labor",
    "n_details",
    "part_labor_ratio",
    "labor_part_ratio",
    "part_share",
    "is_complex_claim",
    "only_labor",
    "vehicle_age",
    "desc_length",
    "desc_word_count",

    "dealer_prior_bad_rate_smooth",
    "dealer_prior_bad_count",

    "dealer_prior_red_rate",
    "dealer_prior_manual_rate",
    "dealer_prior_approval_rate",

    "dealer_prior_withdrawal_rate",
    "dealer_prior_withdrawal_count",

    "dealer_claim_count_last_30d",
    "dealer_claim_count_last_90d",
    "dealer_claim_count_last_180d",
    "dealer_claim_count_previous_150d",

    "dealer_recent_bad_rate_30d",
    "dealer_recent_red_rate_30d",
    "dealer_recent_manual_rate_30d",
    "dealer_recent_withdrawal_rate_30d",

    "dealer_bad_rate_change",
    "dealer_red_rate_change",
    "dealer_manual_rate_change",
    "dealer_withdrawal_rate_change",

    "dealer_volume_ratio_30d",
    "dealer_volume_change_log",
    "dealer_volume_anomaly_score",
]

cat_features = [
    "vehicle_group",
    "claim_type",
    "model",
    "model_year",
    "vehicle_age_group",
    "vehicle_claim_type",
    "model_age_group",
]

for cat in cat_features:
    claim_df[cat] = claim_df[cat].astype("category")

for col in num_features:
    claim_df[col] = pd.to_numeric(claim_df[col], errors="coerce")
    claim_df[col] = claim_df[col].fillna(claim_df[col].median())

target_map = {"ONAY": 0, "MANUEL_ONAY": 1, "RED": 2}
claim_df["target"] = claim_df["status"].map(target_map)
if claim_df["target"].isna().any():
    unknown = claim_df.loc[claim_df["target"].isna(), "status"].unique()
    print("UYARI: bilinmeyen statü atiliyor:", unknown)
    claim_df = claim_df[claim_df["target"].notna()].reset_index(drop=True)
claim_df["target"] = claim_df["target"].astype(int)

# === Sentence-Transformer embeddings (claim metni -> 384 boyutlu anlamsal vektör) ===
# Leak YOK: model önceden eğitilmiş, senin etiketlerinden bir şey öğrenmiyor -> tümünü encode etmek serbest.
# Metin şablonlu olduğu için yalnızca BENZERSIZ metinleri encode edip geri map'liyoruz (çok hızlı).
if TEXT_MODE in ("embedding", "both"):
    st_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device="cuda")
    _texts = claim_df["claim_line_desc"].astype(str).to_numpy()
    _uniq, _inv = np.unique(_texts, return_inverse=True)
    print(f"Embedding: {len(_uniq)} benzersiz metin encode ediliyor (toplam {len(_texts)} claim)...")
    _uniq_emb = st_model.encode(_uniq, batch_size=256, normalize_embeddings=True, show_progress_bar=True)
    claim_embeddings = _uniq_emb[_inv].astype("float32")   # her claim'e map + bellek için float32
    embedding_cols = [f"embedding_{i}" for i in range(claim_embeddings.shape[1])]
    embedding_df = pd.DataFrame(claim_embeddings, columns=embedding_cols, index=claim_df.index)

X = claim_df[num_features + cat_features + line_desc_features]
y = claim_df["target"]
y_bin = claim_df["is_bad"]             

train_mask = claim_df["reg_date"] <= cutoff
test_mask = claim_df["reg_date"] > cutoff

X_train = X.loc[train_mask].copy()
X_test = X.loc[test_mask].copy()
y_train = y.loc[train_mask].copy()
y_test = y.loc[test_mask].copy()

y_bin_train = y_bin.loc[train_mask].copy()  

_lbl = {0: "ONAY", 1: "MANUEL_ONAY", 2: "RED"}
print("Train claim sayısı:", len(X_train))
print("Test claim sayısı :", len(X_test))
print("Train sınıf dağılımı:\n",
      y_train.value_counts(normalize=True).round(4).rename(_lbl).to_string())
print("Test  sınıf dağılımı:\n",
      y_test.value_counts(normalize=True).round(4).rename(_lbl).to_string())


# --- Metin özellikleri: TEXT_MODE'a göre TF-IDF ve/veya embedding ---
text_train_parts = []
text_test_parts = []

if TEXT_MODE in ("tfidf", "both"):
    # TF-IDF SADECE train'de fit edilir (leak yok), test yalnız transform edilir
    tfidf = TfidfVectorizer(max_features=100, min_df=10, ngram_range=(1, 2))
    tr_mat = tfidf.fit_transform(X_train["claim_line_desc"])
    te_mat = tfidf.transform(X_test["claim_line_desc"])
    txt_cols = [f"txt_{w}" for w in tfidf.get_feature_names_out()]
    text_train_parts.append(pd.DataFrame(tr_mat.toarray(), columns=txt_cols, index=X_train.index))
    text_test_parts.append(pd.DataFrame(te_mat.toarray(), columns=txt_cols, index=X_test.index))

if TEXT_MODE in ("embedding", "both"):
    # embedding_df yukarıda TÜM claim'ler için üretildi; index'e göre train/test'e böl (leak yok)
    text_train_parts.append(embedding_df.loc[X_train.index])
    text_test_parts.append(embedding_df.loc[X_test.index])

text_cols = [c for part in text_train_parts for c in part.columns]  # txt_* ve/veya embedding_*

X_train_f = pd.concat([X_train[num_features + cat_features]] + text_train_parts, axis=1)
X_test_f = pd.concat([X_test[num_features + cat_features]] + text_test_parts, axis=1)
print(f"TEXT_MODE={TEXT_MODE} | toplam feature sayısı: {X_train_f.shape[1]}")


sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

model = LGBMClassifier(
    random_state=42,
    objective="multiclass",
    n_jobs=-1,
    subsample_freq=1,
    importance_type="gain",
    device="cpu",
    verbose=-1,
)

param_dist = {
    "n_estimators": randint(200, 600),
    "num_leaves": randint(15, 128),       
    "max_depth": randint(3, 12),
    "learning_rate": uniform(0.01, 0.29),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.6, 0.4),
    "min_child_samples": randint(5, 60),  
    "min_split_gain": uniform(0.0, 0.5), 
    "reg_lambda": uniform(1, 9),
    "reg_alpha": uniform(0.0, 5.0),        
}

print("=== uni-AUC (train, binary: bad=MANUEL_ONAY+RED vs ONAY) — feature sinyali ===")
for c in num_features:
    vals = X_train[c].fillna(X_train[c].median())
    a = roc_auc_score(y_bin_train, vals)
    print(f"  {c:32s} {round(max(a, 1 - a), 3)}")
print("(0.5=sinyal yok | >0.55 anlamlı | >0.6 iyi)\n")

search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=8,
    cv=3,
    n_jobs=1,
    scoring="f1_macro",
    random_state=42,
    verbose=1,
)

with mlflow.start_run(run_name="lightgbm_first"):
    
    search.fit(X_train_f, y_train, sample_weight=sample_weight)

    if USE_CALIBRATION:
        final_model = CalibratedClassifierCV(
            estimator=clone(search.best_estimator_),
            method="sigmoid",
            cv=5,
        )
        final_model.fit(X_train_f, y_train, sample_weight=sample_weight)
    else:
        final_model = search.best_estimator_

    proba = final_model.predict_proba(X_test_f)
    y_pred = final_model.predict(X_test_f)

    class_names = ["ONAY", "MANUEL_ONAY", "RED"]
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])

    roc = roc_auc_score(y_test, proba, multi_class="ovr", average="macro")
    pr_auc = average_precision_score(y_test_bin, proba, average="macro")
    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])

    report = classification_report(
        y_test, y_pred, labels=[0, 1, 2],
        target_names=class_names, zero_division=0,
    )
    report_dict = classification_report(
        y_test, y_pred, labels=[0, 1, 2],
        target_names=class_names, zero_division=0, output_dict=True,
    )

    mlflow.log_params(search.best_params_)
    mlflow.log_param("data_path", DATA_PATH)
    mlflow.log_param("target_definition", "multiclass: ONAY=0, MANUEL_ONAY=1, RED=2")
    mlflow.log_param("split_type", "time_based_80_20")
    mlflow.log_param("cutoff_date", str(cutoff))
    mlflow.log_param("class_weight", "balanced (sample_weight)")
    mlflow.log_param("calibration", USE_CALIBRATION)
    mlflow.log_param("n_train_claims", len(X_train_f))
    mlflow.log_param("n_test_claims", len(X_test_f))
    mlflow.log_param("n_features", X_train_f.shape[1])

    mlflow.log_metric("roc_auc_ovr_macro", roc)
    mlflow.log_metric("pr_auc_macro", pr_auc)
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("precision_macro", precision)
    mlflow.log_metric("recall_macro", recall)

    for cn in class_names:
        mlflow.log_metric(f"precision_{cn}", report_dict[cn]["precision"])
        mlflow.log_metric(f"recall_{cn}", report_dict[cn]["recall"])
        mlflow.log_metric(f"f1_{cn}", report_dict[cn]["f1-score"])

    mlflow.log_text("\n".join(num_features), "num_features.txt")
    mlflow.log_text("\n".join(cat_features), "cat_features.txt")
    mlflow.log_text("\n".join(text_cols), "text_features.txt")
    mlflow.log_text(report, "classification_report.txt")

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", xticks_rotation=45)
    plt.title("Confusion Matrix (3 sınıf)")
    plt.tight_layout()
    mlflow.log_figure(fig, "confusion_matrix.png")
    plt.close(fig)

    mlflow.sklearn.log_model(
        sk_model=final_model,
        name="warranty_risk_model",
        serialization_format="cloudpickle",
    )

    print("Best params:", search.best_params_)
    print("ROC-AUC (ovr, macro):", round(roc, 3))
    print("PR-AUC  (macro)     :", round(pr_auc, 3))
    print("Accuracy            :", round(acc, 3))
    print("Precision (macro)   :", round(precision, 3))
    print("Recall (macro)      :", round(recall, 3))
    print("Confusion matrix (satır=gerçek, sütun=tahmin) [ONAY, MANUEL_ONAY, RED]:\n", cm)
    print("\nClassification report:\n", report)

    imp = pd.DataFrame({
        "feature": X_train_f.columns,
        "importance": search.best_estimator_.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    print("\n=== Feature importance (gain) — ilk 30 ===")
    print(imp.head(30).to_string(index=False))
    mlflow.log_text(imp.to_csv(index=False), "feature_importance.csv")  
