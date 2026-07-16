import argparse
import os
import pandas as pd
import numpy as np
import mlflow
import matplotlib.pyplot as plt
from scipy.stats import randint, uniform
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import (roc_auc_score, accuracy_score, average_precision_score, confusion_matrix,
                             ConfusionMatrixDisplay, classification_report, precision_score, recall_score,
                             brier_score_loss)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import label_binarize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone
from lightgbm import LGBMClassifier
from sentence_transformers import SentenceTransformer

mlflow.set_experiment("Warranty_Ai")

_ap = argparse.ArgumentParser(description="Warranty claim triage - genel/gercek-veriye-hazir pipeline")
_ap.add_argument("--data", default="ford_warranty_synthetic_1m_signal.csv",
                 help="egitim CSV yolu (gercek veriye yonlendirmek icin degistir)")
_ap.add_argument("--text-mode", default="embedding", choices=["tfidf", "embedding", "both", "none"],
                 help="metin ozelligi kaynagi")
_ap.add_argument("--n-iter", type=int, default=30, help="RandomizedSearchCV deneme sayisi")
_ap.add_argument("--no-calibration", action="store_true", help="kalibrasyonu kapat")
_ap.add_argument("--shap", action="store_true", help="SHAP ile gercek feature katkisi (yavas; pip install shap)")
_args, _ = _ap.parse_known_args()

DATA_PATH = _args.data
BAD_STATUSES = ["MANUEL_ONAY", "RED"]
USE_CALIBRATION = not _args.no_calibration
TEXT_MODE = _args.text_mode          # "tfidf" | "embedding" | "both" | "none"
N_ITER = _args.n_iter
USE_SHAP = _args.shap

USE_COLS = [
    "sq_claim_id", "cd_claim_status_description", "cd_line_type",
    "wwo_bl_cancellation", "wd_bl_cancellation", "ccd_bl_cancellation", "cce_bl_cancellation",
    "rf_org_unit_id", "wo_open_date", "dt_registration_date", "dt_completed_date",
    "cd_vehicle_group", "cd_model", "cd_model_year", "cd_claim_type",
    "sq_work_order_detail_id", "wo_ch_line_desc",
]

#Kesin kullanılması gereken columnlar
REQUIRED_COLS = [
    "sq_claim_id", "cd_claim_status_description", "cd_line_type",
    "rf_org_unit_id", "wo_open_date", "dt_registration_date",
    "cd_vehicle_group", "cd_model", "cd_model_year", "cd_claim_type",
    "sq_work_order_detail_id", "wo_ch_line_desc",
]

VAGUE_KEYWORDS = [  #Manuel onayı ayırt etmek için kullanılan arıza tanımları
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

 
def fix_encoding(series): #Türkçe dönüşüm için encode yaparken
  
    def _fix(x):
        if not isinstance(x, str):
            return x
        try:
            return x.encode("cp1252", errors="strict").decode("utf-8", errors="strict")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return x
    return series.map(_fix)


# VAGUE listesindeki elemanlari norm haliyle ekle
VAGUE_KEYWORDS_NORM = [norm(keyword) for keyword in VAGUE_KEYWORDS]


#Önce sadece column nameleri alıyoruz sonra zorunlu column kontrolü yapılır
_available = pd.read_csv(DATA_PATH, encoding="utf-8-sig", nrows=0).columns
_missing_required = [c for c in REQUIRED_COLS if c not in _available]
if _missing_required:
    raise ValueError(f"Zorunlu kolonlar eksik, devam edilemez: {_missing_required}")

#Kullanmak istediğim kolonların hangilerinin olup olmadığını yazdır 
_use = [c for c in USE_COLS if c in _available]
_skipped = [c for c in USE_COLS if c not in _available]
if _skipped:
    print("UYARI: veri setinde bulunmayan istege bagli kolonlar atlandi:", _skipped)

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig", usecols=_use)

# Bayi sonuc oranlari icin: sonuc kayitta degil, KARAR aninda bilinir
HAS_COMP_DATE = "dt_completed_date" in df.columns
if not HAS_COMP_DATE:
    print("UYARI: dt_completed_date yok -> bayi sonuc oranlari kayit tarihine gore hesaplanacak.")
    print("       Skorlama aninda henuz verilmemis kararlar da sayilir (point-in-time sizinti).")

# wo_ch_line_desc yi fixencode yapıp türkçe kullanıma çekilir
if "wo_ch_line_desc" in df.columns:
    df["wo_ch_line_desc"] = fix_encoding(df["wo_ch_line_desc"].astype("string").fillna("")).astype(str) #NaN yerleri boş metin yap en son str çevir

#Hedef kolunu standtartlaştırma
df["cd_claim_status_description"] = ( 
    df["cd_claim_status_description"]
    .astype(str)
    .str.upper()
    .str.strip()
    .str.replace(" ", "_", regex=False)
)

# Kötü claimleri belirlemek ileride geçmiş bayi skorunu hesaplamak için 
df["is_bad"] = df["cd_claim_status_description"].isin(BAD_STATUSES).astype(int)

#İşçilik ve parça ayrımı 
df["is_part"] = (df["cd_line_type"] == 4).astype(int)
df["is_labor"] = (df["cd_line_type"] == 3).astype(int)

# İptal için flaglerimizi belirliyoruz bayini geçmiş iptal/geri çekme oranı için kullanılır
cancellation_cols = [c for c in
                     ["wwo_bl_cancellation", "wd_bl_cancellation", "ccd_bl_cancellation", "cce_bl_cancellation"]
                     if c in df.columns]
for col in cancellation_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
if cancellation_cols:
    df["is_cancelled"] = (df[cancellation_cols].max(axis=1) == 1).astype(int)  #Bir tane bile iptal columnu varsa iptal diye işaretlenir
else:
    print("UYARI: iptal bayragi kolonu yok -> is_cancelled=0")
    df["is_cancelled"] = 0


_claim_aggs = dict(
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
)
if HAS_COMP_DATE:
    _claim_aggs["comp_date"] = ("dt_completed_date", "max")  # karar tarihi: bayi oranlarinin zaman ekseni

claim_df = df.groupby("sq_claim_id").agg(**_claim_aggs).reset_index()

# Düzün tarhi formatlama
claim_df["wo_open_date"] = pd.to_datetime(claim_df["wo_open_date"], errors="coerce")
claim_df["reg_date"] = pd.to_datetime(claim_df["reg_date"], errors="coerce")
claim_df["model_year"] = pd.to_numeric(claim_df["model_year"], errors="coerce")
if HAS_COMP_DATE:
    claim_df["comp_date"] = pd.to_datetime(claim_df["comp_date"], errors="coerce")

# Delay günlerini belirleme
claim_df["reg_delay_days"] = (claim_df["reg_date"] - claim_df["wo_open_date"]).dt.days # claim açılışı - iş emri açılışı
claim_df["reg_delay_days"] = claim_df["reg_delay_days"].fillna(0).clip(lower=0)

# Zaman bazlı tranin test ayrımı
cutoff = claim_df["reg_date"].quantile(0.8) # Tarihleri sırala ve %80 lik kısmı al 
_train_period = claim_df["reg_date"] <= cutoff #Tarin kısmında eksik verileri doldurmak için median olarak burası kullanılır

# Araç yaşı features
claim_df["vehicle_age"] = claim_df["wo_open_date"].dt.year - claim_df["model_year"]
claim_df["vehicle_age"] = claim_df["vehicle_age"].fillna(claim_df.loc[_train_period, "vehicle_age"].median()).clip(lower=0)
claim_df["vehicle_age_group"] = pd.cut(
    claim_df["vehicle_age"],
    bins=[-1, 1, 3, 5, 10, 99],
    labels=["0-1", "2-3", "4-5", "6-10", "10+"],
)

# İşçilik ve parça featureları
claim_df["part_labor_ratio"] = claim_df["n_parts"] / (claim_df["n_labor"] + 1)
claim_df["labor_part_ratio"] = claim_df["n_labor"] / (claim_df["n_parts"] + 1)
claim_df["part_share"] = claim_df["n_parts"] / claim_df["n_lines"].replace(0, 1)
claim_df["only_labor"] = ((claim_df["n_labor"] > 0) & (claim_df["n_parts"] == 0)).astype(int)
claim_df["has_part_and_labor"] = ((claim_df["n_parts"] > 0) & (claim_df["n_labor"] > 0)).astype(int)
claim_df["claim_complexity_score"] = ( # Tüm sinyalleri tek sinyalde birleştirmek 
    np.log1p(claim_df["n_lines"])
    + np.log1p(claim_df["n_details"])
    + 0.5 * np.log1p(claim_df["n_parts"])
    + 0.5 * np.log1p(claim_df["n_labor"])
    + claim_df["has_part_and_labor"]
) 

# Claim açıklamalarından ilk olan alınır 
desc_df = df.groupby("sq_claim_id")["wo_ch_line_desc"].first().reset_index()
claim_df = claim_df.merge(desc_df, how="left", on="sq_claim_id")
claim_df["wo_ch_line_desc"] = claim_df["wo_ch_line_desc"].fillna("")
claim_df["is_dirty_desc"] = ( # Sıkıntılı kelime içeriyor mu kontrolü
    claim_df["wo_ch_line_desc"]
    .astype(str)
    .apply(lambda x: any(k in norm(x) for k in VAGUE_KEYWORDS_NORM))
).astype(int)

# Claim açıklamalarından tüm metinlerden farklıları alıyoruz
line_desc_df = df.groupby("sq_claim_id")["wo_ch_line_desc"].apply(
    lambda s: " ".join(s.dropna().astype(str).unique())
).reset_index(name="claim_line_desc")
claim_df = claim_df.merge(line_desc_df, on="sq_claim_id", how="left")
claim_df["claim_line_desc"] = claim_df["claim_line_desc"].fillna("")

claim_df["desc_length"] = claim_df["claim_line_desc"].astype(str).str.len()
claim_df["desc_word_count"] = claim_df["claim_line_desc"].astype(str).str.split().str.len().fillna(0)

# Metini normalize et ve içinde kontrol et 
normalized_desc = claim_df["claim_line_desc"].fillna("").astype(str).apply(norm)
claim_df["vague_keyword_count"] = normalized_desc.apply(
    lambda value: sum(keyword in value for keyword in VAGUE_KEYWORDS_NORM)
)
claim_df["vague_keyword_ratio"] = claim_df["vague_keyword_count"] / claim_df["desc_word_count"].replace(0, 1)




claim_df = claim_df.sort_values(["reg_date", "sq_claim_id"]).reset_index(drop=True)

# Bayi geçmişte oranını belirlemek için yapıldı
claim_df["is_red"] = (claim_df["status"] == "RED").astype(int)
claim_df["is_manual"] = (claim_df["status"] == "MANUEL_ONAY").astype(int)


_train_period = claim_df["reg_date"] <= cutoff
# Bayinin geçmiş features
alpha = 20 # Globale güvenme oranı
global_bad_rate = claim_df.loc[_train_period, "is_bad"].mean()
global_red_rate = claim_df.loc[_train_period, "is_red"].mean()
global_manual_rate = claim_df.loc[_train_period, "is_manual"].mean()
global_cancel_rate = claim_df.loc[_train_period, "is_cancelled"].mean()

# Bayinin geçmiş red/manuel oranı
def add_dealer_window_features(dealer_data):
    # include_groups=False kullanıldığı için bayi anahtarını çıktı kolonuna geri ekle.
    dealer_id = dealer_data.name
    dealer_data = dealer_data.sort_values(["reg_date", "sq_claim_id"]).copy()
    dealer_data["dealer_id"] = dealer_id
    dates = dealer_data["reg_date"].values.astype("datetime64[ns]").astype("int64")
    row_position = np.arange(len(dealer_data))
    day_ns = int(pd.Timedelta(days=1).value)

    def window_left(days):
        return np.searchsorted(dates, dates - days * day_ns, side="left")

    left_30 = window_left(30)
    left_90 = window_left(90)
    left_180 = window_left(180)

    # ADET: claim kaydedilir edilmez bilinir -> kayit tarihi ekseni dogru
    count_30 = row_position - left_30
    count_90 = row_position - left_90
    count_180 = row_position - left_180
    previous_count = count_180 - count_30

    # SONUC: ancak dt_completed_date'te bilinir -> pencereyi KARAR tarihine kur
    if HAS_COMP_DATE:
        comp = dealer_data["comp_date"].values.astype("datetime64[ns]").astype("int64")
        comp = np.where(dealer_data["comp_date"].isna().to_numpy(), np.iinfo(np.int64).max, comp)  # karari yok = hic bilinmez
        order = np.argsort(comp, kind="mergesort")
        axis = comp[order]                                 # karar tarihi ekseni
        known = np.searchsorted(axis, dates, side="left")  # skorlama aninda karari inmis olanlar
    else:
        order = row_position
        axis = dates                                       # comp_date yoksa eski davranis (sizintili)
        known = row_position

    decided_left_30 = np.searchsorted(axis, dates - 30 * day_ns, side="left")
    decided_left_180 = np.searchsorted(axis, dates - 180 * day_ns, side="left")

    def known_sum(column, left_positions):
        values = dealer_data[column].to_numpy()[order]
        cumulative = np.concatenate([[0], np.cumsum(values)])
        return cumulative[known] - cumulative[left_positions]

    # Oranin paydasi da ayni kumeden gelmeli: pay/payda hep "karari inmis" claim'ler
    known_count_30 = known - decided_left_30
    known_count_180 = known - decided_left_180
    known_previous_count = known_count_180 - known_count_30

    zero = np.zeros(len(dealer_data), dtype=int)
    prior_bad = known_sum("is_bad", zero)
    prior_red = known_sum("is_red", zero)
    prior_manual = known_sum("is_manual", zero)
    prior_cancel = known_sum("is_cancelled", zero)

    bad_30 = known_sum("is_bad", decided_left_30)
    bad_180 = known_sum("is_bad", decided_left_180)
    red_30 = known_sum("is_red", decided_left_30)
    red_180 = known_sum("is_red", decided_left_180)
    manual_30 = known_sum("is_manual", decided_left_30)
    manual_180 = known_sum("is_manual", decided_left_180)
    cancel_30 = known_sum("is_cancelled", decided_left_30)
    cancel_180 = known_sum("is_cancelled", decided_left_180)

    previous_bad = bad_180 - bad_30
    previous_red = red_180 - red_30
    previous_manual = manual_180 - manual_30
    previous_cancel = cancel_180 - cancel_30

    window_alpha = 10

    dealer_data["dealer_claim_count_last_30d"] = count_30
    dealer_data["dealer_claim_count_last_90d"] = count_90
    dealer_data["dealer_claim_count_last_180d"] = count_180
    dealer_data["dealer_claim_count_previous_150d"] = previous_count

    # Tüm geçmiş oranları (adet bilinir, sonuç sadece karari inmislerden)
    dealer_data["dealer_prior_claim_count"] = row_position
    dealer_data["dealer_prior_bad_rate_smooth"] = (prior_bad + alpha * global_bad_rate) / (known + alpha)
    dealer_data["dealer_prior_red_rate"] = (prior_red + alpha * global_red_rate) / (known + alpha)
    dealer_data["dealer_prior_manual_rate"] = (prior_manual + alpha * global_manual_rate) / (known + alpha)
    dealer_data["dealer_prior_withdrawal_rate"] = (prior_cancel + alpha * global_cancel_rate) / (known + alpha)
    dealer_data["dealer_prior_withdrawal_count"] = prior_cancel

    dealer_data["dealer_recent_bad_rate_30d"] = (bad_30 + window_alpha * global_bad_rate) / (known_count_30 + window_alpha)
    dealer_data["dealer_recent_red_rate_30d"] = (red_30 + window_alpha * global_red_rate) / (known_count_30 + window_alpha)
    dealer_data["dealer_recent_manual_rate_30d"] = (manual_30 + window_alpha * global_manual_rate) / (known_count_30 + window_alpha)
    dealer_data["dealer_recent_withdrawal_rate_30d"] = (cancel_30 + window_alpha * global_cancel_rate) / (known_count_30 + window_alpha)

    dealer_data["dealer_previous_bad_rate"] = (previous_bad + window_alpha * global_bad_rate) / (known_previous_count + window_alpha)
    dealer_data["dealer_previous_red_rate"] = (previous_red + window_alpha * global_red_rate) / (known_previous_count + window_alpha)
    dealer_data["dealer_previous_manual_rate"] = (previous_manual + window_alpha * global_manual_rate) / (known_previous_count + window_alpha)
    dealer_data["dealer_previous_withdrawal_rate"] = (previous_cancel + window_alpha * global_cancel_rate) / (known_previous_count + window_alpha)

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

# Manuel onay için featurelar
claim_df["dealer_manual_rate_uplift"] = claim_df["dealer_recent_manual_rate_30d"] - claim_df["dealer_prior_manual_rate"]
claim_df["dealer_manual_rate_ratio"] = (
    (claim_df["dealer_recent_manual_rate_30d"] + 0.01) / (claim_df["dealer_prior_manual_rate"] + 0.01)
)
claim_df["dealer_manual_risk_pattern"] = (
    (claim_df["dealer_prior_manual_rate"] > global_manual_rate)
    & (claim_df["dealer_recent_manual_rate_30d"] > global_manual_rate)
    & (claim_df["dealer_manual_rate_change"] > 0)
).astype(int)
claim_df["dealer_has_enough_history"] = (claim_df["dealer_prior_claim_count"] >= 20).astype(int)
claim_df["dealer_reliable_manual_risk"] = (
    (claim_df["dealer_prior_claim_count"] >= 20) & (claim_df["dealer_prior_manual_rate"] > global_manual_rate)
).astype(int)

# Kombinasyon cumcount'ları yalnız geçmişi görsün diye tekrar global tarih sırası
claim_df = claim_df.sort_values(["reg_date", "sq_claim_id"]).reset_index(drop=True)

# Kombinasyonlu Featurelar 
claim_df["vehicle_claim_type"] = ( claim_df["vehicle_group"].astype(str) + "_" + claim_df["claim_type"].astype(str))
claim_df["model_age_group"] = (claim_df["model"].astype(str) + "_" + claim_df["vehicle_age_group"].astype(str))
claim_df["model_claim_combination"] = claim_df["model"].astype(str) + "_" + claim_df["claim_type"].astype(str)
claim_df["model_claim_prior_count"] = claim_df.groupby("model_claim_combination", observed=True).cumcount()
claim_df["model_claim_prior_count_log"] = np.log1p(claim_df["model_claim_prior_count"])
claim_df["is_first_model_claim_combination"] = (claim_df["model_claim_prior_count"] == 0).astype(int)
claim_df["is_rare_model_claim_combination"] = (claim_df["model_claim_prior_count"] < 5).astype(int)

claim_df["model_claim_age_combination"] = (claim_df["model"].astype(str) + "_" + claim_df["claim_type"].astype(str) + "_" + claim_df["vehicle_age_group"].astype(str))
claim_df["model_claim_age_prior_count"] = claim_df.groupby("model_claim_age_combination", observed=True).cumcount()
claim_df["is_first_model_claim_age"] = (claim_df["model_claim_age_prior_count"] == 0).astype(int)
claim_df["is_rare_model_claim_age"] = (claim_df["model_claim_age_prior_count"] < 5).astype(int)

claim_df["dealer_model_claim_combination"] = (claim_df["dealer_id"].astype(str) + "_" + claim_df["model"].astype(str) + "_" + claim_df["claim_type"].astype(str))
claim_df["dealer_model_claim_prior_count"] = claim_df.groupby("dealer_model_claim_combination", observed=True).cumcount()
claim_df["is_first_for_dealer_model_claim"] = (claim_df["dealer_model_claim_prior_count"] == 0).astype(int)
claim_df["is_rare_for_dealer_model_claim"] = (claim_df["dealer_model_claim_prior_count"] < 3).astype(int)

# Goreceli anomali: (model x claim_type) grubuna gore parca/iscilik z-skoru 
_tr_z = claim_df["reg_date"] <= cutoff
_grp_z = ["model", "claim_type"]
_st_p = claim_df.loc[_tr_z].groupby(_grp_z)["n_parts"].agg(pmean="mean", pstd="std").reset_index()
_st_l = claim_df.loc[_tr_z].groupby(_grp_z)["n_labor"].agg(lmean="mean", lstd="std").reset_index()
claim_df = claim_df.merge(_st_p, on=_grp_z, how="left").merge(_st_l, on=_grp_z, how="left")
claim_df["parts_zscore"] = (claim_df["n_parts"] - claim_df["pmean"]) / claim_df["pstd"].replace(0, np.nan)
claim_df["labor_zscore"] = (claim_df["n_labor"] - claim_df["lmean"]) / claim_df["lstd"].replace(0, np.nan)
claim_df = claim_df.drop(columns=["pmean", "pstd", "lmean", "lstd"])


# FEATURES 

line_desc_features = ["claim_line_desc"]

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
    "only_labor",
    "vehicle_age",
    "desc_length",
    "desc_word_count",

    "dealer_prior_bad_rate_smooth",
    "dealer_prior_claim_count",

    "dealer_prior_red_rate",
    "dealer_prior_manual_rate",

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

    # MANUEL_ONAY bayi risk deseni
    "dealer_manual_rate_uplift", "dealer_manual_rate_ratio", "dealer_manual_risk_pattern",
    "dealer_has_enough_history", "dealer_reliable_manual_risk",

    # Açıklama belirsizliği
    "vague_keyword_count", "vague_keyword_ratio",

    # Claim karmaşıklığı
    "has_part_and_labor", "claim_complexity_score",

    # Kombinasyonlar
    "model_claim_prior_count", "model_claim_prior_count_log",
    "is_first_model_claim_combination", "is_rare_model_claim_combination",
    "model_claim_age_prior_count", "is_first_model_claim_age", "is_rare_model_claim_age",
    "dealer_model_claim_prior_count", "is_first_for_dealer_model_claim",
    "is_rare_for_dealer_model_claim",

    # Goreceli anomali (z-skor)
    "parts_zscore", "labor_zscore",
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

# Model kullansın diye category tipine çevrilir
for cat in cat_features:
    claim_df[cat] = claim_df[cat].astype("category")

# train kısmını eksik yerleri medyan ile doldur
_tp_impute = claim_df["reg_date"] <= cutoff
for col in num_features:
    claim_df[col] = pd.to_numeric(claim_df[col], errors="coerce")
    _med = claim_df.loc[_tp_impute, col].median()
    claim_df[col] = claim_df[col].fillna(_med)

# Targetı mapping yapıp ayarlama
target_map = {"ONAY": 0, "MANUEL_ONAY": 1, "RED": 2}
claim_df["target"] = claim_df["status"].map(target_map)
if claim_df["target"].isna().any():
    unknown = claim_df.loc[claim_df["target"].isna(), "status"].unique()
    print("UYARI: bilinmeyen statü atiliyor:", unknown)
    claim_df = claim_df[claim_df["target"].notna()].reset_index(drop=True)
claim_df["target"] = claim_df["target"].astype(int)

# Metin embedding (pretrained model, leak yok; sadece benzersizleri encode)
if TEXT_MODE in ("embedding", "both"):
    _dev = "cpu"
    try:
        import torch
        _dev = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        _dev = "cpu"
    st_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device=_dev)
    _texts = claim_df["claim_line_desc"].astype(str).to_numpy()
    _uniq, _inv = np.unique(_texts, return_inverse=True)
    print(f"Embedding ({_dev}): {len(_uniq)} benzersiz metin encode ediliyor (toplam {len(_texts)} claim)...")
    _uniq_emb = st_model.encode(_uniq, batch_size=256, normalize_embeddings=True, show_progress_bar=True)
    claim_embeddings = _uniq_emb[_inv].astype("float32")   # her claim'e map (float32)
    embedding_cols = [f"embedding_{i}" for i in range(claim_embeddings.shape[1])]
    embedding_df = pd.DataFrame(claim_embeddings, columns=embedding_cols, index=claim_df.index)

X = claim_df[num_features + cat_features + line_desc_features]
y = claim_df["target"]

train_mask = claim_df["reg_date"] <= cutoff
test_mask = claim_df["reg_date"] > cutoff

X_train = X.loc[train_mask].copy()
X_test = X.loc[test_mask].copy()
y_train = y.loc[train_mask].copy()
y_test = y.loc[test_mask].copy()

# Trainden olan catler kullanılır testte varsa sadece atılır.
for cat in cat_features:
    _train_cats = X_train[cat].cat.remove_unused_categories().cat.categories
    X_train[cat] = pd.Categorical(X_train[cat], categories=_train_cats)
    X_test[cat] = pd.Categorical(X_test[cat], categories=_train_cats)

_lbl = {0: "ONAY", 1: "MANUEL_ONAY", 2: "RED"}
print("Train claim sayısı:", len(X_train))
print("Test claim sayısı :", len(X_test))
print("Train sınıf dağılımı:\n",
      y_train.value_counts(normalize=True).round(4).rename(_lbl).to_string())
print("Test  sınıf dağılımı:\n",
      y_test.value_counts(normalize=True).round(4).rename(_lbl).to_string())


# Metin ozellikleri (TEXT_MODE'a gore)
text_train_parts = []
text_test_parts = []

if TEXT_MODE in ("tfidf", "both"):
    tfidf = TfidfVectorizer(max_features=100, min_df=10, ngram_range=(1, 2))
    tr_mat = tfidf.fit_transform(X_train["claim_line_desc"])
    te_mat = tfidf.transform(X_test["claim_line_desc"])
    txt_cols = [f"txt_{w}" for w in tfidf.get_feature_names_out()]
    text_train_parts.append(pd.DataFrame(tr_mat.toarray(), columns=txt_cols, index=X_train.index))
    text_test_parts.append(pd.DataFrame(te_mat.toarray(), columns=txt_cols, index=X_test.index))

if TEXT_MODE in ("embedding", "both"):
    text_train_parts.append(embedding_df.loc[X_train.index])
    text_test_parts.append(embedding_df.loc[X_test.index])

text_cols = [c for part in text_train_parts for c in part.columns]  # txt_* ve/veya embedding_*

X_train_f = pd.concat([X_train[num_features + cat_features]] + text_train_parts, axis=1)
X_test_f = pd.concat([X_test[num_features + cat_features]] + text_test_parts, axis=1)
print(f"TEXT_MODE={TEXT_MODE} | toplam feature sayısı: {X_train_f.shape[1]}")


model = LGBMClassifier(
    random_state=42,
    objective="multiclass",
    class_weight="balanced",
    n_jobs=-1,
    max_depth=-1,        
    min_split_gain=0.0,
    subsample_freq=1,
    importance_type="gain",
    device="cpu",
    verbose=-1,
)

param_dist = {
    "n_estimators": randint(200, 600),
    "num_leaves": randint(15, 128),
    "learning_rate": uniform(0.01, 0.29),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.6, 0.4),
    "min_child_samples": randint(5, 60),
    "reg_lambda": uniform(1, 9),
    "reg_alpha": uniform(0.0, 5.0),
}

# Random Search for best Param
search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=N_ITER,
    cv=TimeSeriesSplit(n_splits=4),
    n_jobs=1,
    scoring="neg_log_loss",
    random_state=42,
    verbose=1,
)

with mlflow.start_run(run_name="lightgbm_shap"):

    search.fit(X_train_f, y_train)

    if USE_CALIBRATION:
        final_model = CalibratedClassifierCV(
            estimator=clone(search.best_estimator_),
            method="sigmoid",
            cv=5,
        )
        final_model.fit(X_train_f, y_train)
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
    # Kalibrasyon kalitesi (Brier)
    brier = float(np.mean([brier_score_loss((y_test == k).astype(int), proba[:, k]) for k in [0, 1, 2]]))
    # Baseline: hep ONAY dogrulugu
    baseline_acc = float((y_test == 0).mean())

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
    mlflow.log_param("split_type", "time_based_80_20 + TimeSeriesSplit CV")
    mlflow.log_param("cutoff_date", str(cutoff))
    mlflow.log_param("text_mode", TEXT_MODE)
    mlflow.log_param("class_weight", "balanced (LGBMClassifier class_weight)")
    mlflow.log_param("calibration", USE_CALIBRATION)
    mlflow.log_param("n_train_claims", len(X_train_f))
    mlflow.log_param("n_test_claims", len(X_test_f))
    mlflow.log_param("n_features", X_train_f.shape[1])

    mlflow.log_metric("roc_auc_ovr_macro", roc)
    mlflow.log_metric("pr_auc_macro", pr_auc)
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("baseline_acc_all_onay", baseline_acc)
    mlflow.log_metric("precision_macro", precision)
    mlflow.log_metric("recall_macro", recall)
    mlflow.log_metric("brier_mean", brier)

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
    print("Baseline acc (hep ONAY):", round(baseline_acc, 3))
    print("ROC-AUC (ovr, macro):", round(roc, 3))
    print("PR-AUC  (macro)     :", round(pr_auc, 3))
    print("Accuracy            :", round(acc, 3))
    print("Precision (macro)   :", round(precision, 3))
    print("Recall (macro)      :", round(recall, 3))
    print("Brier (mean)        :", round(brier, 4))
    print("Confusion matrix (satır=gerçek, sütun=tahmin) [ONAY, MANUEL_ONAY, RED]:\n", cm)
    print("\nClassification report:\n", report)

    imp = pd.DataFrame({
        "feature": X_train_f.columns,
        "importance": search.best_estimator_.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    print("\n=== Feature importance (gain) — ilk 30 ===")
    print("NOT: gain, yuksek-kardinaliteli kolonlari abartir; gercek etkiyi ablation ile dogrula.")
    print(imp.head(30).to_string(index=False))
    mlflow.log_text(imp.to_csv(index=False), "feature_importance.csv")

    # SHAP gercek feature katkisi 
    if USE_SHAP:
        try:
            import shap
            _Xs = X_test_f.sample(min(2000, len(X_test_f)), random_state=42)   # her örnek yerine 2000 tane alınır
            _sv = shap.TreeExplainer(search.best_estimator_).shap_values(_Xs)  # ham agac alınır kalibreli hali değil
            # eski shap liste, yeni shap 3B dizi doner -> ikisini de listeye cevir
            _sv_list = _sv if isinstance(_sv, list) else [_sv[:, :, k] for k in range(_sv.shape[2])]
            _abs = np.mean([np.abs(v) for v in _sv_list], axis=0)
            shap_imp = (pd.DataFrame({"feature": _Xs.columns, "mean_abs_shap": _abs.mean(axis=0)})
                        .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
            print(f"\n=== SHAP importance (ortalama |SHAP|, {len(_Xs)} ornek) — ilk 20 ===")
            print("NOT: gain'in aksine gercek katkiyi olcer.")
            print(shap_imp.head(20).to_string(index=False))
            mlflow.log_text(shap_imp.to_csv(index=False), "shap_importance.csv")

            # Grafik icin kategorikleri koda cevir (renk gradyani sayisal ister)
            _Xp = _Xs.copy()
            for _c in _Xp.columns:
                if str(_Xp[_c].dtype) == "category":
                    _Xp[_c] = _Xp[_c].cat.codes
            # 3 sinif icin genel onem 
            shap.summary_plot(_sv_list, _Xp, plot_type="bar", class_names=class_names,
                              max_display=20, show=False)
            mlflow.log_figure(plt.gcf(), "shap_summary_bar.png")
            plt.close()
            # Sinif bazli beeswarm: yon + dagilim (RED=2, MANUEL_ONAY=1)
            for _k, _name in [(2, "RED"), (1, "MANUEL")]:
                shap.summary_plot(_sv_list[_k], _Xp, max_display=20, show=False)
                mlflow.log_figure(plt.gcf(), f"shap_beeswarm_{_name}.png")
                plt.close()
            print("SHAP grafikleri MLflow'a kaydedildi (summary_bar + beeswarm_RED/MANUEL).")
        except ImportError:
            print("UYARI: shap kurulu degil -> atlandi (pip install shap)")
        except Exception as e:
            print("UYARI: SHAP hesaplanamadi ->", e)
