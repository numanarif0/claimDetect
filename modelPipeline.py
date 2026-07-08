import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder , StandardScaler
from sklearn.model_selection import GridSearchCV ,RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score , accuracy_score , average_precision_score , confusion_matrix , ConfusionMatrixDisplay ,classification_report ,precision_score , recall_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
import mlflow
import matplotlib.pyplot as plt
from scipy.stats import randint


mlflow.set_experiment("Warranty_Ai")

DATA_PATH = "warranty_company_synthetic.csv"

BAD_STATUSES = ["MANUEL ONAY", "RED"]                      

VAGUE_KEYWORDS = ["DİĞER", "GENEL", "KONTROL", "MUHTELİF"]  

SYS_KW = {   
    "KLIMA":       ["KLIMA","KALORIFER","SOGUT","KOKU","KOMPRESOR","KONDANSER","POLEN","KURUTUCU"],
    "FREN":        ["FREN","BALATA","DISK","KALIPER","ABS"],
    "ELEKTRIK":    ["MARS","ARIZA LAMBASI","FAR","AKU","ALTERNATOR","SIGORTA","KABLO","GOSTERGE"],
    "SANZIMAN":    ["VITES","SANZIMAN","DEBRIYAJ","VOLAN","KAVRAMA"],
    "SUSPANSIYON": ["DIREKSIYON","TIKIRTI","AMORTISOR","SALINCAK","ROT","RULMAN","YAY"],
    "MOTOR":       ["EKSANTRIK","ZAMANLAMA","SUBAP","SUPAP","CONTA","KRANK","SILINDIR","HARARET","DUMAN","YAG","MOTOR"],
}

TR = str.maketrans("İIĞŞÇÖÜ", "IIGSCOU")

def norm(t):
    return str(t).upper().translate(TR)


def find_system(text):
    m = norm(text)
    for sistem, kelimeler in SYS_KW.items():
        if any(k in m for k in kelimeler):
            return sistem
    return "BILINMIYOR"

df = pd.read_csv(DATA_PATH,encoding="utf-8-sig")

df["is_bad"] = df["cd_claim_status_description"].isin(BAD_STATUSES).astype(int)

df["is_part"] = (df["cd_line_type"]==4).astype(int)
df["is_labor"] = (df["cd_line_type"]==3).astype(int)

claim_df = df.groupby("sq_claim_id").agg(
    is_bad         = ("is_bad", "first"),
    dealer_id      = ("rf_org_unit_id", "first"),
    wo_open_date   = ("wo_open_date", "first"),
    reg_date       = ("dt_registration_date", "first"),
    vehicle_group  = ("cd_vehicle_group", "first"),
    model          = ("cd_model", "first"),
    model_year     = ("cd_model_year", "first"),
    claim_type     = ("cd_claim_type", "first"),
    n_lines        = ("sq_claim_id", "size"),
    n_parts        = ("is_part", "sum"),
    n_labor        = ("is_labor", "sum"),
    n_details      = ("sq_work_order_detail_id", "nunique"),
    warranty_share = ("wld_bl_warranty", "mean"),
).reset_index()


claim_df["wo_open_date"] = pd.to_datetime(claim_df["wo_open_date"])
claim_df["reg_date"] = pd.to_datetime(claim_df["reg_date"])
claim_df["reg_delay_days"] = (claim_df["reg_date"]-claim_df["wo_open_date"]).dt.days

desc_df = df.groupby(
    "sq_claim_id")["wo_ch_line_desc"].first().reset_index()

claim_df = claim_df.merge(
    desc_df,how="left",on="sq_claim_id")


claim_df["is_dirty_desc"] = (
    claim_df["wo_ch_line_desc"]
    .astype(str)
    .str.upper()
    .str.contains("|".join(VAGUE_KEYWORDS), na=False)
).astype(int)

claim_df =  claim_df.sort_values("reg_date").reset_index(drop=True)

grp = claim_df.groupby("dealer_id")["is_bad"]
prior_sum = grp.cumsum() - claim_df["is_bad"]
prior_cnt = grp.cumcount()

claim_df["dealer_prior_bad_rate"] = prior_sum / prior_cnt
claim_df["dealer_prior_bad_count"] = prior_cnt

claim_df["dealer_prior_bad_rate"] =  claim_df["dealer_prior_bad_rate"].fillna(claim_df["is_bad"].mean())

texts = df.groupby("sq_claim_id").agg(
    ccc = ("ccc_desc", "first"),
    wcc = ("wcc_desc", "first"),
).reset_index()


texts["ccc_system"] = texts["ccc"].apply(find_system)
texts["wcc_system"] = texts["wcc"].apply(find_system)

texts["ccc_wcc_mismatch"] = (
    (texts["ccc_system"] != "BILINMIYOR") &
    (texts["wcc_system"] != "BILINMIYOR") &
    (texts["ccc_system"] != texts["wcc_system"])
).astype(int)

claim_df = claim_df.merge(texts[["sq_claim_id","ccc_wcc_mismatch"]], on="sq_claim_id", how="left")

line_desc_df = df.groupby("sq_claim_id")["wo_ch_line_desc"].apply(
    lambda s : " ".join(s.dropna().astype(str).unique())
).reset_index(name="claim_line_desc")

claim_df = claim_df.merge(line_desc_df,on="sq_claim_id",how="left")

claim_df["claim_line_desc"] = claim_df["claim_line_desc"].fillna("")

line_desc_features = ["claim_line_desc"]

num_features = ["reg_delay_days", "is_dirty_desc", "dealer_prior_bad_rate", "dealer_prior_bad_count",
                "n_lines", "n_parts", "n_labor", "n_details", "warranty_share", "ccc_wcc_mismatch"]

cat_features = ["vehicle_group", "claim_type", "model", "model_year"]


X = claim_df[num_features+cat_features + line_desc_features]
y = claim_df["is_bad"]

#bunu split önüne atılcak
prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat_features),
                          ("num",SimpleImputer(strategy="median"),num_features),
                          ("txt", TfidfVectorizer(max_features=200, min_df=5), "claim_line_desc"),])

pipe = Pipeline(steps=[
    ("prep" , prep),
    ("model" , RandomForestClassifier(random_state =42, class_weight="balanced")),
])
param_dist = {
    "model__n_estimators": randint(200,500),
    "model__max_depth": [8, 12, 20, None],
    "model__min_samples_leaf": randint(1,60),    
    "model__max_features": ["sqrt", 0.5, 0.8],  
}

X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42, stratify=y)

#cutoff = claim_df["reg_date"].quantile(0.8)
#train_mask = claim_df["reg_date"] <= cutoff
#X_train, y_train = X[train_mask], y[train_mask]
#X_test,  y_test  = X[~train_mask], y[~train_mask]

print("=== uni-AUC (train) — hangi feature sinyal tasiyor? ===")
for c in num_features:
    vals = X_train[c].fillna(X_train[c].median())     
    a = roc_auc_score(y_train, vals)
    print(f"  {c:28s} {round(max(a, 1 - a), 3)}")
print("(0.5=sinyal yok | >0.55 anlamli | >0.6 iyi)\n")



search = RandomizedSearchCV(pipe,param_dist,n_iter=25,cv=4,n_jobs=-1,scoring="average_precision",random_state=42)



with mlflow.start_run(run_name="random_forest_baseline"):

    search.fit(X_train,y_train)

    proba = search.predict_proba(X_test)[:, 1]

    print("esik   precision  recall")
    select_threshold = 0.5
    selected = False
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        pred_t = (proba >= t).astype(int)
        p = precision_score(y_test, pred_t, zero_division=0)
        r = recall_score(y_test, pred_t)
        print(f"{t:<6} {p:.3f}      {r:.3f}")
        if not selected and p >= 0.70:
            select_threshold = t
            selected = True
    print("secilen esik:", select_threshold)


    roc    = roc_auc_score(y_test, proba)
    pr_auc = average_precision_score(y_test, proba)   
    y_pred = (proba >= select_threshold).astype(int)
    acc    = accuracy_score(y_test, y_pred)            
    cm     = confusion_matrix(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)

    mlflow.log_params(search.best_params_)
    mlflow.log_metric("roc_auc", roc)
    mlflow.log_metric("pr_auc",  pr_auc)
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("precision",precision)
    mlflow.log_metric("recall", recall_score(y_test, y_pred))
    mlflow.log_param("select_threshold", select_threshold)

    fig, ax = plt.subplots()
    ConfusionMatrixDisplay(cm, display_labels=["good", "bad"]).plot(ax=ax, cmap="Blues")
    mlflow.log_figure(fig, "confusion_matrix.png")
    plt.close(fig)

    mlflow.log_text(classification_report(y_test, y_pred), "classification_report.txt")

    mlflow.sklearn.log_model(sk_model=search.best_estimator_,name="warranty_risk_model",serialization_format="cloudpickle")

    print("ROC-AUC:", round(roc, 3))
    print("PR-AUC :", round(pr_auc, 3), " (baz oran", round(y_test.mean(), 3), ")")
    print("Confusion matrix:\n", cm)