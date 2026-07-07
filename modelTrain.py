import pandas as pd 
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder , StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

df = pd.read_csv("warranty_company_synthetic.csv",encoding="utf-8-sig")

df["is_bad"] = df["cd_claim_status_description"].isin(["MANUEL ONAY","RED"]).astype(int)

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
    .str.contains("DİĞER|GENEL|KONTROL|MUHTELİF", na=False)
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

TR = str.maketrans("İIĞŞÇÖÜ", "IIGSCOU")
def norm(t):
    return str(t).upper().translate(TR)

SYS_KW = {
    "KLIMA":       ["KLIMA","KALORIFER","SOGUT","KOKU","KOMPRESOR","KONDANSER","POLEN","KURUTUCU"],
    "FREN":        ["FREN","BALATA","DISK","KALIPER","ABS"],
    "ELEKTRIK":    ["MARS","ARIZA LAMBASI","FAR","AKU","ALTERNATOR","SIGORTA","KABLO","GOSTERGE"],
    "SANZIMAN":    ["VITES","SANZIMAN","DEBRIYAJ","VOLAN","KAVRAMA"],
    "SUSPANSIYON": ["DIREKSIYON","TIKIRTI","AMORTISOR","SALINCAK","ROT","RULMAN","YAY"],
    "MOTOR":       ["EKSANTRIK","ZAMANLAMA","SUBAP","SUPAP","CONTA","KRANK","SILINDIR","HARARET","DUMAN","YAG","MOTOR"],
}
def find_system(text):
    m = norm(text)
    for sistem, kelimeler in SYS_KW.items():
        if any(k in m for k in kelimeler):
            return sistem
    return "BILINMIYOR"

texts["ccc_system"] = texts["ccc"].apply(find_system)
texts["wcc_system"] = texts["wcc"].apply(find_system)

texts["ccc_wcc_mismatch"] = (
    (texts["ccc_system"] != "BILINMIYOR") &
    (texts["wcc_system"] != "BILINMIYOR") &
    (texts["ccc_system"] != texts["wcc_system"])
).astype(int)

claim_df = claim_df.merge(texts[["sq_claim_id","ccc_wcc_mismatch"]], on="sq_claim_id", how="left")

num_features = ["reg_delay_days", "is_dirty_desc", "dealer_prior_bad_rate", "dealer_prior_bad_count",
                "n_lines", "n_parts", "n_labor", "n_details", "warranty_share", "ccc_wcc_mismatch"]

cat_features = ["vehicle_group", "claim_type", "model", "model_year"]   


X = claim_df[num_features+cat_features]
y = claim_df["is_bad"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat_features),
                                   ("num","passthrough",num_features)])
pipe = Pipeline(steps=[
    ("prep" , prep),
    ("model" , RandomForestClassifier(random_state =42, class_weight="balanced")),
])

param_grid = {
    "model__max_depth" : [10,20,None],
    "model__n_estimators" : [200,400],
}

grid = GridSearchCV(pipe,param_grid=param_grid,cv=4,n_jobs=-1,scoring="average_precision")

grid.fit(X_train,y_train)

print("En iyi parametreler:", grid.best_params_)
y_pred = grid.predict(X_test)

roc_auc_score = roc_auc_score(y_test,y_pred)
print(roc_auc_score)