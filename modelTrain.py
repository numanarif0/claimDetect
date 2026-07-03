import pandas as pd 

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
