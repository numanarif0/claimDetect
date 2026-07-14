import argparse
import time
import pandas as pd
parser=argparse.ArgumentParser()
parser.add_argument("--speed",type=float,default=0.10)
parser.add_argument("--file",default="claim_inference_snapshot.csv")
a=parser.parse_args()
df=pd.read_csv(a.file,encoding="utf-8-sig").sort_values("stream_sequence")
print(f"Stream başladı. Toplam claim: {len(df)}")
for _,r in df.iterrows():
    print(f"[{r.stream_arrival_time}] event={r.stream_event_id} claim={r.sq_claim_id} dealer={r.rf_org_unit_id} lines={r.n_lines}")
    # Buraya model.predict(...) eklenebilir.
    time.sleep(a.speed)
print("Stream tamamlandı.")
