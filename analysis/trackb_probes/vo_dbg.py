import pickle, numpy as np, pandas as pd, cv2
R="/scratch/pa2753/f1"
VO=pickle.load(open("vo_yaw_0.4.pkl","rb")); tr=pd.read_csv(f"{R}/data/train.csv").set_index("clip_id")
tel=pd.read_csv(f"{R}/data/train_telemetry.csv",usecols=["clip_id","t_s","heading_deg"])
for cid in list(VO)[:3]:
    g=tel[tel.clip_id==cid]; h=np.unwrap(np.deg2rad(g.heading_deg.to_numpy())); t=g.t_s.to_numpy()
    cap=cv2.VideoCapture(f"{R}/data/train/{cid}.mp4"); sift=cv2.SIFT_create(1500); bf=cv2.BFMatcher()
    m=np.zeros((540,960),np.uint8); m[38:254]=255; prev=None; i=0; rows=[]
    while cap.grab():
        if i%5==0:
            _,fr=cap.retrieve(); gr=cv2.cvtColor(cv2.resize(fr,(960,540)),cv2.COLOR_BGR2GRAY); kp,de=sift.detectAndCompute(gr,m)
            if prev is not None:
                ms=[a for a,b in (x for x in bf.knnMatch(prev[1],de,k=2) if len(x)==2) if a.distance<.75*b.distance]
                p0=np.float32([prev[0][a.queryIdx].pt for a in ms]); p1=np.float32([kp[a.trainIdx].pt for a in ms])
                d=p1-p0; mv=np.linalg.norm(d,axis=1)>=0.4
                dx=np.median(d[mv,0]) if mv.sum()>5 else np.nan
                tru=np.interp(i*.02,t,h)-np.interp(i*.02-.1,t,h)
                rows.append((dx/(tr.at[cid,"focal_px"]*.5), tru))
            prev=(kp,de)
        i+=1
    a=np.array(rows); a=a[np.isfinite(a).all(1)]; v=VO[cid]; ok=np.isfinite(v[:,1])
    tv=np.interp(v[ok,0],t,h)-np.interp(v[ok,0]-.1,t,h)
    print(cid, "median-dx corr %.3f slope %.3f | VO corr %.3f"%(np.corrcoef(a[:,0],a[:,1])[0,1], np.polyfit(a[:,1],a[:,0],1)[0], np.corrcoef(v[ok,1],tv)[0,1]), flush=True)
