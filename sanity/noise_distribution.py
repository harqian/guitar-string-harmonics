import glob, os, json, numpy as np, aup3, pluck_lib as P
SETS={1:'ej10',2:'ej11',3:'ej12',4:'ej13',5:'ej16',6:'nb'}
rows=[]
for folder,setname in SETS.items():
    for path in sorted(glob.glob(f'raw/folder{folder}/*.aup3')):
        project=os.path.basename(path)[:-5].replace(' ','_')
        for track in aup3.load_tracks(path)[1]:
            rate,x=aup3.track_signal(track); kept,_,_=P.find_plucks(x,rate)
            for i,k in enumerate(kept,1):
                a,b=P.window_samples(k['onset'],rate)
                if b>len(x): continue
                ev,widest,strong=P.noise_bursts(x[a:b],rate)
                rows.append((setname,project,track['attrs']['name'],i,float(widest.max()),len(ev)))
    print(setname,'done',flush=True)
json.dump(rows,open('sanity/noise_distribution.json','w'))
m=np.array([r[4] for r in rows]); print(len(m)); print(np.percentile(m,[5,25,50,75,90,95,99]).round(3))
print(np.histogram(m,bins=[0,.1,.15,.2,.25,.3,.35,.4,.5,.7,1.0]))
