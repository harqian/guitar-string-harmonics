import json, numpy as np, aup3, pluck_lib as P, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=json.load(open('survey.json'))
odd=[s for s in S if 'plucks' in s and len(s['plucks'])!=4]
print(len(odd),'tracks without exactly 4 plucks')
paths={}
import glob,os
for folder in range(1,7):
    for p in glob.glob(f'raw/folder{folder}/*.aup3'): paths[os.path.basename(p)[:-5].replace(' ','_')]=p
fig,axs=plt.subplots(len(odd),1,figsize=(18,2.2*len(odd)))
cache={}
for ax,s in zip(np.atleast_1d(axs),odd):
    path=paths[s['project']]
    if path not in cache: cache[path]={t['attrs']['name']:aup3.track_signal(t) for t in aup3.load_tracks(path)[1]}
    rate,x=cache[path][s['track']]
    frame=int(0.02*rate); n=len(x)//frame; env=np.abs(x[:n*frame]).reshape(n,frame).max(1)
    ax.plot(np.arange(n)*0.02,env,lw=0.5,color='k')
    for o in s['plucks']: ax.axvspan(o+0.1,o+3.1,color='g',alpha=0.25)
    for o in s['rejected']: ax.axvline(o,color='orange',ls='--',lw=0.8)
    ax.axhline(0.25*max(abs(x)),color='r',lw=0.5,ls=':'); ax.set_title(f"{s['project']} {s['track']}: {len(s['plucks'])} plucks, {len(s['rejected'])} rejected, ring dB {s['ring']}",fontsize=8)
fig.tight_layout(); fig.savefig('sanity/anomalies.png',dpi=55)
for s in odd: print(s['project'],s['track'],s['plucks'],s['rejected'],s['ring'])
