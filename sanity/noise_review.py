import glob, os, random, numpy as np, aup3, pluck_lib as P, build_tables as T, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=T.load_records(); T.enrich(R); T.mark_retriggers(R)
U=[r for r in R if r.get('usable')]
weak=sorted([r for r in U if r['bursts']],key=lambda r:max(b['bin_fraction'] for b in r['bursts']))
random.seed(1)
picks=[('weakest flagged',r) for r in weak[:4]]+[('median flagged',r) for r in weak[len(weak)//2:len(weak)//2+2]]+[('clean',r) for r in random.sample([r for r in U if not r['noisy']],6)]
paths={os.path.basename(p)[:-5].replace(' ','_'):p for p in glob.glob('raw/folder*/*.aup3')}
fig,axs=plt.subplots(3,4,figsize=(22,12)); cache={}
for ax,(label,r) in zip(axs.ravel(),picks):
    p=paths[r['project']]
    if p not in cache: cache[p]={t['attrs']['name']:aup3.track_signal(t) for t in aup3.load_tracks(p)[1]}
    rate,x=cache[p][r['track']]; a,b=P.window_samples(r['onset'],rate); w=x[a:b].astype(float)
    n=1+(len(w)-2048)//512; idx=np.arange(2048)[None,:]+512*np.arange(n)[:,None]
    S=10*np.log10(np.abs(np.fft.rfft(w[idx]*np.hanning(2049)[:-1],axis=1))**2+1e-20); f=np.fft.rfftfreq(2048,1/rate); t=(np.arange(n)*512+1024)/rate
    ax.pcolormesh(t,f[f<=8000],S[:,f<=8000].T,vmin=S.max()-100,vmax=S.max(),cmap='magma',shading='auto',rasterized=True)
    for bu in r['bursts']: ax.axvline(bu['time'],color='c',lw=0.8,alpha=0.7)
    ax.set_title(f"{label}: {r['project']} {r['track']} p{r['pluck']} {[round(b['bin_fraction'],2) for b in r['bursts']]}",fontsize=8)
fig.savefig('sanity/noise_review.png',dpi=55,bbox_inches='tight')
