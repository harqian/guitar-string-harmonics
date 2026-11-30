import numpy as np, aup3, pluck_lib as P, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
source,tracks=aup3.load_tracks('raw/folder5/ej16 1.aup3')
cases=[('Audio 1',1),('Audio 1',3),('Audio 2',4),('Audio 2',1)]
fig,axs=plt.subplots(3,4,figsize=(22,12),gridspec_kw={'height_ratios':[3,3,1.2]})
for column,(name,pluck) in enumerate(cases):
    track=[t for t in tracks if t['attrs']['name']==name][0]
    rate,x=aup3.track_signal(track); kept,_,_=P.find_plucks(x,rate)
    a,b=P.window_samples(kept[pluck-1]['onset'],rate); w=x[a:b].astype(float)
    win=np.hanning(P.NOISE_FRAME+1)[:-1]; n=1+(len(w)-P.NOISE_FRAME)//P.NOISE_HOP
    idx=np.arange(P.NOISE_FRAME)[None,:]+P.NOISE_HOP*np.arange(n)[:,None]
    S=np.fft.rfft(w[idx]*win,axis=1); db=10*np.log10(np.abs(S)**2+1e-20); f=np.fft.rfftfreq(P.NOISE_FRAME,1/rate)
    t=(np.arange(n)*P.NOISE_HOP+P.NOISE_FRAME/2)/rate
    m=(f>=300)&(f<=16000)
    base=median_filter(db[:,m],size=(P.NOISE_BASELINE_FRAMES,1),mode='nearest'); rise=db[:,m]-base
    ax=axs[0,column]; ax.pcolormesh(t,f[f<=8000],db[:,f<=8000].T,vmin=db.max()-100,vmax=db.max(),cmap='magma',shading='auto',rasterized=True); ax.set_title(f'{name} pluck {pluck}: spectrogram 0-8 kHz')
    ax=axs[1,column]; ax.pcolormesh(t,f[m],np.clip(rise.T,-10,20),cmap='RdBu_r',vmin=-20,vmax=20,shading='auto',rasterized=True); ax.set_title('rise above own running median (dB)'); ax.set_yscale('log')
    ax=axs[2,column]; ax.plot(t,(rise>=6).mean(1)); ax.axhline(0.30,color='r',ls='--'); ax.set_ylim(0,0.8); ax.set_title('fraction of bins risen >= 6 dB')
fig.savefig('sanity/noise_view_ej16_1.png',dpi=60,bbox_inches='tight')
