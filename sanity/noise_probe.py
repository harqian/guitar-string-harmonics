import sys, numpy as np, aup3, pluck_lib as P
# known cases from the 11/19 spectrogram review of ej16_1: bursts around 1.0/1.3/1.6 s (A1 p1), 1.5 s (A1 p3), 1.0 s (A2 p4)
source,tracks=aup3.load_tracks('raw/folder5/ej16 1.aup3')
for track in tracks:
    rate,x=aup3.track_signal(track)
    kept,rej,peak=P.find_plucks(x,rate)
    for i,k in enumerate(kept,1):
        a,b=P.window_samples(k['onset'],rate)
        ev,frac,rise=P.noise_bursts(x[a:b],rate)
        print(track['attrs']['name'],'pluck',i,'bursts',[(round(e['time'],2),round(e['median_rise_db'],1),round(e['bin_fraction'],2)) for e in ev],'max frac',round(float(frac.max()),2),'median frac',round(float(np.median(frac)),3))
