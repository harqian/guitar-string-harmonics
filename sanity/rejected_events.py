import glob, os, numpy as np, aup3, pluck_lib as P
rows=[]
for folder in range(1,7):
    for path in sorted(glob.glob(f'raw/folder{folder}/*.aup3')):
        project=os.path.basename(path)[:-5].replace(' ','_')
        for track in aup3.load_tracks(path)[1]:
            rate,x=aup3.track_signal(track); kept,rej,peak=P.find_plucks(x,rate)
            for r in rej:
                s=int((r['onset']+0.3)*rate); seg=x[s:s+rate].astype(float)
                # tonality: strongest fft line vs median in 0.3-1.3 s
                spec=np.abs(np.fft.rfft(seg*np.hanning(len(seg))))**2; tonal=10*np.log10(spec.max()/np.median(spec))
                rows.append((project,track['attrs']['name'],round(r['onset'],2),round(r['peak']/peak,2),round(r['ring_snr_db'],1),round(tonal,0)))
rows.sort(key=lambda r:-r[4])
for r in rows: print(r)
