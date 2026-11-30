import numpy as np, csv, os, aup3, pluck_lib as P
def spec32(samples,N=131072):
    x=np.asarray(samples,dtype=np.float32)
    w=(0.5-0.5*np.cos(2*np.pi*np.arange(N)/N)).astype(np.float32)
    wss=np.float64(w.sum(dtype=np.float32)); 
    wss=4.0/(wss*wss)
    half=N//2; tot=np.zeros(half,dtype=np.float32); blocks=0; s=0
    while s+N<=len(x):
        X=np.fft.rfft((w*x[s:s+N]).astype(np.float32))
        p=(X.real.astype(np.float32)**2+X.imag.astype(np.float32)**2)[:half]
        tot+=p; s+=half; blocks+=1
    lv=10*np.log10(tot.astype(np.float64)*(wss/blocks))
    return lv[1:half]
rows=list(csv.DictReader(open('truth/pluck_spectra_audacity/pluck_index.csv')))
have=set(os.listdir('truth/pluck_spectra_audacity/spectra'))
cache={}; out=[]
for r in rows[:60]:
    if r['file'] not in have: continue
    project=r['project']; path=f"raw/folder{1 if project.startswith('ej10') else 5}/{project[:4]} {project[5:]}.aup3"
    if not os.path.exists(path): continue
    if path not in cache: cache[path]={t['attrs']['name']:aup3.track_signal(t) for t in aup3.load_tracks(path)[1]}
    rate,x=cache[path][r['track']]
    a=int(np.floor(float(r['window_start_s'])*rate+0.5)); b=a+132300
    t=np.loadtxt('truth/pluck_spectra_audacity/spectra/'+r['file'],skiprows=1)
    m=t[:,0]<20000; big=m&(t[:,1]>t[:,1].max()-60)
    for name,db in (('f64',P.audacity_spectrum(x[a:b])),('f32',spec32(x[a:b]))):
        out.append((name,np.abs(t[big,1]-db[big]).max()))
import collections
d=collections.defaultdict(list)
for n,v in out: d[n].append(v)
for n,v in d.items(): print(n,'median worst',np.median(v),'max',max(v))
