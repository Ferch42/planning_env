import statistics as st, sys
from multiprocessing import Pool
from forja.clean.experiments import job_A
from forja.clean.world import GOALS, points, Params
size=int(sys.argv[1]); Ns=[int(x) for x in sys.argv[2].split(',')]
jobs=[(size,N,s,g) for N in Ns for s in range(10) for g in GOALS]
with Pool(3) as p: rows=p.map(job_A, jobs)
X=size*size
print('grid',size,'cells',X,'max points',len(points(Params(size=size))))
for N in Ns:
    R=[r for r in rows if r['N']==N]
    m=lambda f: st.median(f(r) for r in R)
    h=m(lambda r:r['hknp']['expanded']+r['hknp']['nav']); f=m(lambda r:r['flat']['expanded'])
    print(f"N={N:3d} eventos={100*(N+1)/X:4.1f}%  hknp busca={m(lambda r:r['hknp']['expanded']):7.0f} rotas={m(lambda r:r['hknp']['nav']):7.0f} total={h:7.0f}  plana={f:7.0f}  plana/celulas={f/X:5.1f}  vantagem={f/h:4.1f}x")
