"""Two-dimensional neural inverse-CDF pilot inspired by Gao et al., PRD 101, 076002. Run with Python, NumPy and SciPy."""
from pathlib import Path
import json
import numpy as np

OUT = Path.cwd()
M, G, alpha, GF, sw = 91.188, 2.4414, 1/132.507, 1.16639e-5, .222246
v, a = -.5+2*sw, -.5
K = np.sqrt(2)*GF*M*M/(4*np.pi*alpha)
C = 2*np.pi*alpha**2/4*3.894e8
N = 10000

def coefficients(e):
    s = e**2
    d = (s-M*M)**2+(M*G)**2
    x = K*s*(s-M*M)/d
    z = (K*s)**2/d
    return 1+2*v*v*x+(a*a+v*v)**2*z, 4*a*a*x+8*(a*v)**2*z

def density(e,c):
    u,b = coefficients(e)
    return C/e**2*(u*(1+c*c)+b*c)

def sigma(e):
    return C/e**2*(8/3)*coefficients(e)[0]

def odd(e):
    return C/e**2*coefficients(e)[1]

def draw(grid,n,rng):
    ix = rng.integers(grid.shape[1]-1,size=(2,n))
    width = np.take_along_axis(np.diff(grid),ix,axis=1)
    points = np.take_along_axis(grid,ix,axis=1)+width*rng.random((2,n))
    w = density(*points)*np.prod(width*(grid.shape[1]-1),axis=0)
    return points,w,ix

def train(grid,rng):
    k = grid.shape[1]-1
    for _ in range(8):
        _,w,ix = draw(grid,5000,rng)
        for j in range(2):
            score = np.bincount(ix[j],weights=w*w,minlength=k)/np.maximum(1,np.bincount(ix[j],minlength=k))
            smooth = np.convolve(np.pad(score,1,mode="edge"),[.25,.5,.25],"valid")
            p = smooth/smooth.sum()
            importance = ((1-p)/(-np.log(p)))**1.5
            cum = np.r_[0,np.cumsum(importance)]
            grid[j] = np.interp(np.linspace(0,cum[-1],k+1),cum,grid[j])
    return grid

def envelope(grid):
    # Split energy cells for interval arithmetic. Angular convexity puts
    # the maximum at an endpoint. Bound each signed term separately.
    maximum = 0.
    widths = np.diff(grid[1])
    for lo,hi in zip(grid[0][:-1],grid[0][1:]):
        edges = np.linspace(lo,hi,int(np.ceil((hi-lo)/.05))+1)**2
        l,h = edges[:-1,None],edges[1:,None]
        dl,dh = l-M*M,h-M*M
        dmin = np.maximum(0,np.maximum(dl,-dh))**2+(M*G)**2
        for c in (grid[1][:-1],grid[1][1:]):
            t = 1+c*c
            b = K*(2*v*v*t+4*a*a*c)
            z = K*K*((a*a+v*v)**2*t+8*(a*v)**2*c)
            upper = C*(t/l+(np.maximum(0,np.maximum(b*dl,b*dh))+np.maximum(z,0)*h)/dmin)
            maximum = max(maximum,(upper*widths*(hi-lo)*(len(widths)**2)).max())
    return maximum*(1+1e-12)

def generate(grid,rng):
    bound = envelope(grid)
    blocks,first = [],[]
    calls = accepted = 0
    while accepted < N:
        points,w,_ = draw(grid,min(8192,N-accepted),rng)
        assert np.all((w>=0)&(w<=bound))
        if calls<N:
            first.extend(w[:N-calls])
        keep = rng.random(len(w))*bound<w
        blocks.append(points[:,keep])
        accepted += keep.sum()
        calls += len(w)
    return np.concatenate(blocks,axis=1),dict(calls=calls,integral=np.mean(first),se=np.std(first,ddof=1)/np.sqrt(N),bound=bound)


from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import chisquare
from scipy.integrate import quad
from time import perf_counter
import sys

def neural_test(seed, conditional):
    start = perf_counter()
    rng = np.random.default_rng(seed)
    ne, nc = 200, 10
    ee, cc = np.linspace(10,200,ne+1), np.linspace(-1,1,nc+1)
    de, dc = ee[1]-ee[0], cc[1]-cc[0]
    # Twenty uniform training points in each equal-area cell.
    e = ee[:-1,None,None]+de*rng.random((ne,nc,20))
    c = cc[None,:-1,None]+dc*rng.random((ne,nc,20))
    mass = density(e,c).mean(axis=2)
    mass /= mass.sum()
    pe = mass.sum(axis=1)
    if conditional:
        # A shared one-hidden-layer network parameterizes each angular CDF.
        center = (ee[1:]+ee[:-1])/2
        x = np.column_stack([(center-100)/100,np.arctan((center-M)/G),np.ones(ne)])
        nh = 8
        def predict(params):
            h = np.tanh(x@params[:3*nh].reshape(3,nh))
            design = np.column_stack([h,np.ones(ne)])
            weights = params[3*nh:].reshape(nh+1,nc)
            return h, design, weights, softmax(design@weights,axis=1)
        def objective(params):
            h, design, weights, p = predict(params)
            residual = pe[:,None]*p-mass
            grad1 = x.T@((residual@weights[:-1].T)*(1-h*h))
            grad2 = design.T@residual
            return -np.sum(mass*np.log(p)),np.r_[grad1.ravel(),grad2.ravel()]
        fit = minimize(objective, rng.normal(0,.2,3*nh+(nh+1)*nc),jac=True,
                       method='L-BFGS-B',options={'maxiter':100,'ftol':1e-10})
        prob = pe[:,None]*predict(fit.x)[-1]
    else:
        prob = pe[:,None]*mass.sum(axis=0)
    # Certified cellwise density bounds; use one global rejection constant.
    s = np.linspace(ee[:-1],ee[1:],21).T**2
    l,h = s[:,:-1,None],s[:,1:,None]
    dl,dh = l-M*M,h-M*M
    denom = np.maximum(0,np.maximum(dl,-dh))**2+(M*G)**2
    upper = np.zeros((ne,nc))
    for angle in (cc[:-1],cc[1:]):
        t = 1+angle**2
        b = K*(2*v*v*t+4*a*a*angle)
        z = K*K*((a*a+v*v)**2*t+8*(a*v)**2*angle)
        limit = C*(t/l+(np.maximum(0,np.maximum(b*dl,b*dh))+np.maximum(z,0)*h)/denom)
        upper = np.maximum(upper,limit.max(axis=1))
    bound = np.max(upper*de*dc/prob)*(1+1e-12)
    kept = calls = 0
    blocks = []
    while kept<N:
        count = min(8192,N-kept)
        i,j = np.unravel_index(rng.choice(ne*nc,count,p=prob.ravel()),prob.shape)
        e = ee[i]+de*rng.random(count)
        c = cc[j]+dc*rng.random(count)
        w = density(e,c)*de*dc/prob[i,j]
        assert np.all((0<=w)&(w<=bound))
        mask = rng.random(count)*bound<w
        blocks.append(np.array([e[mask],c[mask]]))
        kept += mask.sum()
        calls += count
    return np.concatenate(blocks,axis=1), calls, perf_counter()-start

if __name__=='__main__':
    for mode in ['VEGAS','Independent','Neural']:
        rows=[]; samples=[]
        for seed in range(143,153):
            if mode=='VEGAS':
                start=perf_counter()
                rng=np.random.default_rng(seed)
                grid=train(np.array([np.linspace(10,200,41),np.linspace(-1,1,41)]),rng)
                pts,res=generate(grid,rng)
                calls=res['calls']; elapsed=perf_counter()-start
            else:
                pts,calls,elapsed=neural_test(seed,mode=='Neural')
            rows.append([calls,N/calls,elapsed]);samples.append(pts)
        eb=[10,40,80,89,93,100,200]; cb=np.linspace(-1,1,5)
        expected=np.array([[quad(lambda e:C/e**2*(coefficients(e)[0]*(y-x+(y**3-x**3)/3)+coefficients(e)[1]*(y*y-x*x)/2),lo,hi)[0] for x,y in zip(cb,cb[1:])] for lo,hi in zip(eb,eb[1:])])
        observed=np.histogram2d(*np.concatenate(samples,axis=1),bins=(eb,cb))[0]
        print(mode,np.mean(rows,axis=0),'p=',chisquare(observed.ravel(),(expected/expected.sum()*observed.sum()).ravel()).pvalue)
