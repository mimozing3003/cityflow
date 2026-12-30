import numpy as np
def features(h):
    assert h.shape[1:]==(30,2)
    v=np.diff(h,axis=1,prepend=h[:,:1])*10
    v[:,0]=v[:,1]
    speed=np.linalg.norm(v,axis=2)
    theta=np.arctan2(v[:,:,1],v[:,:,0])
    c,s=np.cos(theta[:,-1]),np.sin(theta[:,-1])
    rotation=np.stack([np.stack([c,-s],1),np.stack([s,c],1)],1)
    body=v@rotation
    a=np.diff(speed,axis=1,prepend=speed[:,:1])*10
    lag=np.maximum(np.arange(30)-5,0)
    filtered=(speed-speed[:,lag])*10/np.maximum(1,np.arange(30)-lag)
    delta=np.diff(theta,axis=1,prepend=theta[:,:1])
    yaw=np.arctan2(np.sin(delta),np.cos(delta))*10
    yaw[:,1:][np.minimum(speed[:,1:],speed[:,:-1])<.4]=0
    jerk=np.diff(a,axis=1,prepend=a[:,:1])*10
    x=np.dstack((body,speed,a,filtered,yaw,yaw/np.maximum(speed,.1),jerk))
    return x.reshape(len(x),240),speed[:,-1:],filtered[:,-1:],rotation

t=np.arange(1,31)[None,:]/10
def bounds(v):
    return np.maximum(0,v*t-4*t*t),np.minimum(45*t,v*t+2*t*t)

def constrain(path,v):
    low,high=bounds(v)
    x=np.clip(np.maximum.accumulate(path[:,:,0],axis=1),low,high)
    x=np.maximum.accumulate(x,axis=1)  # A falling lower bound can undo the first pass.
    limit=.5+.0225*x*x
    y=np.clip(path[:,:,1],-limit,limit)
    result=np.stack([x,y],2)
    result[v[:,0]<=.4]=0
    return result

def audit(path,v):
    x,y=path.transpose(2,0,1)
    lo,hi=bounds(v)
    bad=(x<lo-1e-7)|(x>hi+1e-7)|(np.abs(y)>.5+.0225*x*x+1e-7)|(np.diff(x,axis=1,prepend=0)<-1e-7)
    return np.where(v[:,0]<=.4,np.abs(path).max(axis=(1,2))>1e-7,bad.any(1))
