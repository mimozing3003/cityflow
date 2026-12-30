"""Forecast from up to 12 s of positions plus the surrounding tracks."""
from braking import forecast, models, np, Path, constrain, t


def lead_state(xy, cars):
    # Use the recent direction of travel, rejecting opposing and crossing traffic.
    direction = xy[-1]-xy[-4]
    length = np.linalg.norm(direction)
    if length < .12:
        return None
    u = direction/length
    normal = np.array([-u[1],u[0]])
    offset = cars[-1,:,:2]-xy[-1]
    gap = offset@u
    vel = (cars[-1,:,:2]-cars[-4,:,:2])/.3
    along = vel@u
    valid = (gap>3)&(gap<65)&(abs(offset@normal)<1.85)&(along>=-.3)&(abs(vel@normal)<2)
    if not valid.any():
        return None
    k = np.argmin(np.where(valid,gap,np.inf))
    old = (cars[-4,k,:2]-cars[-7,k,:2])@u/.3
    return gap[k],max(0,along[k]),np.clip((along[k]-old)/.3,-7,0)


def predict_scene(xy,cars,*weights):
    prior = forecast(xy[None,-30:],*weights)
    speeds = np.linalg.norm(np.diff(xy,axis=0),axis=1)*10
    v = speeds[-1]
    speed = np.array([[v]])
    path = prior[-1].copy()
    accel = (v-speeds[-5])/.4
    # A recent cruising speed helps distinguish urban launches from highway restarts.
    peak = np.percentile(speeds,95)
    if v>.4 and accel>1 and speeds[-2]<v and peak>10:
        a = min(4,accel)
        tau = np.minimum(t,max(0,peak-v)/a)
        reach = v*t+a*tau*(t-.5*tau)
        w = .9*np.clip((peak-10)/6,0,1)*min(1,(accel-1)/2)
        path[:,:,0] += w*(reach-path[:,:,0])
        path[:,:,1] *= 1-.7*w
    no_neighbors = constrain(path,speed)
    path = no_neighbors.copy()
    lead = lead_state(xy,cars)
    active = False
    if lead is not None:
        gap,other,acc = lead
        if v-other>.5 or acc < -1.2:
            tau = np.minimum(t,other/max(.001,-acc))
            limit = np.maximum(0,gap-6+other*t+acc*tau*(t-.5*tau))
            ratio = np.minimum(1,limit/np.maximum(path[:,:,0],1e-8))
            active = bool((ratio<.999).any())
            path *= (.15+.85*ratio[:,:,None])
    final = constrain(path,speed)
    return np.concatenate([prior,no_neighbors[None],final[None]]),[lead is not None,active]
