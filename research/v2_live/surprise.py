"""Risk-weighted trajectory update. No access to controller, scenario or future data."""
from interaction import predict_scene, lead_state, models, np, Path, constrain, t


def adjust(xy, cars, baseline, road=False):
    speeds=np.linalg.norm(np.diff(xy[-30:],axis=0),axis=1)*10
    v=speeds[-1]
    speed=np.array([[v]])
    path=baseline.copy()
    # Detect a sharp drop on the first two observed intervals.
    recent=(speeds[-3]-v)*5
    instant=(speeds[-2]-v)*10
    if not road:
        # Hedge against an abrupt stop at high speeds, limiting endpoint exposure.
        risk=.09*np.clip((v-7)/10,0,1)
        path *= 1-risk*(t[:,:,None]/3)**2
        if instant>3 and recent>2.5:
            rate=min(8,max(recent,.7*instant))
            dt=np.minimum(t,v/rate)
            stop=v*dt-.5*rate*dt**2
            factor=np.minimum(1,stop/np.maximum(path[:,:,0],1e-8))
            path *= 1-.75*(1-factor[:,:,None])
    independent=constrain(path,speed)
    path=independent.copy()
    state=lead_state(xy,cars)
    if state is not None:
        gap,other,a=state
        if road:
            # Filter short-lived speed noise. Limit how far a single neighbour can shift a forecast.
            closing=v-other
            if closing>1 and gap<10+closing*4 and a<-.3:
                loss=np.minimum(2.5,.25*closing*t+.12*np.minimum(-a,3)*t*t)
                path[:,:,0]-=loss
        elif v-other>.5 or a<-1.2:
            dt=np.minimum(t,other/max(.001,-a))
            bound=np.maximum(0,gap-6+other*t+a*dt*(t-.5*dt))
            path *= (.15+.85*np.minimum(1,bound/np.maximum(path[:,:,0],1e-8))[:,:,None])
    final=constrain(path,speed)
    return independent,final,[state is not None,bool(np.max(abs(independent-final))>1e-6)]


def predict(xy,cars,*weights,road_base=None):
    old,_=predict_scene(xy,cars,*weights)
    road=road_base is not None
    if road:
        old[4]=road_base
    no_cars,final,state=adjust(xy,cars,road_base if road else old[6],road)
    return np.concatenate([old[:6],old[7:8],no_cars[None],final[None]]),state
