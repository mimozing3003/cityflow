"""Run in the CARLA environment to match online arithmetic exactly."""
import csv,sys,json,hashlib
from braking import forecast,models,np,Path,design
from motion import audit
from model import windows,digest
from traffic import PLAN

names = ['CV','V1 replay','V2 pilot','V2 Plus','V2 Plus 2','V2 Plus 3']


def evaluate(out,base,old,multi):
    weights = models(base,old,multi)
    paths = [base/'Marked_revision/private/fit.npz',base/'V2_pilot/checkpoint.npz',
             old/'plus.npy',multi/'online.npz',Path(__file__).with_name('braking.py')]
    hashes = {p.name:digest(p) for p in paths}
    rows,trace,checks = [],[],[]
    for seed in [2506]+list(range(3601,3611)):
        historical = seed==2506
        file = (multi if historical else out)/f'{seed}.npz'
        hashes[file.name] = digest(file)
        log = np.load(file)
        h,y = windows(file)
        assert len(y)==391 and np.allclose(np.diff(log['seconds']),.1)
        assert str(log['version']).startswith('0.9.16')
        p = np.array([forecast(x[None],*weights)[:,0] for x in h])
        assert np.isfinite(p).all() and not audit(p[:,-1],design(h)[1]).any()
        town = str(log['town']).split('/')[-1].split('_')[0]
        b = int(log['brake'])
        speed = np.linalg.norm(np.diff(log['pose'],axis=0),axis=1)*10
        if not historical:
            expected,index,trigger = PLAN[seed-3601]
            assert str(log['town']).endswith('/'+expected) and int(log['spawn'])==index
            source = Path(__file__).with_name('braking.py').read_text().rstrip()
            capture_hash = hashlib.sha256((source+chr(10)+chr(13)+chr(10)).encode()).hexdigest()
            assert int(log['seed'])==seed and str(log['model']) in (hashes['braking.py'],capture_hash)
            hashes['capture_source'] = str(log['model'])
            np.testing.assert_allclose(p,log['predictions'],rtol=0,atol=1e-7)
            traffic = log['traffic']
            assert traffic.shape==(450,15,3)
            travel = np.linalg.norm(np.diff(traffic,axis=0),axis=2).sum(0)
            near = np.linalg.norm(traffic[:,:,:2]-log['pose'][:,None],axis=2).min(1)
            assert travel.max()>1
            checks.append([seed,town,index,trigger or -1,b,speed[b-2] if b>0 else '',
                           speed.sum()/10,int((travel>1).sum()),(near<30).mean()])
        errors = np.linalg.norm(p-y[:,None],axis=3)
        ticks = np.arange(29,420)
        masks = {'whole':ticks>=29}
        if b>0:
            masks['before'] = (ticks>=b-30)&(ticks<b)
            masks['braking'] = (ticks>=b)&(ticks<b+30)
            masks['recovery'] = (ticks>=b+35)&(ticks<b+65)
            for j in np.flatnonzero((ticks>=b-30)&(ticks<b+65)):
                trace.append([seed,town,(ticks[j]-b)/10,speed[ticks[j]-1],*errors[j,:,-1]])
        for phase,mask in masks.items():
            for k,name in enumerate(names):
                e = errors[mask,k]
                rows.append([seed,town,phase,len(e),name,e.mean(),e[:,-1].mean()])
        print(seed,town,b,errors[:,:,-1].mean(0).round(3),flush=True)
    for key,header,records in [
        ('scores',['seed','map','phase','n','model','ADE','FDE'],rows),
        ('trace',['seed','map','time','speed']+names,trace),
        ('checks',['seed','map','spawn','earliest','brake','start_speed','distance','moving_NPCs','near_fraction'],checks)]:
        with (out/(key+'.csv')).open('w',newline='') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(header)
            writer.writerows(records)
    (out/'hashes.json').write_text(json.dumps(hashes,indent=2))


if __name__=='__main__':
    evaluate(*map(Path,sys.argv[1:]))
