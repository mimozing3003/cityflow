import sys
from balanced import predict,models,frozen,np,Path
from unexpected import run


def schedule():
    rng=np.random.default_rng(623811)
    return [(town,index,int(rng.integers(low,high)) if low else None,kind)
            for town in ('Town03_Opt','Town01_Opt','Town05_Opt','Town02_Opt')
            for index,low,high,kind in [(30,44,70,'ego'),(30,91,165,'ego'),
                                       (3,52,96,'lead'),(16,0,0,'control')]]


PLAN=schedule()
if __name__=='__main__':
    seed=int(sys.argv[1])
    out=Path(sys.argv[2])
    weights=(*models(*map(Path,sys.argv[3:6])),frozen(out))
    run(seed,out,weights,PLAN[seed-6901],predict,'balanced.py')
