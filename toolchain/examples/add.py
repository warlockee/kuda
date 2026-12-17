"""Run with python3 after sourcing env.sh."""
import sys
from kuda_volta import Session

with Session(int(sys.argv[1]) if len(sys.argv)>1 else 0) as gpu:
    x = gpu.floats([1,2,3,4])
    y = gpu.floats([10,20,30,40])
    z = gpu.empty(4*4)
    gpu.run("vec_add",x,y,z,4,grid=1)
    result = z.floats()
    if result != [11,22,33,44]:
        raise RuntimeError(result)
    print(gpu.name, result)
