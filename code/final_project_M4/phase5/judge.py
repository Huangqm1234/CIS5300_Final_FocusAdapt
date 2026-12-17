from .common import *
from phase4.judge import run_judges

def main():
    from phase4.stream import register
    register()
    cfg=frozen()
    assert (T/'complete.json').exists()
    methods=list(cfg['methods'])
    run_judges('test',methods,T,T/'judge',*official_data())
    assert all((T/n/str(b)/'official.json').exists() for n in methods for b in B)
    save(T/'judge/complete.json',dict(utc=now(),methods=methods))

if __name__=='__main__':main()
