from .run import main
from .summary import freeze,summary,P,read

if __name__=='__main__':
    pilot=['direct','compact','focus','balanced','extract','prose','aligned','lead']
    methods=['prose','aligned']
    engine=main(['pilot',*pilot])
    summary('pilot',pilot)
    freeze('select',methods)
    engine=main(['select',*methods],engine)
    results=summary('select',methods+['lead'])
    best=min([x for x in results if x['method'] in methods and x['budget']=='macro'],
              key=lambda x:(-x['J'],x['total'],x['method']))
    name=best['method']
    freeze('confirm',[name])
    print('FROZEN',name,flush=True)
    main(['confirm',name],engine)
    summary('confirm',[name,'lead'])
