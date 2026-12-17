from time import time_ns
import traceback
import torch
from .common import *
from .runtime import Run
from .initial import initial


@torch.inference_mode()
def main():
    a,tr,v=dataset()
    if (OUT/'complete.json').exists():
        return
    assert read(OUT/'diagnostics/nli.json')['flips']==0
    train_a={r['doc_id']:a[r['doc_id']] for r in tr}
    run=Run(train_a)
    if not (OUT/'locked.json').exists():
        seeds=initial(run,tr)
        save(OUT/'diagnostics/initial.json',run.frozen())
        from .search import search
        search(run,tr,seeds)
    run.frozen()
    from .validation import validate
    validate(run,{r['doc_id']:a[r['doc_id']] for r in v},v)


if __name__=='__main__':
    try:
        main()
    except Exception:
        (OUT/'diagnostics').mkdir(parents=True,exist_ok=True)
        (OUT/'diagnostics'/f'failure_{time_ns()}.log').write_text(traceback.format_exc())
        raise
