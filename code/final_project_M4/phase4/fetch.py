import json,subprocess
from concurrent.futures import ThreadPoolExecutor
from download import fetch,CURL
from m4.core import ROOT,M3,read_yaml,write_metadata

def main():
    c=read_yaml(M3/'configs/scoring.yaml')['glider']
    model,rev=c['model_id'],c['revision']
    dest=ROOT/'phase4/models/glider'
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'model_metadata.json').exists():return
    api=f'https://huggingface.co/api/models/{model}/revision/{rev}?blobs=true'
    meta=json.loads(subprocess.check_output(CURL+[api]))
    assert meta['sha']==rev
    files=[x for x in meta['siblings'] if '/' not in x['rfilename'] and x['rfilename'].endswith(('.json','.safetensors'))]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch,[(dest,f"https://huggingface.co/{model}/resolve/{rev}/{f['rfilename']}",f) for f in files]))
    write_metadata(dest/'model_metadata.json',dict(repo_id=model,revision=rev,files=files,download_status='complete'))

if __name__=='__main__':main()
