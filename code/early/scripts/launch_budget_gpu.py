import json
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / 'outputs/budget_scaling/qwen3_4b/jobs'


def launch(jobs=JOBS, run=subprocess.run, job_id=None):
    job_id = job_id or os.environ['SLURM_JOB_ID']
    candidates = json.loads((jobs/'queue_candidates.json').read_text())
    if job_id not in candidates['gpu_jobs']:
        raise ValueError('Unregistered GPU job')
    try:
        with (jobs/'launch_winner.json').open('x') as stream:
            json.dump({'job_id':job_id, 'claimed_at_utc':datetime.now(timezone.utc).isoformat()}, stream)
            stream.write('\n')
    except FileExistsError:
        print('Another allocation already claimed the study; no generation.', flush=True)
        return 0


    for other in candidates['gpu_jobs']:
        if other != job_id:
            run(['scancel',other],check=True)
    print(f'Study claimed by {job_id}; only this allocation will generate.', flush=True)
    return run(['bash',str(ROOT/'scripts/run_budget_scaling.sh')],cwd=ROOT).returncode


if __name__ == '__main__':
    raise SystemExit(launch())
