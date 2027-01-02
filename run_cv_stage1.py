"""Stage 1: fit every random start of every HMM class on every task, each fit an independent job.

Seeds run from 1 to --seeds. As long as TASKS and MODELS stay the same, a job's index always means the same fit,
and raising --seeds only adds jobs at the end, so a first batch of seeds can be extended later without refitting.

Run every job on this machine, several fits at a time (each fit's printed output goes to logs/stage1/):
    python run_cv_stage1.py --workers 8

Or run them as a SLURM array. --count prints how many array indices there are (0 to count - 1), and each index
runs --jobs-per-task jobs, one after another. Give --count the same --seeds and --jobs-per-task as the runs:
    python run_cv_stage1.py --count --jobs-per-task 30
    python run_cv_stage1.py --job $SLURM_ARRAY_TASK_ID --jobs-per-task 30

Each fit is saved in models/<task>/stage1/<model>_<n_states>/seed_<seed>/, without figures.
"""
import argparse
import contextlib
import math
import multiprocessing
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

from cogdiag.utilities.io_utils import get_nonrnn_data
from run import execute

TASKS = [('hierarchicalcue', 7), ('countingfinite', 6), ('ordered', 5), ('cyclicfwd', 4), ('nback', 8), ('parity', 2)]
MODELS = ['LRHMM', 'IDLRHMM', 'GHMM', 'IDGHMM', 'DiagGHMM', 'IDDiagGHMM', 'SharedCovGHMM', 'IDSharedCovGHMM',
          'ARHMM', 'IDARHMM']
LOG_DIR = os.path.join('logs', 'stage1')


def all_jobs(n_seeds):
    """Every job as (model_name, task, n_states, seed): the chance model once per task, then, seed by seed,
    every class on every task."""
    jobs = [('Chance', task, 0, 0) for task, _ in TASKS]
    for seed in range(1, n_seeds + 1):
        for task, n_states in TASKS:
            for model_name in MODELS:
                jobs.append((model_name, task, n_states, seed))
    return jobs


def run_job(job, log=False):
    """Fit one job and return how many seconds it took. With log, its printed output goes to a file in LOG_DIR."""
    model_name, task, n_states, seed = job
    model_config = {
        'model_name': model_name,
        'n_states': n_states,
        'seed': seed,
        'path': f'./models/{task}/stage1/',
        'folder_name': f'seed_{seed}',
        'data_path': get_nonrnn_data(task + 'task'),
        'task': task,
    }
    start = time.time()
    if log:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(os.path.join(LOG_DIR, f'{task}_{model_name}_seed_{seed}.log'), 'w') as f, \
                contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
            try:
                execute(model_config, savefig=False, display=False)
            except Exception:
                traceback.print_exc()  # into the job's log
                raise
    else:
        execute(model_config, savefig=False, display=False)
    return time.time() - start


def run_here(jobs, workers):
    """Run every job on this machine, `workers` at a time. Returns the indices of the jobs that failed."""
    failed = []
    # 'spawn' starts each worker fresh: forking a process that has already started JAX can hang.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {pool.submit(run_job, job, True): i for i, job in enumerate(jobs)}
        for n_done, future in enumerate(as_completed(futures), 1):
            i = futures[future]
            try:
                print(f'[{n_done}/{len(jobs)}] job {i} {jobs[i]} done in {future.result():.1f} s', flush=True)
            except Exception as e:
                failed.append(i)
                print(f'[{n_done}/{len(jobs)}] job {i} {jobs[i]} failed: {e!r}', flush=True)
    return failed


def run_array_task(jobs, index, jobs_per_task):
    """Run the jobs of one array index, one after another. Returns the indices of the jobs that failed."""
    first = index * jobs_per_task
    if not 0 <= first < len(jobs):
        sys.exit(f'--job {index} is out of range: there are {math.ceil(len(jobs) / jobs_per_task)} indices')
    failed = []
    for i in range(first, min(first + jobs_per_task, len(jobs))):
        print(f'Job {i}: {jobs[i]}', flush=True)
        try:
            print(f'Job {i} done in {run_job(jobs[i]):.1f} s', flush=True)
        except Exception:
            failed.append(i)
            traceback.print_exc()
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, default=500, help='random starts per class and task (default: 500)')
    parser.add_argument('--count', action='store_true', help='print how many --job indices there are, and exit')
    parser.add_argument('--job', type=int, help='run only the jobs of this index, e.g. $SLURM_ARRAY_TASK_ID')
    parser.add_argument('--jobs-per-task', type=int, default=1, help='jobs each --job index runs (default: 1)')
    parser.add_argument('--workers', type=int, default=os.cpu_count(),
                        help='fits at a time when running every job on this machine (default: number of cores)')
    args = parser.parse_args()

    jobs = all_jobs(args.seeds)
    if args.count:
        print(math.ceil(len(jobs) / args.jobs_per_task))
        return
    start = time.time()
    if args.job is not None:
        failed = run_array_task(jobs, args.job, args.jobs_per_task)
    else:
        failed = run_here(jobs, args.workers)
    print(f'Finished in {time.time() - start:.1f} s')
    if failed:
        print(f'{len(failed)} failed; rerun each with --job <index>:', ' '.join(map(str, sorted(failed))))
        sys.exit(1)


if __name__ == '__main__':
    main()
