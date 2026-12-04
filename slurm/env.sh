# Sourced by every job script. The environment is built by setup_env.sh.
PROJ=/project/nr_unlearn9
export PATH=$PROJ/envs/rlu/bin:$PATH
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
# One game per core; torch would otherwise start a thread per core per run.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
