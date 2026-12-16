#!/bin/sh
cd /home/user/hnc-repr
while [ ! -f runs/r6_latent_reuse/nets/$1_s$2_d$3_oracle.pt ] || pgrep -f "nets --world $1 --seed $2 --rep $3" >/dev/null; do sleep 30; done
[ -f results/r6_latent_reuse/raw/$1_s$2_d$3_k$4.json ] && exit 0
OMP_NUM_THREADS=1 python -m hnc_repr.experiments.latent_reuse adapt --world $1 --seed $2 --rep $3 --kappa $4 > runs/r6_latent_reuse/logs/adapt_$1_$2_$3_$4.log 2>&1
