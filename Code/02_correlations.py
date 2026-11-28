import os
import argparse
import numpy as np
from numba import njit
from numba import jit
from numba import njit, prange
from numba_progress import ProgressBar


# Which conditional correlation to compute:
#   cxv = <v(0) x(t)>, cvv = <v(0) v(t)>, cav = <v(0) a(t)>, cjv = <v(0) j(t)>
parser = argparse.ArgumentParser()
parser.add_argument('--corr', choices=['cxv', 'cvv', 'cav', 'cjv'], default='cxv',
                    help='correlation function to compute (default: cxv)')
args = parser.parse_args()

# Directory containing the trajectory files hb4_<i>.npy
# (set with the environment variable ALA9_DATA_DIR, default: ./data)
DATA_DIR = os.environ.get('ALA9_DATA_DIR', 'data')


# Calculating correlations

@njit(nogil=True, parallel=True)
def correlation(a,b, progress_proxy, cor_time, time_arr = [0,1], indices=[0,0], dt=1):
    N_b = len(b)
    M= len(indices)
    array_len = len(time_arr)
    cor = np.full(array_len, np.nan)  # output array; NaN = no valid starting point
    
    for i in prange(array_len):
        sum = 0
        ni = 0  
        outer_loop_time = time_arr[i]
        progress_proxy.update(1)    
        for j in range(M):
            a_index = indices[j]
            if (outer_loop_time+a_index) >= N_b: 
                break          # indices are sorted, so all later ones are out of range too
            a_j= a[a_index]
            b_jt = b[a_index + outer_loop_time]
            sum += a_j * b_jt
            ni +=  1 
        if ni > 0:             # avoid division by zero
            cor[i] = (1/ni) * sum
        
#    time_arr =  dt * time_arr                             # each time step is equivalent to dt ps
    return cor



# Loading, parameters 

A0 = [0.3175, 0.4204, 0.6457,1.0033]
A0trunc = [0.32, 0.42,0.65, 1.00]


dt = 0.001     # ps (1 fs)

cor_time = 0.16

myrange = 0.01
frange = myrange*2

n_traj = 5

dpoints = 50000

time_arr= np.arange(0,dpoints, dtype=int)


for j in range(len(A0)):
    all_cors = np.full((n_traj, len(time_arr)), np.nan)
    for i in range(n_traj):
        A = np.load(os.path.join(DATA_DIR, 'hb4_%s.npy' % i), mmap_mode='r')
        vel = np.gradient(A, dt)
        
        if args.corr == 'cxv':
            b = A
        elif args.corr == 'cvv':
            b = vel
        elif args.corr == 'cav':
            b = np.gradient(vel, dt)                      # acceleration
        else:
            b = np.gradient(np.gradient(vel, dt), dt)     # jerk

        minv = A0[j] - myrange
        maxv = A0[j] + myrange
        indices = np.where((A >= minv) & (A <= maxv))
        
        with ProgressBar(total=len(time_arr)) as progress:
            all_cors[i] = correlation(vel, b, progress, cor_time, time_arr, indices[0], dt)

    # equal-weight average over trajectories, ignoring NaN (window not visited)
    mean_cor = np.nanmean(all_cors, axis=0)

    np.save('%s_A0%s_frange%s_dpoints%s_arrlength%s' % (args.corr, A0trunc[j], frange, dpoints, cor_time), mean_cor)
