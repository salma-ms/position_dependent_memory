import os
import numpy as np
from numba import njit, prange
import argparse
from numba_progress import ProgressBar
from decimal import Decimal


parser = argparse.ArgumentParser()
parser.add_argument('-p', type=int, help='number of points in the msd array, default is 10000')
parser.add_argument('-t', type=float, help='MSD array span, fraction of the total trajectory length, default is 0.25')

args = parser.parse_args()

# Directory containing the trajectory files ala9_approx_gle_<i>.npy
# (set with the environment variable ALA9_DATA_DIR, default: ./data)
DATA_DIR = os.environ.get('ALA9_DATA_DIR', 'data')

# Loading some initial parameters

dt = 0.002    # picoseconds

A0 = [0.316, 0.418, 0.631, 1.003]
A0trunc = [0.32, 0.42,0.65, 1.00]


if args.p:
    d_points = args.p
else: d_points = 10000


if args.t:
    time = args.t
else: time = 0.25


A = np.load(os.path.join(DATA_DIR, 'ala9_approx_gle_0.npy'), mmap_mode='r')



# Creating an array with the indices that contain the time steps that the msd's will be calculated at:

traj_steps = len(A)

time_arr = np.logspace(0,np.log(time*traj_steps), num=d_points, endpoint=True, base=np.e)
time_arr = time_arr.astype(int)
time_arr = np.unique(time_arr)

print('Time array generated')


# Creating a function for MSD calculation 

@njit(nogil=True, parallel=True)
def msd_func(a, progress_proxy, time_arr=[0,1], indices=[0,0]):
    N = len(a)
    M= len(indices)
    array_len = len(time_arr)
    Cmsd = np.full(array_len, np.nan)  # output array containing MSDs; NaN = no valid starting point

    
    for i in prange(array_len):
        sum = 0.0
        ni = 0  
        loop_time = time_arr[i]
        progress_proxy.update(1)    
        for j in range(M):
            index = indices[j]
            if (loop_time+index) >= N: 
                break          # indices are sorted, so all later ones are out of range too
            a_j= a[index]
            diff = a[index + loop_time] - a_j
            sum += diff*diff
            ni +=  1 
        if ni > 0:             # avoid division by zero
            Cmsd[i] = (1/ni) * sum
        
    return Cmsd



print('Starting MSD calculation')


    
for j in range(len(A0)):
    msd_arrs = np.zeros((15, len(time_arr)))
    for i in range(15):
        A = np.load(os.path.join(DATA_DIR, 'ala9_approx_gle_%s.npy' % i), mmap_mode='r')
        
        minv = A0[j] - 0.005
        maxv = A0[j] + 0.005
        
        indices = np.where((A >= minv) & (A <= maxv))
    
        with ProgressBar(total=len(time_arr)) as progress:
            msd_calc = msd_func(A, progress, time_arr, indices[0])
            
        msd_arrs[i] = np.asarray(msd_calc)
        
    msd_arr = np.nanmean(msd_arrs, axis=0)      # ignore trajectories that never reach A0 / lag
    msd_arr_wtime = np.asarray([time_arr * dt, msd_arr])
    np.save('ala9_GLE_msd_A0%s_pts%s_ps.npy' % (A0trunc[j], d_points), msd_arr_wtime)




# Creating an unconditional msd just in case: 
msd_arrs = np.zeros((15, len(time_arr)))

for i in range(15):
    A = np.load(os.path.join(DATA_DIR, 'ala9_approx_gle_%s.npy' % i), mmap_mode='r')
    
    minv = A0[0] - 5
    maxv = A0[0] + 5
    
    indices = np.where((A >= minv) & (A <= maxv))
    
    with ProgressBar(total=len(time_arr)) as progress:
        msd_calc = msd_func(A, progress, time_arr, indices[0])
        
    msd_arrs[i] = np.asarray(msd_calc)
    
msd_arr = np.nanmean(msd_arrs, axis=0)          # was missing: msd_arr was left over from the loop above
msd_arr_wtime = np.asarray([time_arr * dt, msd_arr])
np.save('ala9_GLE_msd_uncond_pts%s_ps.npy' % (d_points), msd_arr_wtime)
