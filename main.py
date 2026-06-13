import os
import subprocess

os.environ['PYDEVD_DISABLE_FILE_VALIDATION'] = '1'

command = ('python train.py '
           '--dataroot datasets/airfoil-teest '
           '--name airfoil-test '
           '--ncf 64 128 256 256 '
           '--pool_res 2100 1800 1500 1200 '
           '--pool_size 50 '
           '--norm group '
           '--resblocks 1 '
           '--flip_edges 0.2 '
           '--slide_verts 0.2 '
           '--num_aug 20 '
           '--niter_decay 100 ')

subprocess.run(command, shell=True)



