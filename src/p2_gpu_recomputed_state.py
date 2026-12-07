"""Derive an FP64 tangent kernel that reconstructs F/S from current displacement.

This removes full material-state transfers. The existing CPU force remains the
independent comparator; the kernel must pass CPU/finite-difference checks.
"""
from .p2_gpu_tangent import SOURCE as BASE_SOURCE


def source():
    pointers='const double* F=ff+9*index;const double* S=ss+9*index;'
    insertion=' for(int a=0;a<3;a++)for(int b=0;b<3;b++){double v=0;for(int n=0;n<10;n++)v+=direction'
    if BASE_SOURCE.count(pointers)!=1 or BASE_SOURCE.count(insertion)!=1:
        raise RuntimeError('Baseline tangent kernel changed; re-derive the state kernel')
    state='''
 double initial_trace=0.,strain[9];
 for(int a=0;a<3;a++)for(int b=0;b<3;b++){
   double v=(a==b?1.:0.);for(int n=0;n<10;n++)v+=ff[3*nodes[n]+a]*grad[3*n+b];F[3*a+b]=v;
 }
 for(int a=0;a<3;a++){
   for(int b=0;b<3;b++){double v=-(a==b?1.:0.);for(int k=0;k<3;k++)v+=F[3*k+a]*F[3*k+b];strain[3*a+b]=.5*v;}
   initial_trace+=strain[3*a+a];
 }
 for(int a=0;a<3;a++)for(int b=0;b<3;b++)S[3*a+b]=2*mu*strain[3*a+b]+(a==b?lam*initial_trace:0.);
'''
    return BASE_SOURCE.replace(pointers,'double F[9],S[9];').replace(insertion,state+insertion)
