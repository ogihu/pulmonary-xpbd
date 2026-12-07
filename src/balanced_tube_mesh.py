"""Balanced tetrahedra on the ORIGINAL eight-sided annular prism, not a new circle."""
import numpy as np
from numba import njit

SPLIT=np.array(((0,1,2,6),(0,2,3,6),(0,3,7,6),(0,7,4,6),(0,4,5,6),(0,5,1,6)))


def mesh(circumferential_subdivisions,radial_layers,axial_layers,inner=.01,thickness=.0016,length=.03):
    sub=circumferential_subdivisions;nr=radial_layers;nz=axial_layers;nc=8*sub
    polygon=np.c_[np.cos(np.arange(9)*np.pi/4),np.sin(np.arange(9)*np.pi/4)]
    s=np.arange(nc)//sub;fraction=(np.arange(nc)%sub)/sub;xy=(1-fraction[:,None])*polygon[s]+fraction[:,None]*polygon[s+1]
    def node(z,r,c):return (z*(nr+1)+r)*nc+c%nc
    points=np.array([[*(radius*xy[c]),z] for z in np.linspace(-length/2,length/2,nz+1) for radius in np.linspace(inner,inner+thickness,nr+1) for c in range(nc)])
    cells=[];faces=[]
    for z in range(nz):
        for r in range(nr):
            for c in range(nc):
                h=np.array([node(z,r,c),node(z,r+1,c),node(z,r+1,c+1),node(z,r,c+1),node(z+1,r,c),node(z+1,r+1,c),node(z+1,r+1,c+1),node(z+1,r,c+1)])
                cells.extend(h[SPLIT])
                if r==0:faces.extend(((h[0],h[7],h[3]),(h[0],h[4],h[7])))
    cells=np.asarray(cells,dtype=np.int64);faces=np.asarray(faces,dtype=np.int64)
    # Outward normal OF THE SOLID points into the lumen.
    normal=np.cross(points[faces[:,1]]-points[faces[:,0]],points[faces[:,2]]-points[faces[:,0]])
    centres=points[faces].mean(axis=1);flip=np.sum(normal[:,:2]*centres[:,:2],axis=1)>0
    faces[flip]=faces[flip][:,[0,2,1]]
    fixed=np.isclose(np.abs(points[:,2]),length/2)
    return points,cells,faces,fixed


@njit(cache=True)
def interpolate(points,corner_rest,corners,inverse,cells,fields,sub,nr,nz,inner=.01,thickness=.0016,length=.03):
    out=np.zeros((len(points),len(fields),3));pairs=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
    bary=np.empty(4);basis=np.empty(10);nc=8*sub
    for index in range(len(points)):
        x,y,z=points[index];angle=np.arctan2(y,x)
        if angle<0:angle+=2*np.pi
        sector=min(7,int(angle/(np.pi/4)));a0=sector*np.pi/4;a1=(sector+1)*np.pi/4
        v0x=np.cos(a0);v0y=np.sin(a0);v1x=np.cos(a1);v1y=np.sin(a1);det=v0x*v1y-v0y*v1x
        a=(v1y*x-v1x*y)/det;b=(-v0y*x+v0x*y)/det;radius=a+b;fraction=b/radius
        c=sector*sub+min(sub-1,max(0,int(fraction*sub)));r=min(nr-1,max(0,int((radius-inner)/thickness*nr)))
        layer=min(nz-1,max(0,int((z+length/2)/length*nz)));base=((layer*nr+r)*nc+c)*6;selected=-1
        for local in range(6):
            e=base+local;p0=corners[e,0];dx=x-corner_rest[p0,0];dy=y-corner_rest[p0,1];dz=z-corner_rest[p0,2]
            for i in range(3):bary[i+1]=inverse[e,i,0]*dx+inverse[e,i,1]*dy+inverse[e,i,2]*dz
            bary[0]=1-bary[1]-bary[2]-bary[3]
            if min(bary[0],bary[1],bary[2],bary[3])>=-1e-8:selected=e;break
        if selected<0:raise ValueError('Comparison point is not in the unchanged annular domain')
        for i in range(4):basis[i]=bary[i]*(2*bary[i]-1)
        for k in range(6):basis[k+4]=4*bary[pairs[k,0]]*bary[pairs[k,1]]
        for load in range(len(fields)):
            for axis in range(3):
                for n in range(10):out[index,load,axis]+=basis[n]*fields[load,cells[selected,n],axis]
    return out


def comparison(coarse,coarse_fields,parameters,fine,fine_fields,rule):
    from .p2_elements import shape
    bary,weights=rule;n,_=shape(bary);dm=np.stack([coarse.original_rest[coarse.corners[:,i]]-coarse.original_rest[coarse.corners[:,0]] for i in (1,2,3)],axis=2)
    inverse=np.linalg.inv(dm);error=np.zeros(len(coarse_fields));reference=error.copy()
    coarse_fields=np.asarray(coarse_fields);fine_fields=np.asarray(fine_fields)
    for start in range(0,len(fine.cells),128):
        ids=fine.cells[start:start+128];corners=fine.corners[start:start+128]
        query=np.einsum('qn,ena->eqa',bary,fine.original_rest[corners])
        old=interpolate(query.reshape(-1,3),coarse.original_rest,coarse.corners,inverse,coarse.cells,coarse_fields,*parameters)
        old=old.reshape(len(ids),len(bary),len(coarse_fields),3).transpose(2,0,1,3)
        new=np.einsum('qn,kena->keqa',n,fine_fields[:,ids]);delta=new-old
        integration=fine.volume[start:start+128,None]*weights[None,:]
        error+=np.einsum('eq,keqa,keqa->k',integration,delta,delta)
        reference+=np.einsum('eq,keqa,keqa->k',integration,new,new)
    return np.sqrt(error/np.maximum(reference,1e-30))


def comparison_rule():
    x,w=np.polynomial.legendre.leggauss(4);x=(x+1)/2;w=w/2;points=[];weights=[]
    for i,s in enumerate(x):
        for j,t in enumerate(x):
            for k,r in enumerate(x):
                a=s;b=(1-s)*t;c=(1-s)*(1-t)*r;points.append((1-a-b-c,a,b,c));weights.append(6*w[i]*w[j]*w[k]*(1-s)**2*(1-t))
    return np.array(points),np.array(weights)
