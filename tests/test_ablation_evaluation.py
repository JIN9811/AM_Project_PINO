import sys
from pathlib import Path
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/global_interface'))
from evaluate import reference_sensitivity, summarize


def affine_thermal_reference(n):
    xx,yy=np.meshgrid(np.linspace(0,1,n+1),np.linspace(0,1,n+1),indexing='ij')
    xy=np.c_[xx.ravel(),yy.ravel()]; tri=[]
    for i in range(n):
        for j in range(n):
            p=i*(n+1)+j; tri.extend([[p,p+n+1,p+n+2],[p,p+n+2,p+1]])
    tri=np.array(tri); x=xy[tri]; area=np.full(len(tri),.5/n**2)
    grad=np.stack([np.c_[x[:,1,1]-x[:,2,1],x[:,2,0]-x[:,1,0]],
                   np.c_[x[:,2,1]-x[:,0,1],x[:,0,0]-x[:,2,0]],
                   np.c_[x[:,0,1]-x[:,1,1],x[:,1,0]-x[:,0,0]]],1)/(2*area[:,None,None])
    p=x.mean(1); beta=2*(.3/(1.3*.4)+1/(2*1.3)); T=1-p[:,0]
    Y=np.c_[T,np.ones(len(p)),np.zeros(len(p)),np.ones(len(p))*.1,np.ones(len(p))*.2,-beta*T,-beta*T,np.zeros(len(p))]
    return dict(xy=xy,tri=tri,area=area,grad=grad,p=p,Y=Y,phase=np.zeros(len(p),bool),nodal=np.c_[1-xy[:,0],np.ones(len(xy))*.1,np.ones(len(xy))*.2])


class EvaluationTests(unittest.TestCase):
    def test_affine_thermal_stress_is_reconstructed_at_query_points(self):
        r=reference_sensitivity(affine_thermal_reference(1),affine_thermal_reference(2),np.array([.5,.5,.01,1.,1.]),1.)
        for k in ['global_T','global_q','global_u','global_s','near_s']:
            self.assertLess(r[k],1e-12,k)

    def test_summary_preserves_every_numeric_metric(self):
        rows=[dict(case=str(i),group='ID',model='A',seed=7,cx=.5,cy=.5,radius=.1,k_ratio=2,E_ratio=3,
            near_T=.1*i,near_u=.2*i,res_th=.3*i,jump_T=0,setup_seconds=i,field_seconds=i+1) for i in [1,2]]
        r=summarize(rows)[0]
        self.assertAlmostEqual(r['near_T_mean'],.15)
        self.assertAlmostEqual(r['near_u_std_cases'],.2/np.sqrt(2))
        self.assertAlmostEqual(r['res_th_mean'],.45)
        self.assertEqual(r['n'],2)


if __name__=='__main__': unittest.main()
