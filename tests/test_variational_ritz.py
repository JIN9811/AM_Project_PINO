import importlib
import unittest
import numpy as np
import torch

try:
    vr=importlib.import_module('experiments.variational_ritz.solver')
except ModuleNotFoundError:
    vr=None


class RitzTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(vr, 'Chapter 4 Ritz solver is not implemented')
        torch.set_num_threads(2)
        self.a=torch.tensor([[.42,.56,.16,7.,9.]],dtype=torch.float64)

    def test_quadrature_area_and_phase(self):
        x,w=vr.quadrature(self.a[0].numpy(),20,12)
        self.assertTrue(np.all(w>0))
        self.assertAlmostEqual(w.sum(),1.,places=11)
        inside=np.linalg.norm(x-self.a[0,:2].numpy(),axis=1)<.16
        self.assertAlmostEqual(w[inside].sum(),np.pi*.16**2,places=12)
        self.assertTrue(np.all((x>0)&(x<1)))

    def test_trial_gradients_and_boundaries(self):
        xy=torch.tensor([[[.59,.56],[.57,.56],[.35,.21],[.9,.8]]],dtype=torch.float64)
        for axis in (0,1):
            v,g=vr.trial_basis(self.a,xy,axis,3,2)
            for d in range(2):
                step=torch.zeros_like(xy); step[...,d]=1e-6
                vp=vr.trial_basis(self.a,xy+step,axis,3,2)[0]
                vm=vr.trial_basis(self.a,xy-step,axis,3,2)[0]
                np.testing.assert_allclose(g[...,d].numpy(),((vp-vm)/2e-6).numpy(),rtol=1e-5,atol=2e-6)
            t=torch.linspace(0,1,17,dtype=torch.float64)
            for edge in (0.,1.):
                p=torch.stack((torch.full_like(t,edge),t),-1) if axis==0 else torch.stack((t,torch.full_like(t,edge)),-1)
                vb,_=vr.trial_basis(self.a,p[None],axis,3,2)
                self.assertLess(vb.abs().max().item(),1e-12)

    def test_scaled_solve_stationarity_and_energy(self):
        rng=np.random.default_rng(45); A=rng.normal(size=(70,9)); K=A.T@A
        rhs=rng.normal(size=9); c,info=vr.scaled_solve(K,rhs)
        np.testing.assert_allclose(K@c,rhs,rtol=1e-9,atol=1e-10)
        self.assertLess(.5*c@K@c-rhs@c,0)
        direction=rng.normal(size=9); eps=1e-5
        energy=lambda z:.5*z@K@z-rhs@z
        self.assertLess(abs((energy(c+eps*direction)-energy(c-eps*direction))/(2*eps)),1e-8)
        self.assertEqual(info['retained_rank'],9)

    def test_prescribed_phase_trace_derivatives(self):
        # Float32 surface sampling can land either side of the mathematical circle.
        # A prescribed trace must use one smooth phase extension for value and grad.
        xy=torch.tensor([[[.58-1e-8,.56],[.58+1e-8,.56]]],dtype=torch.float64)
        for phase in ['inside','outside']:
            for axis in [0,1]:
                kwargs=dict(phase=phase,global_family='legendre',harmonic_modes=3)
                value,g=vr.trial_basis(self.a,xy,axis,3,2,**kwargs)
                for d in [0,1]:
                    direction=torch.zeros_like(xy); direction[...,d]=1.
                    _,jvp=torch.func.jvp(lambda z:vr.trial_basis(self.a,z,axis,3,2,**kwargs)[0],(xy,),(direction,))
                    torch.testing.assert_close(jvp,g[...,d],rtol=1e-8,atol=1e-9)

    def test_center_harmonic_cartesian_limit(self):
        center=self.a[:,:2][:,None,:]
        xy=torch.cat((center,center+torch.tensor([[[1e-12,-1e-12]]])),dim=1)
        for axis in [0,1]:
            kwargs=dict(global_family='legendre',harmonic_modes=3)
            v,g=vr.trial_basis(self.a,xy,axis,3,2,**kwargs)
            mask=4*self.a[0,axis]*(1-self.a[0,axis]); expected=mask/self.a[0,2]
            self.assertAlmostEqual(g[0,0,-6,0].item(),expected.item(),places=10)
            self.assertAlmostEqual(g[0,0,-3,1].item(),expected.item(),places=10)
            self.assertLess(v[0,0,-6:].abs().max().item(),1e-14)
            for d in [0,1]:
                direction=torch.zeros_like(xy); direction[...,d]=1.
                _,jvp=torch.func.jvp(lambda z:vr.trial_basis(self.a,z,axis,3,2,**kwargs)[0],(xy,),(direction,))
                self.assertTrue(torch.isfinite(jvp).all())
                torch.testing.assert_close(jvp,g[...,d],rtol=1e-8,atol=1e-9)

    def test_center_constitutive_recovery(self):
        cfg=dict(global_modes=3,angular_modes=2,global_family='legendre',harmonic_modes=3)
        Q=vr.RitzPredictor(vr.AnalyticPrior(self.a),cfg); center=self.a[:,:2][:,None,:]
        n=vr.trial_basis(self.a,center,0,3,2,harmonic_modes=3)[0].shape[-1]
        Q.cT=torch.zeros(n,dtype=torch.float64); Q.cu=torch.zeros(2*n,dtype=torch.float64)
        Q.cT[-6]=1.; Q.cu[n-6]=1.
        Y=Q.all(center); step=torch.tensor([[[1e-6,0.]]],dtype=torch.float64)
        grad=(Q.all(center+step)-Q.all(center-step))/(2e-6)
        self.assertAlmostEqual(Y[0,0,1].item(),(-self.a[0,3]*grad[0,0,0]).item(),places=6)
        lam,mu=vr.mx.lame(self.a[0,4]); beta=vr.mx.thermal_modulus(self.a[0,4])
        self.assertAlmostEqual(Y[0,0,5].item(),((lam+2*mu)*grad[0,0,3]-beta*Y[0,0,0]).item(),places=6)

    def test_enriched_polynomial_gradients(self):
        self.assertIn('harmonic_modes',__import__('inspect').signature(vr.trial_basis).parameters)
        xy=torch.tensor([[[.59,.56],[.57,.56],[.35,.21],[.9,.8]]],dtype=torch.float64)
        args=dict(global_family='legendre',harmonic_modes=4)
        val,g=vr.trial_basis(self.a,xy,0,3,2,**args)
        for d in range(2):
            step=torch.zeros_like(xy); step[...,d]=1e-6
            vp=vr.trial_basis(self.a,xy+step,0,3,2,**args)[0]
            vm=vr.trial_basis(self.a,xy-step,0,3,2,**args)[0]
            np.testing.assert_allclose(g[...,d],(vp-vm)/2e-6,rtol=2e-5,atol=3e-6)

    def test_homogeneous_eight_fields_and_essential_continuity(self):
        a=torch.tensor([[.42,.56,.16,1.,1.]],dtype=torch.float64)
        P=vr.RitzPredictor(vr.AnalyticPrior(a),dict(global_modes=3,angular_modes=2,n_angle=12,n_radial=10)).fit()
        xy=torch.tensor([[[.2,.3],[.5,.6],[.8,.7]]],dtype=torch.float64)
        Y=P.all(xy).detach().numpy()[0]; x=xy[0,:,0].numpy()
        lam,mu=vr.mx.lame(1.); beta=2*(lam+mu); M=lam+2*mu
        exact=np.column_stack((1-x,np.ones(3),np.zeros(3),beta*x*(1-x)/(2*M),np.zeros(3),np.full(3,-beta/2),lam*beta*(1-2*x)/(2*M)-beta*(1-x),np.zeros(3)))
        np.testing.assert_allclose(Y,exact,rtol=1e-8,atol=1e-8)
        self.assertLess(P.diagnostics['thermal']['stationarity'],1e-8)
        self.assertLess(P.diagnostics['mech']['stationarity'],1e-8)
        p=torch.tensor([[[.58,.56]]],dtype=torch.float64)
        ym,yp=P.all(p,'inside'),P.all(p,'outside')
        np.testing.assert_allclose(ym[..., [0,3,4]],yp[..., [0,3,4]],atol=1e-12)

    def test_variational_calibration_can_remove_a_wrong_prior(self):
        class WrongPrior(vr.AnalyticPrior):
            def all(self,xy,phase=None):
                x,y=xy.unbind(-1); z=x*0; bx=4*x*(1-x); by=4*y*(1-y)
                return torch.stack((1-x+.1*bx*torch.sin(7*np.pi*x)*torch.sin(5*np.pi*y),z+1,z,
                    .2*bx*torch.sin(6*np.pi*y),.15*by*torch.sin(5*np.pi*x),z,z,z),-1)
        a=torch.tensor([[.42,.56,.16,1.,1.]],dtype=torch.float64)
        cfg=dict(global_modes=3,angular_modes=2,n_angle=24,n_radial=16,calibrate_neural=True)
        P=vr.RitzPredictor(WrongPrior(a),cfg).fit()
        self.assertIn('neural_temperature_amplitude',P.diagnostics)
        self.assertLess(abs(P.diagnostics['neural_temperature_amplitude']),1e-8)
        self.assertLess(abs(P.diagnostics['neural_displacement_amplitude']),1e-8)


if __name__=='__main__': unittest.main()
