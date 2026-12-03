import sys
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments/global_interface')]
import mixed_thermoelastic_pino as mx
import interface_basis_pino as core
from model import CorrectionBasis


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        torch.set_num_threads(2)
        self.a = torch.tensor([[.4, .6, .13, 5., 8.], [.55, .45, .19, 15., 20.]])

    def test_boundary_and_interface_conditions_all_variants(self):
        a = self.a
        t = torch.linspace(.03, .97, 17)
        left = torch.stack((t*0, t), -1)
        right = torch.stack((t*0+1, t), -1)
        bottom = torch.stack((t, t*0), -1)
        top = torch.stack((t, t*0+1), -1)
        ang = t*6.28
        n = torch.stack((ang.cos(), ang.sin()), -1)[None].expand(2,-1,-1)
        xy = a[:,None,:2]+a[:,None,2:3]*n
        for variant in ['high_local','global_local','conditioned']:
            for kind in ['thermal','mech']:
                b = CorrectionBasis(kind,variant)
                yl, yr, yb, yt = [b(a,p[None].expand(2,-1,-1)) for p in [left,right,bottom,top]]
                for field in [yl[...,0],yr[...,0]]:
                    self.assertLess(field.abs().max().item(),1e-6)
                for field in [yb[...,2 if kind=='thermal' else 1],yt[...,2 if kind=='thermal' else 1]]:
                    self.assertLess(field.abs().max().item(),1e-6)
                if kind=='mech':
                    self.assertLess(max(v[...,4].abs().max().item() for v in [yl,yr,yb,yt]),1e-6)
                jump = b(a,xy,'inside')-b(a,xy,'outside')
                if kind=='thermal':
                    self.assertLess(jump[...,0].abs().max().item(),2e-6)
                    jn = (jump[...,1:]*n[:,:,None,:]).sum(-1)
                else:
                    self.assertLess(jump[...,:2].abs().max().item(),2e-6)
                    nx,ny=n.unbind(-1)
                    jn=torch.stack((jump[...,2]*nx[...,None]+jump[...,4]*ny[...,None],jump[...,4]*nx[...,None]+jump[...,3]*ny[...,None]),-1)
                self.assertLess(jn.abs().max().item(),2e-6)

    def test_global_support_and_conditioning(self):
        p=torch.tensor([[[.1,.2],[.88,.84]]]).expand(2,-1,-1)
        for kind in ['thermal','mech']:
            b=CorrectionBasis(kind,'conditioned')
            v=b(self.a,p)
            self.assertEqual(v.shape[-2],8)
            self.assertLess(v[...,:4,:].abs().max().item(),1e-8)
            self.assertGreater(v[...,4:,:].abs().max().item(),1e-4)
            changed=self.a.clone(); changed[:,3:]*=1.5
            self.assertGreater((b(changed,p)-v).abs().max().item(),1e-5)

    def test_local_template_matches_original(self):
        p=core.sample_points(self.a,80,ring=True)
        for kind,cls in [('thermal',mx.ThermalBasis),('mech',mx.MechBasis)]:
            old=cls(4,32,0); new=CorrectionBasis(kind,'high_local')
            new.trace.load_state_dict(old.trace.state_dict()); new.interior.load_state_dict(old.interior.state_dict())
            torch.testing.assert_close(new(self.a,p),old(self.a,p),atol=1e-7,rtol=1e-6)

    def test_spatial_derivative_matches_finite_difference(self):
        a=self.a.double(); p=torch.tensor([[[.5,.6],[.13,.21]],[[.68,.45],[.84,.83]]],dtype=torch.float64)
        for kind in ['thermal','mech']:
            b=CorrectionBasis(kind,'conditioned').double()
            _,dx,dy=mx.value_jac(lambda x:b(a,x),p)
            for dim,derivative in enumerate([dx,dy]):
                e=torch.zeros_like(p); e[...,dim]=1e-6
                fd=(b(a,p+e)-b(a,p-e))/(2e-6)
                torch.testing.assert_close(derivative,fd,atol=1e-6,rtol=1e-5)

    def test_qr_backward_reaches_all_blocks(self):
        for kind in ['thermal','mech']:
            b=CorrectionBasis(kind,'conditioned')
            p=core.sample_points(self.a,64,ring=True)
            v,dx,dy=mx.value_jac(lambda x:b(self.a,x),p)
            if kind=='thermal': R=mx.thermal_rows(v,dx,dy,mx.geom(self.a,p)['k'][...,None])
            else: R=mx.mech_rows(v,dx,dy,mx.geom(self.a,p)['E'][...,None])
            D=mx._flatD(R); r=torch.randn(D.shape[:2]); c=core.solve_coeff(r,D)
            # Detach D here: gradients must travel through the QR coefficients.
            loss=(r+torch.einsum('bnr,br->bn',D.detach(),c)).square().mean(); loss.backward()
            for block in [b.trace,b.interior,b.global_net]:
                grads=[x.grad for x in block.parameters()]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
                self.assertGreater(sum(g.abs().sum().item() for g in grads),1e-7)


if __name__=='__main__': unittest.main()
