import unittest

import torch

from pixal3d_mv_attn.attention import ProjectedViews, ViewGate, plucker_rays


class AttentionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.gate = ViewGate(8, 6, 4, chunk_tokens=3)
        self.tokens = torch.randn(7, 6)
        self.values = torch.randn(7, 4, 8)
        mean = self.values[:, 0].contiguous().clone()
        for i in range(1, 4):
            mean.add_(self.values[:, i])
        self.views = ProjectedViews(self.values, torch.randn(7, 4, 6), mean.div_(4))

    def test_uniform_initialization_is_native_mean(self):
        self.assertTrue(torch.equal(self.gate(self.tokens, self.views), self.views.reference_mean))

    def test_cfg_drops_values_but_keeps_rays(self):
        torch.nn.init.normal_(self.gate.score.weight)
        dropped = self.views.unconditional()
        self.assertTrue(torch.equal(dropped.plucker, self.views.plucker))
        self.assertEqual(torch.count_nonzero(self.gate(self.tokens, dropped)).item(), 0)

    def test_single_view_does_not_change_its_features(self):
        torch.nn.init.normal_(self.gate.score.weight)
        single = ProjectedViews(self.values[:, :1], self.views.plucker[:, :1], self.values[:, 0])
        self.assertTrue(torch.equal(self.gate(self.tokens, single), self.values[:, 0]))

    def test_view_permutation_and_chunking(self):
        torch.nn.init.normal_(self.gate.score.weight)
        expected = self.gate(self.tokens, self.views)
        perm = torch.tensor([2, 0, 3, 1])
        shuffled = ProjectedViews(self.values[:, perm], self.views.plucker[:, perm], self.views.reference_mean)
        self.gate.chunk_tokens = 100
        torch.testing.assert_close(self.gate(self.tokens, shuffled), expected, rtol=2e-6, atol=2e-6)

    def test_plucker_ray_geometry(self):
        centers = torch.tensor([[0., -2., 0.], [2., 0., 0.]])
        points = torch.tensor([[.2, .1, .3], [0., 0., 0.]])
        rays = plucker_rays(points, centers)
        torch.testing.assert_close(rays[..., :3].norm(dim=-1), torch.ones(2, 2))
        torch.testing.assert_close((rays[..., :3] * rays[..., 3:]).sum(-1), torch.zeros(2, 2), atol=1e-7, rtol=0)


if __name__ == '__main__':
    unittest.main()
