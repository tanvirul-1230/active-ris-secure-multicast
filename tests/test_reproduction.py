"""Numerical regressions and two independent-block checks."""
import unittest

import numpy as np

from ris import aligned, channels, design, fixed, laws
from ris.analysis import curves
from ris.parameters import BASE, DL, FAR
from ris.series import markers, references
from ris.simulate import stats


class Reproduction(unittest.TestCase):
    def test_receiver_matrices(self):
        rng = np.random.default_rng(108)
        g = channels.cn(rng, 128, 16)
        u = g/np.sqrt(channels.power(g))[:,None]
        h = channels.cn(rng, 128, 4, 16)
        ratios = channels.receivers(h,u,1.,local=True)
        for values in ratios.values():
            self.assertTrue(np.all((values>=0) & (values<=ratios['FC']+1e-13)))
        self.assertTrue(np.all(ratios['FC']<1))

    def test_fixed_against_channels(self):
        rng = np.random.default_rng(211)
        beta, norm = channels.nominal(rng,4096,64,profile='P0')
        minimum = beta.min(1)
        scores = laws.fc(channels.threshold(minimum,norm),64,FAR)
        mean, se = stats(scores)
        expected = fixed.outage(4,site=20,mode='FC',k=64)
        self.assertLess(abs(mean-expected),5*se)

    def test_positive_rate(self):
        rng = np.random.default_rng(312)
        beta, _ = channels.nominal(rng,3072,BASE.K,profile='P0')
        mean, se = stats(1-laws.fc(beta.min(1),BASE.K,DL))
        expected = laws.pnz(4,'MRC','FC')
        self.assertLess(abs(mean-expected),5*se)
        self.assertAlmostEqual(expected,references('s12')['a','FC'].y[3],places=7)

    def test_cooperation_and_dependence(self):
        x = references('fig3')['c','C-SC']
        np.testing.assert_allclose([laws.group_means(int(i))[1] for i in x.x],x.y,rtol=2e-4)
        pair = references('fig4')['b','Common']
        self.assertAlmostEqual(aligned.prediction(64)['Common'],pair.y[pair.x==64][0],places=4)
        r = references('s13')['a','M1 0.5']
        self.assertAlmostEqual(fixed.contour(1,r.x[0],.5),r.y[0],places=3)

    def test_phase_designs(self):
        """P2 with exact and noisy pilots against channels, and the order of the designs."""
        for label in ('P2','P2 noisy'):
            r = references('fig6')['b',label]
            self.assertAlmostEqual(aligned.outage(64,noisy='noisy' in label),r.y[r.x==64][0],places=6)
        drawn = design.acquired(np.random.default_rng(411),64,512)
        for label in ('P2','P2 noisy'):
            mean, se = stats(drawn[label])
            self.assertLess(abs(mean-aligned.outage(64,noisy='noisy' in label)),5*se)
        self.assertTrue(np.all(drawn['bound']<=drawn['max-min']+1e-14))
        self.assertLess(drawn['max-min noisy'].mean(),.1*drawn['P2 noisy'].mean())

    def test_sizing(self):
        table = markers('ts42') | curves('ts42')
        for label, k in [('Multicast',184),('Union',187),('Bound',300)]:
            series = table['a',label]
            self.assertEqual(series.x[series.y<=.01][0],k)

    def test_correlation_and_saddle_curves(self):
        for name in ('fig7','ts44'):
            for key,line in curves(name).items():
                with self.subTest(command=name,series=key):
                    np.testing.assert_allclose(line.y,references(name)[key].y,rtol=2e-4,atol=1e-28)


if __name__=='__main__':
    unittest.main()
