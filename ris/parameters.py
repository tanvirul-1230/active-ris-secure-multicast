"""Physical inputs from Table II. Distances in metres, powers in mW."""
from dataclasses import dataclass
from math import dist, pi


@dataclass(frozen=True)
class Parameters:
    source: tuple = (0, -60)
    surface: tuple = (300, 10)
    region: tuple = (300, 0)
    radius: float = 50.
    carrier_ghz: float = 5.
    loss_db: float = 37.3
    exponent: float = 2.2
    user_m: float = 10.
    site_m: float = 10.
    noise_dbm: float = -100.
    power_dbm: float = 10.
    fraction: float = .99
    gain_db: float = 30.
    K: int = 256
    M: int = 4
    A: int = 2
    N: int = 2
    B: int = 2
    rate: float = 1.
    pilots: int = 8

    def path(self, metres):
        """Power attenuation in Table II, Eq. (19)."""
        return 10**(-self.loss_db / 10) * metres**(-self.exponent)

    def loads(self, k=None, power=None, site=None):
        """Return kappa, d_L and d_E from Eqs. (5), (6), (19)."""
        k = self.K if k is None else k
        site = self.site_m if site is None else site
        total = 10**((self.power_dbm if power is None else power) / 10)
        source = total * self.fraction
        noise = 10**(self.noise_dbm / 10)
        incident = source * self.path(dist(self.source, self.surface))
        gain = min(10**(self.gain_db / 10), (total-source)/(k*(incident+noise)))
        return noise/incident, 1/(gain*self.path(self.user_m)), 1/(gain*self.path(site))


BASE = Parameters()
KAPPA, DL, DE = BASE.loads()
FAR = BASE.loads(site=20)[2]
P0 = pi**2/16  # p_0 in (49)
THETA = 2**BASE.rate
MODES = ('NC-SC', 'NC-MRC', 'C-SC', 'C-MRC', 'FC')
TOLERANCES = (.001, .01, .05)
SIZES = (2, 3, 4, 6, 8, 12, 16, 24, 32)
SEED = 71224
BLOCKS = 2048
