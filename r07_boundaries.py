import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def born(Zc, u, Zf, DX, DT, dX, dT, sX, sT):

    def integrand(Z):
        A = 1 + DX**2 * Z**2
        B = 1 + DT**2 * Z**2

        S = sX**2 + dX**2 * Z**2 / sX**2
        W = sT**2 + dT**2 * Z**2 / sT**2

        m = u * (Zc - Z)

        return (
            2 * (DT - DX) * Z * m
            / ((A + S) * (B + W))**1.5
            * np.exp(-m**2 / (B + W))
        )

    points = [Zc] if 0 < Zc < Zf else None

    return quad(
        integrand,
        0,
        Zf,
        epsabs=1e-13,
        epsrel=1e-11,
        points=points
    )[0]


def run(name, u, parameters, lengths):

    print("\n", name)

    DX, DT, dX, dT, sX, sT = parameters

    alpha = 1 + sX**2
    eta = DX**2 + dX**2 / sX**2

    Z0 = np.sqrt(alpha / (2 * eta))

    print("Leading reversal:", Z0)
    print("Zf          Born reversal")

    for Zf in lengths:

        root = brentq(
            lambda Zc: born(
                Zc, u, Zf, *parameters
            ),
            0,
            Zf,
            xtol=1e-14
        )

        print(f"{Zf:5.2f}       {root:.12f}")


if __name__ == "__main__":

    run(
        "Dimensionless planar benchmark",
        16,
        (1, -1, 0.5, -0.5,
         1 / np.sqrt(2), 1 / np.sqrt(2)),
        [0.4, 0.6, 0.75, 0.9, 1.1, 1.4, 2.5]
    )

    run(
        "Physical planar benchmark",
        14.3,
        (1, -0.09, 2.023, -0.0334, 1, 1),
        [0.25, 0.4, 0.5, 0.65, 0.8, 1.4, 2.5]
    )