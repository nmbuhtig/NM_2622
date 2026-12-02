import numpy as np
from scipy.optimize import brentq
from numpy.polynomial.hermite import hermgauss


def calc(Z, ep, eb, N=80):

    nodes, weights = hermgauss(N)

    x = nodes * 1.2
    t = nodes * 1.2

    X = x[:, None]
    T = t[None, :]

                                              
                      

    def a(w, sig):

        qx = w*w + 1j*Z
        qt = w*w - 1j*Z

        return (
            w**4 / np.sqrt(qx*qt)
            * (X/qx + 1j*sig*T/qt)
            * np.exp(
                -X*X/(2*qx)
                -T*T/(2*qt)
            )
        )

    ap = a(1, 1) + ep*a(1.5, 1)
    am = a(1, -1) + ep*a(1.5, -1)

    Io = (abs(ap)**2 - abs(am)**2) / 2

                                            
               

    def b(w):

        q = w*w + 0.5j*Z

        field = (
            w / np.sqrt(q)
            * np.exp(-x*x/(2*q))
        )

        derivative = -x/q * field

        return field, derivative

    s = 1 / np.sqrt(2)
    v = 1.5*s

    b0, bx0 = b(s)
    b1, bx1 = b(v)

    B = b0 + eb*b1
    Bx = bx0 + eb*bx1

                                         
                            

    norm = (
        np.sqrt(np.pi)*(s + eb**2*v)
        + 2*eb*np.sqrt(2*np.pi)*s*v
        / np.sqrt(s*s + v*v)
    )

    dp = 2*np.real(B.conj()*Bx) / norm

                                               

    ww = (
        1.2*weights
        * np.exp(nodes**2)
    )

                                             

    temporal_moment = np.sum(
        Io*T*ww[None, :],
        axis=1
    )

    return -np.sum(
        ww*dp*temporal_moment
    )


def root(ep, eb, N, h=1e-4):

                                            

    def derivative(z):

        return (
            calc(z-2*h, ep, eb, N)
            - 8*calc(z-h, ep, eb, N)
            + 8*calc(z+h, ep, eb, N)
            - calc(z+2*h, ep, eb, N)
        ) / (12*h)

    return brentq(
        derivative,
        0.3,
        1.2,
        xtol=1e-11
    )


if __name__ == "__main__":

    cases = [
        (0, 0),
        (0.1, 0),
        (0.25, 0),
        (0, 0.1),
        (0, 0.25),
        (0.25, 0.25)
    ]

    print("Quadrature convergence")
    print("ep     eb     N=32        N=48        N=80")

    for ep, eb in cases:

        values = [
            root(ep, eb, N)
            for N in [32, 48, 80]
        ]

        print(
            ep,
            eb,
            *[f"{z:.9f}" for z in values]
        )

    print("\nDifferentiation convergence")
    print("ep     eb     h=1e-4          h=5e-5")

    for ep, eb in cases:

        z1 = root(ep, eb, 80, 1e-4)
        z2 = root(ep, eb, 80, 5e-5)

        print(
            ep,
            eb,
            f"{z1:.12f}",
            f"{z2:.12f}"
        )