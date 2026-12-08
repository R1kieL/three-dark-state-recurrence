"""Reproduce the three-dark-state recurrence profiles and verification figures."""

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import brentq


class MonitoredReturn:
    """Rank-one projective detection starting in the detector state."""

    def __init__(self, angles, weights):
        self.angles = np.asarray(angles, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        if self.angles.ndim != 1 or self.angles.shape != self.weights.shape:
            raise ValueError("provide one weight per eigenphase")
        if not np.all(np.isfinite(self.angles)):
            raise ValueError("eigenphase angles must be finite")
        if len(self.weights) < 1 or np.any(self.weights <= 0) or not np.isclose(
                self.weights.sum(), 1, rtol=0, atol=2e-14):
            raise ValueError("the weights must be positive and sum to one")
        self.phases = np.exp(-1j * self.angles)
        self.detector = np.sqrt(self.weights)
        size = len(self.weights)
        # A real orthonormal basis for the orthogonal complement of the detector.
        v = self.detector.copy()
        v[0] += 1
        basis = (np.eye(size) - 2*np.outer(v, v)/(v@v))[:, 1:]
        self.compression = basis.T @ (self.phases[:, None]*basis)
        self.injection = basis.T @ (self.phases*self.detector)
        self.readout = (self.phases*self.detector) @ basis

    def window(self, attempts):
        if attempts < 1:
            raise ValueError("the number of attempts must be positive")
        if attempts == 1:
            success = abs(self.weights @ self.phases)**2
            return (1/success, 1., 1-success) if success > 0 else (np.inf, np.nan, 1.)
        cp = np.linalg.matrix_power(self.compression, attempts-1)
        survival = np.linalg.norm(cp @ self.injection)**2
        success = 1-survival
        if success <= 0:
            return np.inf, np.nan, survival
        restart = (len(self.weights) - np.linalg.norm(cp, "fro")**2)/success
        conditional = restart - attempts*survival/success
        return restart, conditional, survival

    def amplitude(self, attempt):
        if attempt < 1:
            raise ValueError("the attempt index must be positive")
        if attempt == 1:
            return self.weights @ self.phases
        cp = np.linalg.matrix_power(self.compression, attempt-2)
        return self.readout @ cp @ self.injection

    def variance(self):
        """Untruncated count variance, for a cyclic nonresonant detector."""
        size = len(self.weights)
        gram = solve_discrete_lyapunov(self.compression, np.eye(size-1))
        return 2*np.trace(gram).real + size*(1-size)


def gap_modes(angles, weights, gaps):
    """Angles and rates from real roots in specified consecutive circular gaps."""
    angles, weights = np.asarray(angles, float), np.asarray(weights, float)
    if np.any(np.diff(angles) <= 0) or angles[-1]-angles[0] >= 2*np.pi:
        raise ValueError("angles must be distinct and sorted in an unwrapped period")
    result = []
    for i in gaps:
        j = (i+1) % len(angles)
        gap = angles[j]-angles[i] + (2*np.pi if j == 0 else 0)
        offsets = (angles-angles[i]+np.pi) % (2*np.pi)-np.pi
        offsets[i], offsets[j] = 0., gap

        def field(y):
            if y == 0:
                return -np.inf
            if y == 1:
                return np.inf
            return weights @ (gap / np.tan((offsets-y*gap)/2))

        fraction = brentq(field, 0., 1., xtol=2e-15)
        shift = fraction*gap
        rate = 4 / (weights @ (1/np.sin((offsets-shift)/2)**2))
        result.append((angles[i]+shift, rate))
    return np.asarray(result)


def profile(dimension, exponents):
    exponents = np.asarray(exponents)
    tails = np.exp(-exponents)
    return dimension - tails.sum(), dimension - ((1+exponents)*tails).sum()


def predicted_amplitude(modes, n):
    angles, rates = modes.T
    return -sum(rates*np.exp(-n*rates/2 - 1j*n*angles))


def conditional_fringe(centers, rates, eps, n):
    """First correction to the conditional mean of a single linear cluster."""
    time = n*eps**2
    total = 0.
    for a in range(len(rates)):
        for b in range(a+1,len(rates)):
            beat = centers[a]-centers[b]
            total += (rates[a]*rates[b] * np.exp(-(rates[a]+rates[b])*time/2)
                      * np.sin(n*eps*beat)/beat)
    return 2*eps*time*total


def symmetric(eps):
    return MonitoredReturn(eps*np.array([-3., -1., 1., 3.]), [.25]*4)


def hierarchical(eps):
    small = eps**2
    return MonitoredReturn([-eps-small, -eps+small, eps-small, eps+small], [.25]*4)


def direct_and_renewal(experiment, cutoff):
    """Step the full projected state and separately solve scalar quantum renewal."""
    state = experiment.detector.copy()
    first = []
    returns = [1+0j]
    renewal = []
    first_moment = 0.
    for n in range(1, cutoff+1):
        evolved = experiment.phases*state
        amplitude = np.vdot(experiment.detector, evolved)
        first.append(amplitude)
        state = evolved-experiment.detector*amplitude
        survival = np.vdot(state, state).real
        returns.append(experiment.weights @ experiment.phases**n)
        renewal.append(returns[n] - np.dot(renewal, returns[n-1:0:-1]))
        first_moment += n*abs(amplitude)**2
        success = 1-survival
        if success > 1e-8:
            expected = ((first_moment+n*survival)/success, first_moment/success, survival)
            assert np.allclose(experiment.window(n), expected, rtol=5e-11, atol=4e-12)
        assert abs(experiment.amplitude(n)-amplitude) < 3e-12
    assert np.max(np.abs(np.array(first)-renewal)) < 4e-12


def high_precision_window(angles, weights, attempts):
    """Sum the full-space conditional density matrices by binary composition."""
    import mpmath as mp

    with mp.workdps(75):
        weights = [mp.mpf(str(w)) for w in weights]
        total = sum(weights)
        weights = [w/total for w in weights]
        dim = len(weights)
        detector = mp.matrix([mp.sqrt(w) for w in weights])
        init = detector*detector.H
        unitary = mp.diag([mp.exp(-1j*mp.mpf(str(theta))) for theta in angles])
        step = (mp.eye(dim)-init)*unitary
        series = init.copy()
        prefix, accumulated = mp.eye(dim), mp.zeros(dim)
        n = attempts
        while n:
            if n & 1:
                accumulated += prefix*series*prefix.H
                prefix = prefix*step
            series = series + step*series*step.H
            step = step*step
            n //= 2
        survival = mp.norm(prefix*detector)**2
        cost = sum(accumulated[i,i].real for i in range(dim))
        return tuple(map(float, (cost/(1-survival),
                                 (cost-attempts*survival)/(1-survival), survival)))


def check_protocols():
    rng = np.random.default_rng(27045)
    cases = []
    for dim in (2, 4, 5, 6, 7):
        for _ in range(4):
            cases.append(MonitoredReturn(rng.uniform(-3,3,dim), rng.dirichlet(np.ones(dim))))
    cases.extend((symmetric(0), symmetric(.011), hierarchical(.05),
                  MonitoredReturn([.4,.4,1.7,1.7,1.7], [.12,.15,.23,.30,.20])))
    for e in cases:
        direct_and_renewal(e, 64)
    print(f"Full measurement recursion, scalar renewal, and block identity agree on "
          f"{len(cases)} systems at 64 cutoffs.")


def check_partitions():
    shapes = (
        ("four", [.31]*4+[2.4], [-2.,-.7,.4,2.8,0.], [.12,.19,.27,.17,.25], (0,1,2)),
        ("three+two", [-1.2]*3+[1.7]*2, [-2.2,.3,1.7,-.9,1.3], [.12,.19,.24,.27,.18], (0,1,3)),
        ("three pairs", [-1.8]*2+[.3]*2+[2.4]*2, [-1.,2.,-.7,1.1,-1.8,.8],
         [.12,.13,.22,.18,.20,.15], (0,2,4)),
    )
    for name, origins, slopes, weights, gaps in shapes:
        worst = []
        variance_errors = []
        for eps in (.08,.04,.02,.01):
            angles = np.array(origins)+eps*np.array(slopes)
            model = MonitoredReturn(angles, weights)
            modes = gap_modes(angles, weights, gaps)
            reflection = np.eye(len(weights))-2*np.outer(model.detector,model.detector)
            spectrum, vectors = np.linalg.eig(reflection * model.phases[None,:])
            for psi, rate in modes:
                index = np.argmin(abs(spectrum-np.exp(-1j*psi)))
                assert abs(spectrum[index]-np.exp(-1j*psi)) < 3e-14
                assert abs(4*abs(np.vdot(model.detector,vectors[:,index]))**2/rate-1)<3e-10
            variance_errors.append(abs(model.variance() / (2*np.sum(1/modes[:,1]))-1))
            errors = []
            for time in (.3,1.,2.5):
                n = round(time/eps**2)
                actual = model.window(n)[:2]
                approx = profile(len(weights), n*modes[:,1])
                errors.extend(abs(np.array(actual)-approx))
                errors.append(n*abs(model.amplitude(n)-predicted_amplitude(modes,n)))
            worst.append(max(errors))
        assert worst[-1]<.025 and worst[-1]<.4*worst[0], (name,worst)
        assert variance_errors[-1]<.001 and variance_errors[-1]<.04*variance_errors[0]
        print(f"{name}: max absolute mean / n-scaled amplitude error at eps=.01 "
              f"{worst[-1]:.6g} (eps=.08: {worst[0]:.6g}).")
    # Change the angular cut so a merging pair straddles it.
    e = MonitoredReturn([-np.pi+.004, -.4, .75, np.pi-.006], [.19,.28,.15,.38])
    old = gap_modes(e.angles, e.weights, (3,))[0]
    new = gap_modes(np.r_[e.angles[1:], e.angles[0]+2*np.pi],
                    np.r_[e.weights[1:], e.weights[0]], (2,))[0]
    assert np.allclose(np.exp(1j*old[0]), np.exp(1j*new[0]))
    assert abs(old[1]/new[1]-1)<1e-11
    # Equal total weights on the three cube roots of unity give a nilpotent
    # two-dimensional fast block at resonance (the bright return occurs at step 3).
    origins = np.repeat(np.arange(3)*2*np.pi/3, 2)
    weights = [1/12,1/4,1/6,1/6,1/5,2/15]
    angles = origins+.006*np.array([-.9,.7,-.8,1.2,-1.4,.9])
    model = MonitoredReturn(angles,weights)
    modes = gap_modes(angles,weights,(0,2,4))
    assert np.allclose(model.window(25000)[:2],profile(6,25000*modes[:,1]),atol=1e-4,rtol=0)
    print("Cyclic angular cut and a defective limiting fast block checked.")


def check_rates_and_widths():
    slopes = np.array([-3.,-1.,1.,3.])
    centers = np.array([-np.sqrt(5),0.,np.sqrt(5)])
    rates = np.array([8/5,9/5,8/5])
    for y, rate in zip(centers,rates):
        assert abs(np.sum(.25/(slopes-y))) < 4e-16
        assert abs(1/np.sum(.25/(slopes-y)**2)-rate) < 2e-15
    for event in (0,1):
        root = brentq(lambda t:profile(4,t*rates)[event]-2.5, .01, 4)
        print(f"Symmetric model, {'restart' if event==0 else 'conditional'} "
              f"half depth: T*eps^2={root:.10f}, HWHM coefficient={np.sqrt(root):.10f}.")

    for eps in (.016,.008,.004,.002):
        for t in (.5,1.,2.):
            n = round(t/eps**2)
            model = symmetric(eps)
            restart, conditional, _ = model.window(n)
            r0, h0 = profile(4, n*eps**2*rates)
            fringe = conditional_fringe(centers,rates,eps,n)
            assert abs(restart-r0)<5*eps**2
            assert abs(conditional-h0-fringe)<2*eps**2
            expected = -eps**2*(1.8*np.exp(-.9*n*eps**2)
                       +3.2*np.exp(-.8*n*eps**2)*np.cos(np.sqrt(5)*n*eps))
            assert n*abs(model.amplitude(n)-expected)<2*eps
    print("Resolved amplitudes and the conditional-mean fringe pass at four detunings.")
    # An asymmetric single cluster checks the correction without the paired frequencies.
    slopes = np.array([-2.2,-.55,.7,2.6])
    weights = np.array([.12,.31,.41,.16])
    centers = [brentq(lambda y:np.sum(weights/(slopes-y)),
                      np.nextafter(left,right), np.nextafter(right,left))
               for left,right in zip(slopes,slopes[1:])]
    rates = np.array([1/np.sum(weights/(slopes-y)**2) for y in centers])
    for eps in (.012,.006,.003):
        for t in (.7,1.4):
            n = round(t/eps**2)
            model = MonitoredReturn(eps*slopes,weights)
            restart, conditional, _ = model.window(n)
            r0, h0 = profile(4, n*eps**2*rates)
            assert abs(restart-r0)<2*eps**2
            assert abs(conditional-h0-conditional_fringe(centers,rates,eps,n))<eps**2
    # Independent full-space, arbitrary-precision checks in the nested example.
    from decimal import Decimal
    for eps, n in ((.02,2500),(.005,8_000_000),(.003,12_345_679_012)):
        model = hierarchical(eps)
        e = Decimal(str(eps))
        hp = high_precision_window([-e-e*e, -e+e*e, e-e*e, e+e*e], model.weights, n)
        modes = gap_modes(model.angles,model.weights,(0,1,2))
        approx = profile(4,n*modes[:,1])
        assert np.allclose(hp[:2], approx, atol=.003,rtol=0), (eps,n,hp,approx)
        if n<10**8:
            assert np.allclose(hp,model.window(n),atol=1e-8,rtol=1e-8)
        print(f"Nested phases eps={eps:g}, T={n:,}: high-precision restart "
              f"{hp[0]:.9f}, conditional {hp[1]:.9f}.")
    eps = .0001
    model = hierarchical(eps)
    modes = gap_modes(model.angles, model.weights, (0,1,2))
    assert np.allclose(modes[:,1]/[2*eps**4,eps**2,2*eps**4],1,atol=6e-7,rtol=0)
    width_convergence = []
    for k in (8, 12, 16, 20):
        t = 2**k
        generic = brentq(lambda e:symmetric(e).window(t)[0]-2.5,.01/np.sqrt(t),2/np.sqrt(t))
        nested = brentq(lambda e:hierarchical(e).window(t)[0]-2.5,.1/t**.25,1.4/t**.25)
        width_convergence.append((generic*np.sqrt(t), nested*t**.25))
        print(f"T={t:8d}: sqrt(T)*HWHM={generic*np.sqrt(t):.7f}, "
              f"T^(1/4)*nested HWHM={nested*t**.25:.7f}.")
    target = (np.log(4/3)/2)**.25
    assert abs(width_convergence[-1][0]-.6452489412)<1e-6
    assert abs(width_convergence[-1][1]-target)<8e-5
    print(f"Nested HWHM limiting coefficient {target:.9f}.")


def check_variance_example():
    centers = [-2.,0.,2.]
    for rates in ([1.,1.,1.],[.5,2.,2.]):
        hamiltonian = np.diag([.3]+centers)
        hamiltonian[0,1:] = hamiltonian[1:,0] = np.sqrt(rates)
        slopes, vectors = np.linalg.eigh(hamiltonian)
        eps = .009
        weights = vectors[0]**2
        measured = MonitoredReturn(slopes*eps,weights)
        modes = gap_modes(slopes*eps,weights,(0,1,2))
        assert np.allclose(modes[:,1]/eps**2,rates,rtol=2e-4)
        assert abs(eps**2*measured.variance()-6)<.002
        print(f"Variance example: rates {rates}, eps^2 Var={eps**2*measured.variance():.7f}, "
              f"limiting restart at T*eps^2=1: {profile(4,np.asarray(rates))[0]:.7f}.")


def check_three_window_inference():
    rates = np.array([.4,1.2,2.5])
    hamiltonian = np.diag([.3,-2.,0.,2.])
    hamiltonian[0,1:] = hamiltonian[1:,0] = np.sqrt(rates)
    slopes, vectors = np.linalg.eigh(hamiltonian)
    n, time = 16384, .6
    experiment = MonitoredReturn(np.sqrt(time/n)*slopes, vectors[0]**2)
    p1,p2,p3 = [4-experiment.window(k*n)[0] for k in (1,2,3)]
    roots = np.roots([1,-p1,(p1**2-p2)/2,-(p1**3-3*p1*p2+2*p3)/6])
    recovered = np.sort(-np.log(roots)/time)
    assert np.max(abs(recovered-rates)) < .0005
    print("Three-window recovered rates:", ", ".join(f"{v:.6f}" for v in recovered))

    n = 8192
    experiment = symmetric(1/np.sqrt(n))
    state = experiment.detector.copy()
    cost, second = 1., 1.
    for k in range(1, n+1):
        evolved = experiment.phases*state
        state = evolved-experiment.detector*np.vdot(experiment.detector,evolved)
        survival = np.vdot(state,state).real
        if k<n:
            cost += survival
            second += (2*k+1)*survival
    mean = cost/(1-survival)
    variance = (second+2*n*survival*mean)/(1-survival) - mean**2
    x = np.array([1.6,1.8,1.6])
    prediction = 2*np.sum((1-(1+x)*np.exp(-x))/x)
    assert abs(variance/n-prediction) < .0003
    print(f"Restart sampling variance / T: at T=8192 {variance/n:.7f}, "
          f"limiting coefficient {prediction:.7f}.")


def make_figures(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False})
    teal, plum, gold, ink = "#166473", "#8e3e65", "#ad6827", "#323f4e"
    meta = {"CreationDate":None,"ModDate":None}
    fig, (left,right) = plt.subplots(1,2,figsize=(7.15,2.85))
    fig.subplots_adjust(left=.085,right=.984,bottom=.20,top=.86,wspace=.34)
    x = np.linspace(0,2.2,270)
    rates = np.array([1.6,1.8,1.6])
    profiles = np.array([profile(4,xi*xi*rates) for xi in x])
    for event, (color,label) in enumerate(((teal,"Restart"),(plum,"Conditional"))):
        left.plot(x,profiles[:,event],color=color,lw=1.8,label=label)
        points = np.linspace(.1,2.1,15)
        left.plot(points, [symmetric(v/16).window(256)[event] for v in points],
                  "o",color=color,mfc="white",ms=3.0,mew=.8)
    left.set(xlim=(0,2.2),ylim=(.92,4.14),xticks=[0,.5,1,1.5,2],yticks=[1,2,3,4],
             xlabel=r"Scaled detuning  $|\epsilon|\sqrt{T}$", ylabel="Mean attempts")
    left.legend(frameon=False,loc="lower right",fontsize=8)
    left.set_title("(a)  Four phases coalescing",loc="left",fontsize=10,fontweight="bold")
    eps = .03
    n = np.arange(850,1161)
    y = n*eps**2
    wave = (1.8*np.exp(-.9*y)+3.2*np.exp(-.8*y)*np.cos(np.sqrt(5)*n*eps))**2
    right.plot(n,wave,color=gold,lw=1.7,label="Three-mode prediction")
    model = symmetric(eps)
    sampled = n[::5]
    right.plot(sampled, [abs(model.amplitude(int(i)))**2/eps**4 for i in sampled],
               "o",color=ink,mfc="white",ms=2.6,mew=.7,label="Exact evolution")
    right.legend(frameon=False,fontsize=7.5,loc="upper right")
    right.set(xlim=(850,1160),xticks=[850,950,1050,1150],ylim=(-.16,max(wave)*1.32),
              xlabel="Detection attempt  $n$",ylabel=r"$F_n/\epsilon^4$")
    right.set_title("(b)  Resolved interference",loc="left",fontsize=10,fontweight="bold")
    fig.savefig(directory/"return_profiles.pdf",metadata=meta)
    plt.close(fig)

    fig, (left,right) = plt.subplots(1,2,figsize=(7.15,2.85))
    fig.subplots_adjust(left=.085,right=.984,bottom=.20,top=.86,wspace=.34)
    eps_grid = np.geomspace(1.5e-4,.35,190)
    for n,color,label in ((2**12,gold,r"$T=2^{12}$"),(2**20,teal,r"$T=2^{20}$")):
        line = 4-np.exp(-n*eps_grid**2)-2*np.exp(-2*n*eps_grid**4)
        left.semilogx(eps_grid,line,color=color,lw=1.7,label=label)
        es = eps_grid[::7]
        left.plot(es,[hierarchical(e).window(n)[0] for e in es],"o",color=color,
                  mfc="white",ms=2.8,mew=.8)
    left.axhline(2,color="#a5afb5",lw=.65,ls=":",zorder=0)
    left.set(xlim=(eps_grid[0],eps_grid[-1]),ylim=(.92,4.12),yticks=[1,2,3,4],
             xlabel=r"Detuning  $|\epsilon|$",ylabel="Restart mean")
    left.legend(frameon=False,fontsize=8,loc="upper left")
    left.set_title("(a)  An intermediate plateau",loc="left",fontsize=10,fontweight="bold")
    ts = np.geomspace(2**8,2**20,80)
    right.loglog(ts,.6452489412/np.sqrt(ts),color=plum,lw=1.7,label=r"Linear splitting  $T^{-1/2}$")
    right.loglog(ts,(np.log(4/3)/(2*ts))**.25,color=teal,lw=1.7,label=r"Nested splitting  $T^{-1/4}$")
    for model, power, color in ((symmetric,.5,plum),(hierarchical,.25,teal)):
        tvals = [2**k for k in range(8,21,2)]
        widths = [brentq(lambda e:model(e).window(t)[0]-2.5,.01/t**power,2/t**power)
                  for t in tvals]
        right.plot(tvals,widths,"o",color=color,mfc="white",ms=3.3,mew=.8)
    right.set(xlabel="Attempts per run  $T$",ylabel="Half width at half depth")
    right.legend(frameon=False,fontsize=7.5,loc="lower left")
    right.set_title("(b)  Width from exact evolution",loc="left",fontsize=10,fontweight="bold")
    fig.savefig(directory/"nested_widths.pdf",metadata=meta)
    fig.savefig(directory/"nested_widths.png",dpi=168,metadata={"Software":"Matplotlib"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures",type=Path,help="regenerate both vector figures")
    args = parser.parse_args()
    check_protocols()
    check_partitions()
    check_rates_and_widths()
    check_variance_example()
    check_three_window_inference()
    if args.figures:
        make_figures(args.figures)
        print("Figures written to",args.figures)


if __name__ == "__main__":
    main()
