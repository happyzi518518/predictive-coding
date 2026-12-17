"""Frozen Type III dynamics and local fixed-point checks, including partial clamping."""

import numpy as np


class FrozenTypeIII:
    def __init__(self, checkpoint, tau):
        self.dims = tuple(int(n) for n in checkpoint["dims"])
        assert self.dims == (20, 3, 5)
        assert np.array_equal(checkpoint["activation"], [0, 0, 1])
        assert np.array_equal(checkpoint["weights"], checkpoint["feedback"])
        self.x = slice(0, self.dims[0])
        self.y = slice(self.dims[0], sum(self.dims[:2]))
        self.z = slice(sum(self.dims[:2]), sum(self.dims))
        self.size = sum(self.dims)
        self.tau = tau
        self.bias = checkpoint["bias"].copy()
        self.prediction = np.zeros((self.size, self.size))
        self.identity = np.eye(self.size)
        self.tag_only = np.zeros(self.size, dtype=bool)
        self.tag_only[self.y] = True
        layers = (self.x, self.y, self.z)
        pos = 0
        for source, target in checkpoint["edges"]:
            count = self.dims[source]*self.dims[target]
            self.prediction[layers[target], layers[source]] = checkpoint["weights"][pos:pos+count].reshape(
                self.dims[target], self.dims[source])
            pos += count
        assert pos == len(checkpoint["weights"])

    def rhs(self, v, e, fixed):
        """Unscaled synchronous slopes. Projection is encoded by zero slopes on fixed entries."""
        z = np.tanh(v[:, self.z])
        source = v.copy()
        source[:, self.z] = z
        residual = v - source @ self.prediction.T - self.bias
        correction = e @ self.prediction
        correction[:, self.z] *= 1 - z*z
        dv = correction - e
        dv *= ~fixed
        return dv, residual - e

    def integrate(self, value, error, fixed, dt, times, method="rk4"):
        assert tuple(times) == tuple(sorted(set(times))) and all(t >= 0 for t in times)
        assert all(abs(t/dt - round(t/dt)) < 1e-8 for t in times)
        stages = {round(t/dt): t for t in times}
        v, e = value.copy(), error.copy()
        fixed = np.broadcast_to(fixed, v.shape)
        h = dt/self.tau
        snapshots = {}
        for step in range(round(times[-1]/dt)+1):
            a, b = self.rhs(v, e, fixed)
            if step in stages:
                speed = np.sqrt((np.square(a).sum(1) + np.square(b).sum(1)) /
                                (2*self.size - fixed.sum(1)))/self.tau
                assert np.array_equal(v[fixed], value[fixed])
                snapshots[stages[step]] = (v.copy(), e.copy(), speed)
                if step == round(times[-1]/dt):
                    break
            if method == "euler":
                v += h*a
                e += h*b
            else:
                a2, b2 = self.rhs(v+h/2*a, e+h/2*b, fixed)
                a3, b3 = self.rhs(v+h/2*a2, e+h/2*b2, fixed)
                a4, b4 = self.rhs(v+h*a3, e+h*b3, fixed)
                v += h/6*(a+2*a2+2*a3+a4)
                e += h/6*(b+2*b2+2*b3+b4)
        return snapshots

    def residual_and_derivatives(self, values, fixed):
        z = np.tanh(values[self.z])
        source = values.copy()
        source[self.z] = z
        prime = np.ones(self.size)
        prime[self.z] = 1-z*z
        second = np.zeros(self.size)
        second[self.z] = -2*z*prime[self.z]
        residual = values - self.prediction @ source - self.bias
        jac = (self.identity - self.prediction*prime[None, :])[:, ~fixed]
        curv = -(second * (residual @ self.prediction))[~fixed]
        return residual, jac, curv

    def relax_to_candidate(self, value, fixed):
        """Find a local residual stationary point; certify it in the actual two-state dynamics."""
        value = value.copy()
        free = ~fixed
        eye = np.eye(free.sum())
        for _ in range(90):
            residual, jac, curv = self.residual_and_derivatives(value, fixed)
            gradient = jac.T @ residual
            if np.linalg.norm(gradient, ord=np.inf) < 1e-9:
                break
            hessian = jac.T @ jac + np.diag(curv)
            shift = max(0., 1e-4 - np.linalg.eigvalsh(hessian)[0])
            direction = np.linalg.solve(hessian + shift * eye, -gradient)
            direction /= max(1., np.linalg.norm(direction)/2)
            squared = residual @ residual
            candidate = value.copy()
            for power in range(24):
                alpha = 2.**(-power)
                candidate[free] = value[free]+alpha*direction
                candidate_r, _, _ = self.residual_and_derivatives(candidate, fixed)
                if candidate_r @ candidate_r < squared + 1e-4*alpha*(gradient @ direction):
                    value = candidate
                    break
            else:
                break
        residual, jac, curv = self.residual_and_derivatives(value, fixed)
        full_jac = np.block([[-np.diag(curv), -jac.T], [jac, -self.identity]])/self.tau
        max_real = np.linalg.eigvals(full_jac).real.max()
        full_gap = np.linalg.norm(jac.T @ residual, ord=np.inf)/self.tau
        return value, residual, float(full_gap), float(max_real)

    def check_jacobian(self, value, fixed):
        r, jac, curv = self.residual_and_derivatives(value, fixed)
        free = ~fixed
        analytic = np.block([[-np.diag(curv), -jac.T], [jac, -self.identity]])/self.tau
        direction = np.random.default_rng(321).normal(size=free.sum()+self.size)
        vel = np.zeros(self.size)
        vel[free] = direction[:free.sum()]
        delta_e = direction[free.sum():]
        eps = 1e-6
        plus = self.rhs((value+eps*vel)[None], (r+eps*delta_e)[None], fixed)
        minus = self.rhs((value-eps*vel)[None], (r-eps*delta_e)[None], fixed)
        numerical = np.r_[(plus[0]-minus[0])[0, free], (plus[1]-minus[1])[0]]/(2*eps*self.tau)
        error = np.max(np.abs(analytic@direction-numerical))
        assert error < 1e-7
        return float(error)
