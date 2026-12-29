"""Run scikit-rf as an external oracle for the tests of sparam.

Usage: scikit_rf_oracle.py {convert|connect|innerconnect|interpolate|groupdelay|time|fit|sfit|noise|trl|deembed} < request > response

Requests and responses are whitespace-separated text. A matrix is N*N
"real imaginary" pairs in row-major order, rows being response ports.

convert: any number of records
    OP N SAMPLES  z0[N]  new_z0[N]  matrix[SAMPLES]
with OP one of s2z, s2y, z2s, y2s, renorm, se2gmm. new_z0 is read by renorm,
and by se2gmm, which takes N // 2 pairs of adjacent ports and fails unless
new_z0 are the mixed-mode references scikit-rf arrives at.
The response holds the SAMPLES result matrices of every record in order.

connect or innerconnect: one record
    SAMPLES  frequency_hz[SAMPLES]
    one network (innerconnect) or two (connect), each N z0[N] matrix[SAMPLES]
    PAIRS (port_a port_b)[PAIRS]
The response gives the remaining references and scattering matrices in input
port order, A before B. Supply at least one pair (one for innerconnect),
using original, zero-based indices.

interpolate: any number of records
    N SAMPLES REQUESTS KIND  z0[N]  frequency_hz[SAMPLES]  requested_hz[REQUESTS]  matrix[SAMPLES]
with KIND linear, or polar for linear interpolation of magnitude and phase
(scikit-rf's default coordinates are "cart"). The request must be increasing,
scikit-rf rejects any other order. The response holds the REQUESTS result
matrices of every record in order.

groupdelay: any number of records
    N SAMPLES  z0[N]  frequency_hz[SAMPLES]  matrix[SAMPLES]
The response holds, for every entry of every record in row-major order, the
SAMPLES group delays in seconds.

time: any number of records
    N SAMPLES WINDOW BETA  z0[N]  frequency_hz[SAMPLES]  matrix[SAMPLES]
with WINDOW boxcar, hann, hamming or kaiser (BETA is read by kaiser only). The
frequencies must start at DC. The response holds, for every entry of every
record in row-major order, the time axis, the impulse response and the step
response, unpadded, 2 * SAMPLES - 1 numbers each.

fit: one record of admittance samples
    N SAMPLES REAL_POLES POLE_PAIRS  z0[N]  frequency_hz[SAMPLES]  matrix[SAMPLES]
The response holds the fitted admittance matrix at every sample frequency.

sfit: one record of scattering samples
    N SAMPLES REQUESTS REAL_POLES POLE_PAIRS
    z0[N]  frequency_hz[SAMPLES]  requested_hz[REQUESTS]  matrix[SAMPLES]
The response holds the fitted scattering matrix at every requested frequency.

noise: any number of records
    SAMPLES SOURCES  frequency_hz[SAMPLES]
    two noisy two-ports A and B, each z0[2] matrix[SAMPLES] and then
    (nfmin_db gamma_opt_re gamma_opt_im rn_ohms)[SAMPLES]
    new_z0[2]  (source_re source_im)[SOURCES], source impedances in ohms
The response holds, for A renormalized to new_z0 and then for the cascade of
A and B: per sample nfmin_db, gamma_opt_re, gamma_opt_im and rn_ohms, then the
linear noise factor of every source (all samples of one source together). The
cascade is followed by its SAMPLES scattering matrices.

trl: one record, measurements already renormalized to the common real z0
    SAMPLES LINES  frequency_hz[SAMPLES]  z0 velocity_estimate
    length_m[1+LINES] (thru first)
    matrix[SAMPLES] for each of thru, reflect, lines and measured DUT
The reflect hint is a short. Returns corrected DUT S, then complex gamma.

deembed: one record
    SAMPLES  frequency_hz[SAMPLES]
    measurement, open and short two-ports, each z0[2] matrix[SAMPLES]
The response holds the SAMPLES corrected scattering matrices of the open, short,
open-short and short-open de-embeddings, in that order.

The wave convention is s_def="power" (Kurokawa power waves) with one real
reference impedance per port.
"""

import sys

import numpy as np
import skrf
from skrf.calibration import deembedding
from skrf.network import renormalize_s, s2y, s2z, y2s, z2s
from skrf.vectorFitting import VectorFitting

S_DEF = "power"


class Tokens:
    def __init__(self, text):
        self.items = text.split()
        self.next = 0

    def done(self):
        return self.next == len(self.items)

    def take(self, count):
        if self.next + count > len(self.items):
            raise ValueError("truncated request")
        items = self.items[self.next : self.next + count]
        self.next += count
        return items

    def integers(self, count):
        return [int(item) for item in self.take(count)]

    def reals(self, count):
        return np.array([float(item) for item in self.take(count)])

    def matrices(self, samples, ports):
        pairs = self.reals(2 * samples * ports * ports).reshape(-1, 2)
        return (pairs[:, 0] + 1j * pairs[:, 1]).reshape(samples, ports, ports)


def write(matrices):
    for value in np.asarray(matrices).ravel():
        print(repr(float(value.real)), repr(float(value.imag)))


def convert(tokens):
    while not tokens.done():
        operation = tokens.take(1)[0]
        ports, samples = tokens.integers(2)
        z0 = tokens.reals(ports)
        new_z0 = tokens.reals(ports)
        matrix = tokens.matrices(samples, ports)
        if operation == "s2z":
            write(s2z(matrix, z0, s_def=S_DEF))
        elif operation == "s2y":
            write(s2y(matrix, z0, s_def=S_DEF))
        elif operation == "z2s":
            write(z2s(matrix, z0, s_def=S_DEF))
        elif operation == "y2s":
            write(y2s(matrix, z0, s_def=S_DEF))
        elif operation == "renorm":
            write(renormalize_s(matrix, z0, new_z0, s_def=S_DEF))
        elif operation == "se2gmm":
            network = skrf.Network(
                f=np.arange(1, samples + 1),
                f_unit="hz",
                s=matrix,
                z0=z0,
                s_def=S_DEF,
            )
            network.se2gmm(ports // 2)
            if not np.allclose(network.z0, new_z0, rtol=1e-12, atol=0.0):
                raise ValueError(f"mode references {network.z0[0]} != {new_z0}")
            write(network.s)
        else:
            raise ValueError(f"unknown operation {operation!r}")


def connection(tokens, inner):
    samples, = tokens.integers(1)
    hz = tokens.reals(samples)

    def network(prefix):
        ports, = tokens.integers(1)
        z0 = tokens.reals(ports)
        net = skrf.Network(
            f=hz, f_unit="hz", s=tokens.matrices(samples, ports), z0=z0, s_def=S_DEF
        )
        net.port_names = [f"{prefix}{i}" for i in range(ports)]
        return net

    a = network("a")
    b = a if inner else network("b")
    count, = tokens.integers(1)
    if count < 1 or (inner and count != 1):
        raise ValueError("invalid number of port pairs")
    pairs = [tokens.integers(2) for _ in range(count)]
    if not tokens.done():
        raise ValueError("trailing data in request")
    joined = {name for p, q in pairs for name in (a.port_names[p], b.port_names[q])}
    original = a.port_names if inner else a.port_names + b.port_names
    result = a
    for i, (p, q) in enumerate(pairs):
        if i == 0 and not inner:
            result = skrf.network.connect(a, p, b, q)
        else:
            left = result.port_names.index(a.port_names[p])
            right = result.port_names.index(b.port_names[q])
            result = skrf.network.innerconnect(result, left, right)
    order = [result.port_names.index(name) for name in original if name not in joined]
    print(*result.z0[0, order].real)
    write(result.s[:, order, :][:, :, order])


def interpolate(tokens):
    while not tokens.done():
        ports, samples, requests = tokens.integers(3)
        kind = tokens.take(1)[0]
        z0 = tokens.reals(ports)
        hz = tokens.reals(samples)
        requested = tokens.reals(requests)
        net = skrf.Network(
            f=hz, f_unit="hz", s=tokens.matrices(samples, ports), z0=z0, s_def=S_DEF
        )
        frequency = skrf.Frequency.from_f(requested, unit="hz")
        if kind == "polar":
            result = net.interpolate(frequency, coords="polar")
        else:
            result = net.interpolate(frequency, kind=kind)
        write(result.s)


def entries(tokens, ports, samples):
    """One 1-port network per matrix entry, in row-major order."""
    z0 = tokens.reals(ports)
    hz = tokens.reals(samples)
    matrix = tokens.matrices(samples, ports)
    for i in range(ports):
        for j in range(ports):
            yield skrf.Network(
                f=hz, f_unit="hz", s=matrix[:, i, j], z0=z0[i], s_def=S_DEF
            )


def write_reals(values):
    for value in np.asarray(values).ravel():
        print(repr(float(value.real)))


def group_delay(tokens):
    while not tokens.done():
        ports, samples = tokens.integers(2)
        for net in entries(tokens, ports, samples):
            write_reals(net.group_delay)


def time_domain(tokens):
    while not tokens.done():
        ports, samples = tokens.integers(2)
        window = tokens.take(1)[0]
        beta = tokens.reals(1)[0]
        if window == "kaiser":
            window = ("kaiser", beta)
        for net in entries(tokens, ports, samples):
            if net.f[0] != 0:
                raise ValueError("the time-domain grid must start at DC")
            time, impulse = net.impulse_response(window=window, pad=0)
            step_time, step = net.step_response(window=window, pad=0)
            if not np.array_equal(time, step_time):
                raise ValueError("impulse and step time axes differ")
            write_reals(time)
            write_reals(impulse)
            write_reals(step)


def fit(tokens):
    ports, samples, real_poles, pole_pairs = tokens.integers(4)
    z0 = tokens.reals(ports)
    frequencies = tokens.reals(samples)
    admittance = tokens.matrices(samples, ports)
    if not tokens.done():
        raise ValueError("trailing data in request")
    network = skrf.Network(
        f=frequencies,
        f_unit="hz",
        s=y2s(admittance, z0, s_def=S_DEF),
        z0=z0,
        s_def=S_DEF,
    )
    fitting = VectorFitting(network)
    # Fit Y, as sparam does. The samples carry no DC point to enforce.
    fitting.vector_fit(
        n_poles_real=real_poles,
        n_poles_cmplx=pole_pairs,
        init_pole_spacing="log",
        parameter_type="y",
        fit_constant=True,
        fit_proportional=True,
        enforce_dc=False,
    )
    response = np.empty((samples, ports, ports), dtype=complex)
    for row in range(ports):
        for column in range(ports):
            response[:, row, column] = fitting.get_model_response(
                row, column, frequencies
            )
    write(response)


def scattering_fit(tokens):
    ports, samples, requests, real_poles, pole_pairs = tokens.integers(5)
    z0 = tokens.reals(ports)
    frequencies = tokens.reals(samples)
    requested = tokens.reals(requests)
    scattering = tokens.matrices(samples, ports)
    if not tokens.done():
        raise ValueError("trailing data in request")
    network = skrf.Network(
        f=frequencies, f_unit="hz", s=scattering, z0=z0, s_def=S_DEF
    )
    fitting = VectorFitting(network)
    fitting.vector_fit(
        n_poles_real=real_poles,
        n_poles_cmplx=pole_pairs,
        init_pole_spacing="log",
        parameter_type="s",
        fit_constant=True,
        fit_proportional=False,
        enforce_dc=False,
    )
    response = np.empty((requests, ports, ports), dtype=complex)
    for row in range(ports):
        for column in range(ports):
            response[:, row, column] = fitting.get_model_response(row, column, requested)
    write(response)


def noise(tokens):
    while not tokens.done():
        samples, sources = tokens.integers(2)
        hz = tokens.reals(samples)
        frequency = skrf.Frequency.from_f(hz, unit="hz")

        def network():
            z0 = tokens.reals(2)
            net = skrf.Network(
                f=hz, f_unit="hz", s=tokens.matrices(samples, 2), z0=z0, s_def=S_DEF
            )
            rows = tokens.reals(4 * samples).reshape(samples, 4)
            net.set_noise_a(
                frequency,
                nfmin_db=rows[:, 0],
                gamma_opt=rows[:, 1] + 1j * rows[:, 2],
                rn=rows[:, 3],
            )
            return net

        a = network()
        b = network()
        new_z0 = tokens.reals(2)
        pairs = tokens.reals(2 * sources).reshape(sources, 2)
        renormalized = a.copy()
        renormalized.renormalize(new_z0, s_def=S_DEF)
        cascade = skrf.network.connect(a, 1, b, 0)
        for net in (renormalized, cascade):
            rows = zip(net.nfmin_db, net.g_opt, net.rn)
            for nfmin_db, gamma, rn in rows:
                print(*(float(v) for v in (nfmin_db, gamma.real, gamma.imag, rn)))
            for re, im in pairs:
                print(*(float(v) for v in np.real(net.nf(complex(re, im)))))
        write(cascade.s)


def trl(tokens):
    from skrf.calibration import NISTMultilineTRL, TRL

    samples, lines = tokens.integers(2)
    hz = tokens.reals(samples)
    z0, velocity = tokens.reals(2)
    lengths = tokens.reals(lines + 1)

    def network(s):
        return skrf.Network(f=hz, f_unit="hz", s=s, z0=z0, s_def=S_DEF)

    measured = [network(tokens.matrices(samples, 2)) for _ in range(lines + 2)]
    dut = network(tokens.matrices(samples, 2))
    if not tokens.done():
        raise ValueError("trailing TRL measurements")
    matched = network(np.zeros((samples, 1, 1), dtype=complex))
    switches = (matched, matched)
    if lines == 1:
        # TRL places its planes at the thru midpoint. A flush thru aligns
        # them with sparam's fixture ends. Only phase is supplied to TRL.
        if lengths[0] != 0:
            raise ValueError("the TRL comparison requires a flush thru")
        phase = 2 * np.pi * hz * lengths[1] / velocity
        approx = np.zeros((samples, 2, 2), dtype=complex)
        approx[:, 0, 1] = approx[:, 1, 0] = np.exp(-1j * phase)
        cal = TRL(measured, ideals=[None, -1, network(approx)], switch_terms=switches)
        # TRL reports the solved standard as a network. Recover gamma from
        # its measured one-way transmission, on the requested phase branch.
        cal.run()
        transmission = cal.ideals[-1].s[:, 1, 0]
        angle = -np.angle(transmission)
        angle += 2 * np.pi * np.rint((phase - angle) / (2 * np.pi))
        gamma = (-np.log(np.abs(transmission)) + 1j * angle) / lengths[1]
    else:
        # NISTMultilineTRL accounts for thru length internally. ref_plane=0
        # leaves its planes at the physical line ends.
        cal = NISTMultilineTRL(
            measured, Grefls=[-1], l=lengths, er_est=(299792458.0 / velocity)**2,
            ref_plane=0, z0_ref=z0, z0_line=z0, gamma_root_choice="estimate",
            switch_terms=switches,
        )
        gamma = cal.gamma
    write(cal.apply_cal(dut).s)
    write(gamma)


def deembed(tokens):
    (samples,) = tokens.integers(1)
    frequencies = tokens.reals(samples)
    measured, opened, shorted = (
        skrf.Network(
            frequency=skrf.Frequency.from_f(frequencies, unit="hz"),
            z0=tokens.reals(2),
            s=tokens.matrices(samples, 2),
            s_def=S_DEF,
        )
        for _ in range(3)
    )
    for method in (
        deembedding.Open(opened),
        deembedding.Short(shorted),
        deembedding.OpenShort(opened, shorted),
        deembedding.ShortOpen(shorted, opened),
    ):
        write(method.deembed(measured).s)


if __name__ == "__main__":
    mode = sys.argv[1]
    tokens = Tokens(sys.stdin.read())
    if mode in ("connect", "innerconnect"):
        connection(tokens, inner=(mode == "innerconnect"))
    else:
        modes = {
            "convert": convert,
            "interpolate": interpolate,
            "groupdelay": group_delay,
            "time": time_domain,
            "fit": fit,
            "sfit": scattering_fit,
            "noise": noise,
            "trl": trl,
            "deembed": deembed,
        }
        modes[mode](tokens)
