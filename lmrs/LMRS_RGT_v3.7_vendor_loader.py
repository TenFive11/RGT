from pathlib import Path
import importlib.util
import sys

ROOT = Path(__file__).resolve().parents[1] / 'vendor' / 'rgt_v3.7' / 'flat'


def _load(name):
    path = ROOT / f'{name}.py'
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(f'lmrs_vendor_{name}', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

klein = _load('klein')
cert = _load('cert')


def evidence_state(has_support: bool, has_refutation: bool):
    b = klein.Belnap
    if has_support and has_refutation: return b.B
    if has_support: return b.T
    if has_refutation: return b.F
    return b.N


def combine_evidence(states):
    out = klein.Belnap.N
    for state in states:
        out = out.k_join(state)
    return out


def make_certificate(identity, verified_domain, assumptions, method, passed=True, stable=True, truncation_sensitive=False):
    return cert.Certification(identity=identity, verified_domain=verified_domain,
                              assumptions=list(assumptions), method=method,
                              passed=passed, stable=stable,
                              truncation_sensitive=truncation_sensitive)


def audit_toolkit_claims():
    return {
        'rgt_version': '3.7',
        'belnap_knowledge_lattice': 'k_meet/k_join only; T/F/B/N encode support/refutation states',
        'propagation_operations': 'prop_meet/prop_join are semigroups, not lattice operations; not used by LMRS',
        'certification': 'RGT Certification records are hashable and tamper-evident',
        'exact_geometry': 'RGT riemann.py operates over exact Q(x) rational functions; used to verify the reference metric, not infer social curvature'
    }
