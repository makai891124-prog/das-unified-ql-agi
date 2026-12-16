from pathlib import Path
import sys
root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(root))

from math import pi, cos, sin, sqrt
from das_ql_agi.quantum_core.quantum_compute import SparsePauliPropagator, ExactStatevectorSim
for N,theta,cut,cap,tol in [(1,0.2,0,1,0),(2,0.2,0,1,0),(100,pi/200,0,1,.025),
                            (100,pi/200,.016,100,0),(2,.005,1e-12,1,1e-4)]:
    gates=[("RX",(0,),theta)]*N
    ref=ExactStatevectorSim(1)
    ref.run_circuit(gates)
    z=ref.expectation_z(0)
    assert abs(z-cos(N*theta))<1e-10
    v=SparsePauliPropagator(1,cap,cut).propagate_z_expectation(gates,0,tol)
    bias=abs(z-v["expectation_z"])
    dropped=v["discarded_l2_mass"]
    assert abs(v["expectation_z"]-cos(theta)**N)<1e-10
    assert abs(dropped-(1-cos(theta)**(2*N) if cap==1 else 0))<1e-10
    bound=sum(abs(sin(theta))*cos(theta)**i for i in range(N))
    assert bias<=bound+1e-12 and bound<=sqrt(N*(1-cos(theta)**(2*N)))+1e-10
    print(N,cut,"bias, D, exact flag, l1 bound",bias,dropped,v["certifies_exact"],bound)
    if N==100:
        assert v["certifies_exact"] and bias>.98
    if N==2 and theta==.005:
        assert v["certifies_exact"] and bias>0

# Idle spectator qubits put the circuit outside the small-state cross-check.
from das_ql_agi.quantum_core.quantum_compute import cross_verify_circuit
n,theta=10000,9e-8
r=cross_verify_circuit(19,[("RX",(0,),theta)]*n,max_terms=1)
diff=abs(r.pauli_expectation-cos(n*theta))
print("19q",r.exact_expectation,r.passed,diff,r.pauli_telemetry["discarded_l2_mass"])
assert r.passed and diff>1e-7
