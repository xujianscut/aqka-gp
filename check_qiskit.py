import numpy as np, data
from qiskit.circuit.library import ZZFeatureMap,PauliFeatureMap
from qiskit.quantum_info import Statevector
x=np.random.default_rng(1).uniform(0,np.pi,(3,4))
K=lambda fm:np.array([[abs(np.vdot(Statevector(fm.assign_parameters(list(a))).data,Statevector(fm.assign_parameters(list(b))).data))**2 for a in x] for b in x])
for k,e in (('full','full'),('linear','linear')): print(k,np.abs(K(ZZFeatureMap(4,reps=2,entanglement=e))-data.qk(x,x,k)).max())
print('Pauli[Z,ZZ] vs ZZ-full',np.abs(K(PauliFeatureMap(4,reps=2,paulis=['Z','ZZ']))-K(ZZFeatureMap(4,reps=2,entanglement='full'))).max())
