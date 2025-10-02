# cantilever_2D_with_atmd_compare.py
# SI units: m, N, Pa, kg/m^3, s

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.collections as mc

from fmpy import read_model_description, extract
from fmpy.fmi2 import FMU2Slave

# ----------------- FE utilities -----------------
def shapeQ4(xi, eta):
    N = 0.25*np.array([(1-xi)*(1-eta),
                       (1+xi)*(1-eta),
                       (1+xi)*(1+eta),
                       (1-xi)*(1+eta)])
    dN_dxi = 0.25*np.array([[-(1-eta), -(1-xi)],
                            [ (1-eta), -(1+xi)],
                            [ (1+eta),  (1+xi)],
                            [-(1+eta),  (1-xi)]])
    return N, dN_dxi

def Bmatrix(dN_dxi, coords):
    J = dN_dxi.T @ coords
    invJ = np.linalg.inv(J)
    dN_dx = dN_dxi @ invJ
    B = np.zeros((3, 8))
    for i in range(4):
        B[0, 2*i    ] = dN_dx[i, 0]
        B[1, 2*i + 1] = dN_dx[i, 1]
        B[2, 2*i    ] = dN_dx[i, 1]
        B[2, 2*i + 1] = dN_dx[i, 0]
    detJ = np.linalg.det(J)
    return B, detJ

# ----------------- FMU wrappers -----------------
class FMUScalarOut:
    """Co-Sim FMU with one Real output (name 'F' by default)."""
    def __init__(self, fmu_path, out_name='F', params=None, start_time=0.0, instance='fmu'):
        md = read_model_description(fmu_path)  # set validate=False if your FMU lacks some metadata
        co = md.coSimulation
        if co is None:
            raise RuntimeError(f"{fmu_path} is not a Co-Simulation FMU.")
        unzipdir = extract(fmu_path)
        self.cs = FMU2Slave(guid=md.guid, unzipDirectory=unzipdir,
                            modelIdentifier=co.modelIdentifier, instanceName=instance)
        self.cs.instantiate()
        self.cs.setupExperiment(startTime=start_time)
        self.cs.enterInitializationMode()
        if params:
            for k, v in params.items():
                var = next((x for x in md.modelVariables if x.name == k), None)
                if var is None: continue
                if var.type == 'Real':     self.cs.setReal([var.valueReference],[float(v)])
                elif var.type == 'Integer':self.cs.setInteger([var.valueReference],[int(v)])
                elif var.type == 'Boolean':self.cs.setBoolean([var.valueReference],[bool(v)])
                elif var.type == 'String': self.cs.setString([var.valueReference],[str(v)])
        var_out = next((x for x in md.modelVariables if x.name == out_name), None)
        if var_out is None:
            outs = [v for v in md.modelVariables if v.causality == 'output' and v.type == 'Real']
            if not outs: raise RuntimeError("No Real outputs found in FMU.")
            var_out = outs[0]
        self.vr_out = var_out.valueReference
        self.cs.exitInitializationMode()

    def step_get(self, t, dt):
        self.cs.doStep(currentCommunicationPoint=float(t), communicationStepSize=float(dt))
        return float(self.cs.getReal([self.vr_out])[0])

class ATMDCoSim:
    """ATMD FMU: inputs w_tip, wdot_tip; output F_act; parameters level, kp_base, kd_base, force_limit, enabled."""
    def __init__(self, fmu_path='ATMD.fmu', start_time=0.0, level=5, params=None, instance='atmd'):
        md = read_model_description(fmu_path)
        co = md.coSimulation
        if co is None:
            raise RuntimeError("ATMD FMU must support Co-Simulation.")
        unzipdir = extract(fmu_path)
        self.cs = FMU2Slave(guid=md.guid, unzipDirectory=unzipdir,
                            modelIdentifier=co.modelIdentifier, instanceName=instance)
        self.cs.instantiate()
        self.cs.setupExperiment(startTime=start_time)
        self.cs.enterInitializationMode()
        base = {'level': int(level)}
        if params: base.update(params)
        for k, v in base.items():
            var = next((x for x in md.modelVariables if x.name == k), None)
            if var is None: continue
            if var.type == 'Real':     self.cs.setReal([var.valueReference],[float(v)])
            elif var.type == 'Integer':self.cs.setInteger([var.valueReference],[int(v)])
            elif var.type == 'Boolean':self.cs.setBoolean([var.valueReference],[bool(v)])
            elif var.type == 'String': self.cs.setString([var.valueReference],[str(v)])
        self.vr_w   = next(v.valueReference for v in md.modelVariables if v.name=='w_tip')
        self.vr_wd  = next(v.valueReference for v in md.modelVariables if v.name=='wdot_tip')
        vF = next((v for v in md.modelVariables if v.name=='F_act'), None)
        if vF is None:
            outs = [v for v in md.modelVariables if v.causality=='output' and v.type=='Real']
            if not outs: raise RuntimeError("No Real outputs in ATMD FMU.")
            vF = outs[0]
        self.vr_F = vF.valueReference
        self.cs.exitInitializationMode()

    def step_set_get(self, t, dt, w_tip, wdot_tip):
        self.cs.setReal([self.vr_w],  [float(w_tip)])
        self.cs.setReal([self.vr_wd], [float(wdot_tip)])
        self.cs.doStep(currentCommunicationPoint=float(t), communicationStepSize=float(dt))
        return float(self.cs.getReal([self.vr_F])[0])

# ----------------- Build model once -----------------
# Material & section (plane stress)
E, nu, t_thick, rho = 210e9, 0.3, 0.01, 7800.0
D = (E/(1 - nu**2)) * np.array([[1, nu, 0],
                                [nu, 1, 0],
                                [0,  0, (1 - nu)/2]])

# Geometry / mesh
L, H = 1.0, 0.1
nx, ny = 10, 2
nnx, nny = nx+1, ny+1
nnode = nnx*nny; ndof = 2*nnode

xcoords = np.linspace(0, L, nnx)
ycoords = np.linspace(0, H, nny)
X, Y = np.meshgrid(xcoords, ycoords)
nodes = np.vstack([X.flatten(), Y.flatten()]).T

elements = []
for j in range(ny):
    for i in range(nx):
        n1 = j*nnx + i; n2 = n1 + 1; n3 = n2 + nnx; n4 = n1 + nnx
        elements.append([n1, n2, n3, n4])
elements = np.array(elements, dtype=int)

# Assemble K, M
K = np.zeros((ndof, ndof)); M = np.zeros((ndof, ndof))
gauss = [(-1/np.sqrt(3), -1/np.sqrt(3)), (1/np.sqrt(3), -1/np.sqrt(3)),
         (1/np.sqrt(3),  1/np.sqrt(3)), (-1/np.sqrt(3),  1/np.sqrt(3))]
for el in elements:
    Ke = np.zeros((8, 8)); Me = np.zeros((8, 8))
    coords = nodes[el, :]
    for (xi, eta) in gauss:
        N, dN_dxi = shapeQ4(xi, eta)
        B, detJ = Bmatrix(dN_dxi, coords)
        Ke += (B.T @ D @ B) * detJ * t_thick
        Nmat = np.zeros((2, 8))
        for i in range(4):
            Nmat[0, 2*i    ] = N[i]
            Nmat[1, 2*i + 1] = N[i]
        Me += rho * t_thick * (Nmat.T @ Nmat) * detJ
    dofs = []; [dofs.extend([2*n, 2*n+1]) for n in el]
    for i in range(8):
        for j in range(8):
            K[dofs[i], dofs[j]] += Ke[i, j]
            M[dofs[i], dofs[j]] += Me[i, j]

# BCs
fixed_nodes = np.where(nodes[:, 0] == 0)[0]
fixed_dofs = []; [fixed_dofs.extend([2*n, 2*n+1]) for n in fixed_nodes]
free_dofs = np.setdiff1d(np.arange(ndof), fixed_dofs)
Kff = K[np.ix_(free_dofs, free_dofs)]
Mff = M[np.ix_(free_dofs, free_dofs)]

# Tip node (top-right)
tip_candidates = np.where(np.isclose(nodes[:,0], L))[0]
tip_node = tip_candidates[np.argmax(nodes[tip_candidates, 1])]
tip_dof_y = 2*tip_node + 1
tip_idx_red = int(np.where(free_dofs == tip_dof_y)[0][0])

# Right-edge nodes for load application
right_nodes = np.where(nodes[:, 0] == L)[0]
share = np.ones(len(right_nodes)) / max(1, len(right_nodes))

# First mode & simple auto gains
w2, V = np.linalg.eig(np.linalg.solve(Mff, Kff))
w2 = np.real(w2); w2[w2 <= 1e-12] = np.inf
i1 = int(np.argmin(w2)); omega1 = float(np.sqrt(w2[i1])); f1 = omega1/(2*np.pi)
phi1 = np.real(V[:, i1]); m_modal = float(phi1.T @ Mff @ phi1); phi1 /= np.sqrt(m_modal)
zeta_cl = 0.1
kp_est = 0.1 * (omega1**2)
kd_est = 2.0 * zeta_cl * omega1
gain_scale = 2e4    # adjust if needed
kp_base = kp_est * gain_scale
kd_base = kd_est * gain_scale
force_limit = 3000.0
print(f"[AutoTune] f1 ≈ {f1:.1f} Hz, kp_base ≈ {kp_base:.2e}, kd_base ≈ {kd_base:.2e}, limit={force_limit:.0f} N")

# ----------------- One simulation function -----------------
def run_sim(disturb_scale=1.0, atmd_enabled=True, atmd_level=5):
    """Return (T, U_hist, Fdist, Fact, Ftot)."""
    # FMUs (new instances per run so internal states reset)
    disturb = FMUScalarOut("ForceFMU.fmu", out_name='F', params=None, start_time=0.0, instance='dist')
    atmd = ATMDCoSim("ATMD.fmu", start_time=0.0, level=atmd_level,
                     params={'kp_base': kp_base, 'kd_base': kd_base,
                             'force_limit': force_limit, 'enabled': bool(atmd_enabled)},
                     instance='atmd')

    # Time integration
    dt, tf = 1e-5, 5e-3
    steps = int(tf/dt) + 1
    T = np.linspace(0, tf, steps)
    beta, gamma = 1/4, 1/2
    a0, a1 = 1e-4, 1e-7
    Cff = a0*Mff + a1*Kff

    u = np.zeros(len(free_dofs)); v = np.zeros_like(u)

    # initial loads
    Ffull0 = np.zeros(ndof)
    Fd0 = disturb.step_get(0.0, dt) * disturb_scale
    Fc0 = atmd.step_set_get(0.0, dt, 0.0, 0.0) if atmd_enabled else 0.0
    for s, n in zip(share, right_nodes): Ffull0[2*n+1] += s*(Fd0 + Fc0)
    f0 = Ffull0[free_dofs]
    a = np.linalg.solve(Mff, f0 - Cff@v - Kff@u)

    U_hist = np.zeros((steps, len(free_dofs))); U_hist[0] = u
    Fdist = np.zeros(steps); Fdist[0] = Fd0
    Fact  = np.zeros(steps); Fact[0]  = Fc0
    Ftot  = np.zeros(steps); Ftot[0]  = Fd0 + Fc0

    Keff = Kff + (gamma/(beta*dt))*Cff + (1/(beta*dt*dt))*Mff

    for k in range(1, steps):
        t = T[k]
        w_tip = u[tip_idx_red]; wdot_tip = v[tip_idx_red]
        Fd = disturb.step_get(t, dt) * disturb_scale
        Fc = atmd.step_set_get(t, dt, w_tip, wdot_tip) if atmd_enabled else 0.0
        Fdist[k] = Fd; Fact[k] = Fc; Ftot[k] = Fd + Fc

        Ffull = np.zeros(ndof)
        for s, n in zip(share, right_nodes): Ffull[2*n+1] += s*(Fd + Fc)
        f = Ffull[free_dofs]

        u_pred = u + dt*v + dt*dt*(0.5 - beta)*a
        v_pred = v + dt*(1 - gamma)*a
        rhs = f + Mff@(u_pred/(beta*dt*dt)) + Cff@(gamma*u_pred/(beta*dt) - v_pred)
        u_new = np.linalg.solve(Keff, rhs)
        a_new = (u_new - u_pred)/(beta*dt*dt)
        v_new = v_pred + gamma*dt*a_new

        u, v, a = u_new, v_new, a_new
        U_hist[k] = u

    return T, U_hist, Fdist, Fact, Ftot, dt

# ----------------- Run both cases -----------------
# You can crank 'disturb_scale' (e.g., 3.0) to make differences more visible
T_on, U_on, Fd_on, Fc_on, Ft_on, dt = run_sim(disturb_scale=1.0, atmd_enabled=True,  atmd_level=5)
T_off,U_off,Fd_off,Fc_off,Ft_off,_  = run_sim(disturb_scale=1.0, atmd_enabled=False, atmd_level=5)

# tip displacements (mm)
tip_idx = tip_idx_red
tip_on  = U_on [:, tip_idx]*1e3
tip_off = U_off[:, tip_idx]*1e3

# ----------------- Plot: overlay tip (OFF vs ON) + animation for ON -----------------
def von_mises_field(Ufull):
    vm=[]
    for el in elements:
        coords = nodes[el,:]
        dofs=[]; [dofs.extend([2*n,2*n+1]) for n in el]
        uel = Ufull[dofs]
        _, dN_dxi = shapeQ4(0,0)
        B,_ = Bmatrix(dN_dxi, coords)
        strain = B @ uel
        stress = D @ strain
        vm.append(np.sqrt(stress[0]**2 - stress[0]*stress[1] + stress[1]**2 + 3*stress[2]**2))
    return np.array(vm)

scale = 50
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 4))

# Left: deformed (ATMD ON) with von Mises (MPa)
ax1.set_aspect('equal'); ax1.set_xlim(0, L); ax1.set_ylim(-0.2, 0.2)
ax1.set_title("Deformed shape (ATMD ON) – von Mises")
ax1.set_xlabel("x (m)"); ax1.set_ylabel("y (m)")
time_text = ax1.text(0.58, 0.90, '', transform=ax1.transAxes)
polys = [nodes[el] for el in elements]
pcoll = mc.PolyCollection(polys, edgecolor='k', linewidths=0.5)
ax1.add_collection(pcoll)
cbar = plt.colorbar(pcoll, ax=ax1); cbar.set_label("Von Mises stress (MPa)")

# Middle: forces (ATMD ON)
ax2.set_title("Forces vs time (ATMD ON)")
ax2.set_xlabel("t (ms)"); ax2.set_ylabel("Force (N)")
line_fd, = ax2.plot([], [], 'r-', label='Disturbance')
line_fc, = ax2.plot([], [], 'g-', label='ATMD')
line_ft, = ax2.plot([], [], 'k-', label='Total')
ax2.legend(loc='upper right'); ax2.set_xlim(0, T_on[-1]*1e3)
ymin = min(Fd_on.min(), Fc_on.min(), Ft_on.min())*1.2
ymax = max(Fd_on.max(), Fc_on.max(), Ft_on.max())*1.2
if abs(ymax - ymin) < 1e-9: ymax = ymin + 1.0
ax2.set_ylim(ymin, ymax)

# Right: overlay tip displacement (OFF vs ON)
ax3.set_title("Tip displacement (overlay)")
ax3.set_xlabel("t (ms)"); ax3.set_ylabel("w_tip (mm)")
ax3.plot(T_off*1e3, tip_off, '0.6', label='ATMD OFF')  # grey
line_tip_on, = ax3.plot([], [], 'b-', label='ATMD ON')
ax3.legend(loc='upper right'); ax3.set_xlim(0, T_on[-1]*1e3)
m = max(np.max(np.abs(tip_on)), np.max(np.abs(tip_off)), 1e-9)
ax3.set_ylim(-1.1*m, 1.1*m)

def update(frame):
    # deformation & stress (ATMD ON case)
    Ufull = np.zeros(ndof); Ufull[free_dofs] = U_on[frame]
    Uxy = Ufull.reshape((-1,2)); def_nodes = nodes + scale*Uxy
    pcoll.set_verts([def_nodes[el] for el in elements])
    vm = von_mises_field(Ufull)/1e6
    pcoll.set_array(vm); vmin, vmax = float(vm.min()), float(vm.max())
    if abs(vmax - vmin) < 1e-12: vmax = vmin + 1e-6
    pcoll.set_clim(vmin, vmax); cbar.update_normal(pcoll)
    time_text.set_text(f"t = {T_on[frame]*1e3:.2f} ms")

    # forces ATMD ON
    tt = T_on[:frame]*1e3
    line_fd.set_data(tt, Fd_on[:frame])
    line_fc.set_data(tt, Fc_on[:frame])
    line_ft.set_data(tt, Ft_on[:frame])

    # tip overlay
    line_tip_on.set_data(tt, tip_on[:frame])
    return pcoll, time_text, line_fd, line_fc, line_ft, line_tip_on

ani = animation.FuncAnimation(fig, update, frames=len(T_on), interval=30, blit=False, repeat=False)
plt.tight_layout(); plt.show()
