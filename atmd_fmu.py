import numpy as np
from pythonfmu import Fmi2Slave, Real, Integer, Boolean

class ATMD(Fmi2Slave):
    """
    ATMD FMU (FMI 2.0 Co-Sim)
    Inputs:  w_tip [m], wdot_tip [m/s]
    Output:  F_act [N]
    Control: F_act = -(kp * w_tip + kd * wdot_tip), with level scaling and saturation.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # ---- Controller parameters (fixed) with conservative defaults ----
        # Tuned to keep ATMD forces ~same order as your disturbance (hundreds of N)
        self.kp_base     = 1.0e5      # N/m   (↓ from 5e6)
        self.kd_base     = 1.0e3      # N·s/m (↓ from 5e4)
        self.level       = 3          # 1..5  (scales gains by 0.2..1.0)
        self.force_limit = 1.0e3      # N     (↓ from 2e4) hard cap
        self.enabled     = True

        self.register_variable(Real   ("kp_base",     causality="parameter", variability="fixed",   start=self.kp_base))
        self.register_variable(Real   ("kd_base",     causality="parameter", variability="fixed",   start=self.kd_base))
        self.register_variable(Integer("level",       causality="parameter", variability="fixed",   start=self.level))
        self.register_variable(Real   ("force_limit", causality="parameter", variability="fixed",   start=self.force_limit))
        self.register_variable(Boolean("enabled",     causality="parameter", variability="fixed",   start=self.enabled))

        # ---- Inputs (continuous) WITH start values ----
        self.w_tip    = 0.0   # m
        self.wdot_tip = 0.0   # m/s
        self.register_variable(Real("w_tip",    causality="input",  variability="continuous", start=self.w_tip))
        self.register_variable(Real("wdot_tip", causality="input",  variability="continuous", start=self.wdot_tip))

        # ---- Output (continuous) ----
        self.F_act = 0.0
        self.register_variable(Real("F_act", causality="output", variability="continuous"))

        # internal
        self._t = 0.0
        self._scale = 0.6  # overwritten in initialization

        # Optional light input smoothing to avoid noisy derivative amplification
        self._alpha = None    # set in enter_initialization_mode()
        self._w_f   = 0.0
        self._wd_f  = 0.0

    def enter_initialization_mode(self):
        lev = max(1, min(5, int(self.level)))
        self._scale = 0.2 * lev             # 1..5 -> 0.2..1.0

        # choose a mild low-pass (~1 kHz cutoff if dt ~1e-5)
        fc = 1000.0                         # Hz, change if needed
        # alpha used as: y = alpha*y_prev + (1-alpha)*x  with alpha = exp(-2π fc dt)
        # we don't know dt here; approximate for stability if host uses ~1e-5 s
        dt_nom = 1e-5
        self._alpha = float(np.exp(-2*np.pi*fc*dt_nom))
        return super().enter_initialization_mode()

    def do_step(self, current_time, step_size):
        self._t = current_time + step_size

        if not bool(self.enabled):
            self.F_act = 0.0
            return True

        # Light input smoothing (optional but helps with random/disturbance)
        alpha = self._alpha if self._alpha is not None else 0.0
        self._w_f  = alpha*self._w_f  + (1.0-alpha)*float(self.w_tip)
        self._wd_f = alpha*self._wd_f + (1.0-alpha)*float(self.wdot_tip)

        kp = float(self.kp_base) * self._scale
        kd = float(self.kd_base) * self._scale

        # PD control law
        F = -(kp * self._w_f + kd * self._wd_f)

        # Saturation
        lim = abs(float(self.force_limit))
        if lim > 0.0:
            F = float(np.clip(F, -lim, lim))

        self.F_act = float(F)
        return True
