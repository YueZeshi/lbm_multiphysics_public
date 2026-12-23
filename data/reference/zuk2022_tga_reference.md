# Zuk, Tuznik, Rymarz et al. (2022), Computer Physics Communications 278:108407
# "porousGasificationFoam: OpenFOAM extension for thermal and chemical conversion
#  in porous media" — validation data for LBM cross-benchmarking
# Source: data/reference/zotero/zuk2022.txt (pypdf text extraction)
#
# The solver is a multi-region OpenFOAM tool: porous-medium gas flow + heterogeneous
# reactions (drying / gasification / pyrolysis / char combustion / devolatilization)
# + homogeneous gas-phase combustion + radiation. Validation includes two TGA
# experiments: micro-TGA (4mm cube wood, 10 K/min) and macro-TGA (Park's 25.4mm
# sphere at 688K / 879K). Reaction scheme = Park mechanism + drying step.
#
# ---------------- Table 5: kinetics used in the simulations [Park 2010] ----------------
# columns: drying (k0) | wood pyrolization (k1) | char1 decomposition (k2) | intermediate (k3)
# Note k1/k2/k3 = Park model-3 (Table 9) + drying added for micro-TGA.
# k0 (drying):  A=1.36e1   E=2.41e4   dH=2.26e6  (fit to micro-TGA)
# k1 (wood->tar): A=2.0e10  E=1.48e5   dH=1.1e5
# k2 (wood->char1): A=2.51e7  E=1.17e5   dH=0
# k3 (char1->gamma*char+(1-gamma)*gas): A=1.38e10 E=1.61e5 dH=-2.10e5, char yield gamma=0.65
#
# ---------------- Table 6: physical properties of wood constituents ----------------
#             rho(kg/m3)  k(W/mK)  cp(J/kgK)
# moisture    1000        0.58     4200
# wood        630         0.25     2400
# char1       630         0.2      1500
# char        630         0.2      1500
# porosity eps=0.4 (wood and chars) -> solid matrix density 1050 kg/m3 (630/0.6)
# surface-to-volume ratio Sigma_conv=1e5 1/m (this work), h_conv=2 W/m2K
# radiation: bulk absorption 0, border absorption 180 1/m over lambda=1.5 mm
#
# ---------------- Table 8: micro-TGA initial & boundary conditions ----------------
# Initial: T=300 K, v=0, p=101300 Pa, N2 inert
# Inlet: N2, T=300 K, v=0.01 m/s, p=zeroGradient
# Walls: T ramp 10 K/min, v=0, p=zeroGradient
# Outlet: T=zeroGradient, v=zeroGradient, p=101300 Pa
# Sample: robinia pseudoacacia wood, initial mass 24 mg, 4 mm cube (ap=4 mm)
# Reactor: af=16 mm, hf=24 mm. Q500 TA thermogravimeter, N2 atmosphere,
# 300 K -> 10 K/min -> 1300 K. Peaks: 380K (drying, ~500 s), 620K (wood, ~1900 s),
# 680K (char1, ~2300 s); complete at t~2400 s (T~700 K), only char remains.
#
# ---------------- Table 9: porous media initial values ----------------
#             porosity  moisture  wood  char1  char   Dc (m^-2)
# micro TGA   0.55      0.08      0.92  0      0      6e10
# macro TGA   0.40      0         1.0   0      0      6e10
#
# ---------------- Table 10: macro-TGA (Park 25.4mm sphere) BC ----------------
# Initial: T=305 K for particle, wall temperature elsewhere; v=0; p=101300 Pa; N2
# Inlet: N2, T=305K?, v=0.01 m/s, p=zeroGradient
# Walls: T=879 K or 688 K (constant), v=0, p=zeroGradient
# Outlet: T=zeroGradient, v=zeroGradient, p=101300 Pa
# Geometry: sphere db=25.4 mm in tube df=106 mm, hf=300 mm (Park [62] setup)
# 688K case used to calibrate heat-transfer coefficients, kept fixed afterwards.
# Pyrolysis end times: te=280 s (879 K), te=591 s (688 K) — first time Y_char=1
# (normalized composition in Fig.10 as function of t'=t/te).
# **口径警告 **：这两个 te 是论文图读数（Y_char=1 时刻），**不是**
# LBM 分析脚本用的判据（wood<=10 %*m0 / Y_solid 穿越 / char->90 % 终值）。
# 与 LBM 同判据可比的锚点见下方 "MEASURED FROM RUN" 一节。
#
# ---------------- Benchmark targets (LBM vs porousGasificationFoam vs Park exp) ----------------
# Park exp final solid mass fraction Y (25.4mm sphere): 638K->0.31, 688K->0.27,
# 736K->0.24, 783K->0.21, 831K->0.19, 879K->0.17 (Park Fig.2; = char mass fraction,
# since only char remains; data/reference/park2010_yields.csv).
# Park proposed-model final fractions (Fig.12, model): 879K char~0.17 tar~0.35 gas~0.48.
# macro-TGA mass-loss: OF "good agreement" both 879K/688K; main discrepancy = slower
# onset of pyrolysis. Center temperature shows endothermic then exothermic event
# (exothermic = char1->char conversion, captured by the model).
# micro-TGA: OF mass loss "satisfactory" most of process; radiation speeds conversion
# slightly; experiment shows char volatilization at high T not in scheme.
#
# ---------------- MEASURED FROM RUN — macro-TGA 688 K  ----------------
# Source: local porGasiFoam run outputs (wedge + full3D, 688 K step furnace,
# endTime 1200 s) at //wsl.localhost/Ubuntu2204/home/yzs/dev/benchmarks/of8/
#   macroTGA_688K-{wedge,full3D}/yields.csv + postProcessing/probes/0/Ts
# Regenerate: .venv/Scripts/python.exe scripts/cases/of_macro_tga_anchors.py
# m0 = 5.72806e-3 kg (wedge) / 5.42606e-3 kg (full3D); wedge probe0 sits 0.4 mm
# off-axis, full3D probe0 exactly on axis.
#
# time [s]            wedge   full3D   which LBM script uses this rung
# Y_solid <= 0.90     156.0    199.5   analyze_macro_tga_timeline / _zuk_macro_tga te_90
# Y_solid <= 0.75     212.4    244.8   同上 te_75
# Y_solid <= 0.50     292.2    320.0   同上 te_50
# Y_solid <= 0.25     427.3    450.7   同上 te_25
# wood   <= 0.50*m0   236.9    262.9   -
# wood   <= 0.10*m0   345.8    369.7   analyze_macro_sep.py 判据
# wood   <= 0.01*m0   411.6    434.0   -
# wood   <= 1e-3*m0   429.6    451.5   OF-native "wood exhausted"
# char -> 0.90*final  431.5    453.3   analyze_park_open.py te_90
# char purity 0.99    523.0    547.8   -
# char purity 0.999   678.8    703.3   -
#
# char/m0 @1200 s:    0.2275   0.2302   <- 与 LBM char 终态对比用这个，不是 Park 0.27
# Ts_center @1200 s:  703.4 K  702.4 K
# Ts_avg    @1200 s:  692.8 K  692.8 K  (两者一致；炉温 688 K)
#
# Paper's te=591 s lies between wood<=1e-3 (451.5 s) and char purity 0.99..0.999
# (547.8..703.3 s) — a figure reading, not a reproducible threshold.
# 879 K: no run output on disk (tutorials template only) — te=280 s remains
# paper-only and is NOT cross-checkable; scripts mark it None.
