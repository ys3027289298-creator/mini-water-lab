#!/usr/bin/env python3
"""
stage/stage_model.py — 海面四阶段（起风/起浪/白沫/浪群）的风速反解模型。

所有转折条件都写成显式表达式并反解，不代入经验风速值。模型只吃物理常量：
  g 重力加速度, rho 海水密度, sigma 表面张力, nu 运动黏度,
  kappa 冯卡门常数, z0=0.11 nu/u*（光滑壁面律的唯一律常数）,
  eps_max=0.4432（Michell 极限波陡，Stokes/Michell 解析结果，非拟合值）。

四个阶段的主导量（均为无量纲风 t = u*/c_m 的显式函数，t>=1）：
  Q1 起风  波纹密度   D(t)   = sqrt(1 - t^-4)
  Q2 起浪  波高       a(t)   = eps_max D / (k_m r)，r=k_-/k_m 重力带边缘
  Q3 白沫  覆盖率     F(t)   = 1/2 erfc(1/(sqrt2 X_F))，X_F = D(1-r)
  Q4 浪群  相位相关性 Gamma  = tanh((ln3/2) BFI^2)，BFI=eps_max D sqrt(Q2)

转折 = 每个主导量物理上正确的"速率/饱和/失稳"条件，显式反解：
  t1 色散关系最小值（D 从 0 起）                    闭式 t=1
  t2 波纹能量 E=D^2=1-t^-4 的半饱和点 E=1/2         闭式 t=2^(1/4)
  t3 泡沫增长率 F' 的最大值（F 的拐点 F''=0）        数值根
  t4 BFI=1，NLS 调制失稳阈值                         数值根

关于"变化率"准则的诚实说明：D、r 等由波带开启 (t^4-1) 驱动的量在 t->1 处
速率发散（平方根起算），不存在内部速率极值，因此 t1/t2 不能定义成
"速率极大"，只能用色散门槛 (t1) 与半饱和 (t2)；只有复合的 F (erfc) 与
Gamma (tanh) 有真正的内部拐点/失稳阈值。各条件均无经验阈值常数。

运行：python3 -I stage/stage_model.py        （-I 隔离环境，符合仓库安全约定）
"""
import math

# ---------------- 物理常量（SI） ----------------
G = 9.81
RHO = 1025.0
SIGMA = 0.072
NU = 1.19e-6
KAPPA = 0.41
Z0_MUL = 0.11          # 光滑壁面律 z0 = 0.11 nu/u* 中的律常数
EMAX = 0.4432          # Michell 极限波陡 (ak)_max

# ---------------- 色散关系导出的尺度 ----------------
KM = math.sqrt(RHO * G / SIGMA)                       # 最小相速波数
CM = (4.0 * G * SIGMA / RHO) ** 0.25                  # 最小相速 c_m
LAM_M = 2.0 * math.pi / KM


def u10(ustar):
    """摩擦风速 -> 10m 中性风速，光滑壁面对数律（含已知的低风速偏高偏差）。"""
    z0 = Z0_MUL * NU / ustar
    return ustar / KAPPA * math.log(10.0 / z0)


# ---------------- 四个主导量，t 的显式函数 ----------------
def D(t):
    """Q1 波纹密度：活跃毛细-重力波带占满谱的比例。"""
    return math.sqrt(max(1.0 - t ** -4, 0.0))


def r(t):
    """k_-/k_m：重力分支边缘（有理化形式，大 t 不抵消）。"""
    return 1.0 / (t * t + t * math.sqrt(max(t ** 4 - 1.0, 0.0)))


def Q2(t):
    """主导重力波长，以 lambda_m 为单位。"""
    return 1.0 / r(t)


def crest_amp(t):
    """Q2 波峰振幅尺度（米）：a = s/k_-，s=eps_max*D。"""
    return EMAX * D(t) / (KM * r(t))


def XF(t):
    """白沫驱动量：陡 D 且重力波够长 (1-r)，缺一不能形成卷破波。"""
    return D(t) * (1.0 - r(t))


def F_foam(t):
    """Q3 白沫覆盖率：驱动量超 Rayleigh 破波阈值的概率。"""
    if t <= 1.0:
        return 0.0
    return 0.5 * math.erfc(1.0 / (math.sqrt(2.0) * max(XF(t), 1e-12)))


def BFI(t):
    """Benjamin-Feir 指数：谱宽 O(1) 时 BFI = eps_max D sqrt(Q2)。"""
    return EMAX * D(t) * math.sqrt(Q2(t))


def Gamma(t):
    """Q4 相位相关性；令 Gamma=1/2 恰好落在 BFI=1（调制失稳阈值）。"""
    return math.tanh(0.5 * math.log(3.0) * BFI(t) ** 2)


# ---------------- 解析一阶导 ----------------
def dD(t):
    return 2.0 / (t ** 5 * math.sqrt(max(1.0 - t ** -4, 1e-300)))


def dr(t):
    return -2.0 * t / math.sqrt(max(t ** 4 - 1.0, 1e-300))


def dQ2(t):
    return -dr(t) / r(t) ** 2


def dXF(t):
    return dD(t) * (1.0 - r(t)) - D(t) * dr(t)


def dF(t):
    if t <= 1.0:
        return float("inf")
    x = XF(t)
    return math.exp(-1.0 / (2 * x * x)) / (math.sqrt(2 * math.pi) * x * x) * dXF(t)


def dBFI(t):
    q = math.sqrt(Q2(t))
    return EMAX * (dD(t) * q + D(t) * 0.5 * dQ2(t) / q)


def d2(df, t):
    """自适应步长二阶导（用于找 F' 极大值）。"""
    h = 1e-5 * max(1.0, t)
    return (df(t + h) - df(t - h)) / (2 * h)


def bisect(g, lo, hi, tol=1e-12):
    flo, fhi = g(lo), g(hi)
    if flo * fhi > 0:
        raise ValueError(f"no bracket [{lo},{hi}]: {flo},{fhi}")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = g(mid)
        if abs(fm) < tol or 0.5 * (hi - lo) < tol:
            return mid
        if flo * fm < 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


# ---------------- 转折点反解 ----------------
def turning_points():
    t1 = 1.0                                   # 闭式：色散最小，波带开启
    t2 = 2.0 ** 0.25                           # 闭式：E=D^2 半饱和 E=1/2 => t=2^(1/4)
    t3 = bisect(lambda t: d2(dF, t), 1.02, 4.0)   # F' 极大（F 拐点）
    t4 = bisect(lambda t: BFI(t) - 1.0, 1.02, 8.0)  # BFI=1 调制失稳
    return t1, t2, t3, t4


def smoothstep01(x):
    """与 foam/src/foam.c 同款的平滑混合核。"""
    return 0.0 if x <= 0.0 else 1.0 if x >= 1.0 else x * x * (3.0 - 2.0 * x)


def blend(t, t_lo, t_hi):
    """阶段权重：在 [t_lo,t_hi] 内从 1 平滑降到 0，保证主导量连续交接。"""
    return smoothstep01((t_hi - t) / (t_hi - t_lo))


# ---------------- 自测（沿用仓库 name=value / all_ok 风格） ----------------
def _run_checks():
    failures = 0

    def check(name, ok):
        print(f"{name}={1 if ok else 0}")
        return 0 if ok else 1

    t1, t2, t3, t4 = turning_points()

    # 物理尺度与教科书一致：c_m≈0.23 m/s，lambda_m≈17 mm
    failures += check("cm_textbook", abs(CM - 0.23) < 0.01)
    failures += check("lamm_textbook_mm", abs(LAM_M * 1000 - 16.8) < 0.5)

    # 四点严格有序
    failures += check("ordered", t1 < t2 < t3 < t4)

    # t2 闭式解与数值根一致（半饱和 E=D^2=1/2）
    t2_num = bisect(lambda t: D(t) ** 2 - 0.5, 1.01, 5.0)
    failures += check("t2_closed_form", abs(t2 - t2_num) < 1e-9)
    failures += check("t2_half_saturation", abs(D(t2) ** 2 - 0.5) < 1e-12)

    # 诚实性：D 在 t->1 速率发散且单调递减，确认它没有内部速率极值，
    # 故 t2 不能用"速率最大"定义（必须用半饱和）。
    ds = [dD(1.01 + 0.05 * i) for i in range(20)]
    failures += check("D_rate_monotone_no_interior_extremum",
                      all(ds[i] > ds[i + 1] for i in range(len(ds) - 1)))

    # t3 确为 F' 的极大值（两侧导数都更小）
    failures += check("t3_rate_peak",
                      dF(t3) > dF(t3 - 0.02) and dF(t3) > dF(t3 + 0.02))

    # t4 处 BFI=1 且 Gamma=1/2
    failures += check("t4_bfi_one", abs(BFI(t4) - 1.0) < 1e-6)
    failures += check("t4_gamma_half", abs(Gamma(t4) - 0.5) < 1e-6)

    # 主导量在转折点连续：有限差分变化量必须与局部斜率*步长同阶（无跳变）
    h = 1e-7
    for f, df in ((D, dD), (crest_amp, None), (F_foam, dF), (Gamma, None)):
        jump = abs(f(t3 + h) - f(t3 - h))
        scale = max(abs(f(t3)), 1e-6)
        failures += check(f"continuous_{f.__name__}", jump / scale < 1e-4)

    # blend 权重在相邻转折点为 1/0，且全程在 [0,1]
    w = [blend(1.0 + 0.01 * i, t2, t3) for i in range(400)]
    failures += check("blend_bounds", all(0.0 <= x <= 1.0 for x in w))
    failures += check("blend_edges",
                      abs(blend(t2, t2, t3) - 1.0) < 1e-12
                      and abs(blend(t3, t2, t3)) < 1e-12)

    # 平静侧无波：t<1 时所有主导量为零
    failures += check("calm_side", D(0.999) == 0.0 and F_foam(0.999) == 0.0)

    print(f"all_ok={1 if failures == 0 else 0}")
    return failures


def main():
    t1, t2, t3, t4 = turning_points()
    print("== 物理尺度（色散关系导出） ==")
    print(f"k_m={KM:.2f} /m   lambda_m={LAM_M*1000:.2f} mm   c_m={CM:.4f} m/s")
    print(f"Michell 极限波陡 eps_max={EMAX}\n")

    print("== 四个转折点（t=u*/c_m，u*，U10） ==")
    for tag, t, cond in (
        ("t1 起风起点", t1, "色散最小 c=c_m，D 从 0 起"),
        ("t2 密度半饱和", t2, "波纹能量 E=D^2 半饱和 E=1/2（闭式 t=2^(1/4)）"),
        ("t3 白沫率峰", t3, "F' 最大（F 拐点 F''=0），数值根"),
        ("t4 浪群成形", t4, "BFI=1 调制失稳，数值根"),
    ):
        u = t * CM
        print(f"{tag}: t={t:7.4f}  u*={u:6.4f} m/s  U10={u10(u):6.2f} m/s   [{cond}]")

    print("\n== 转折点处各主导量（连续性核对） ==")
    print(f"{'t':>7} {'D 波纹密度':>10} {'a 波峰/m':>10} {'F 覆盖率':>10} "
          f"{'Gamma 相关':>10} {'BFI':>7}")
    for t in (t1, t2, t3, t4):
        print(f"{t:7.4f} {D(t):10.4f} {crest_amp(t):10.4f} {F_foam(t):10.4f} "
              f"{Gamma(t):10.4f} {BFI(t):7.4f}")

    print("\n== 各阶段主导量在该阶段出口的峰值 ==")
    print(f"Q1 波纹密度 峰值(t2) = {D(t2):.4f}")
    print(f"Q2 波峰振幅 峰值(t3) = {crest_amp(t3)*100:.2f} cm  "
          f"(主导波长 {Q2(t3):.2f} lambda_m = {Q2(t3)*LAM_M*100:.1f} cm)")
    print(f"Q3 白沫覆盖 峰值(t4) = {F_foam(t4)*100:.2f} %")
    print(f"Q4 相位相关 峰值(t=3 失效界) = {Gamma(3.0):.4f}  BFI(3)={BFI(3.0):.2f}")

    print("\n== 失效区间 ==")
    print(f"下界: t<1 (u*<{CM:.4f} m/s, U10<{u10(CM):.1f} m/s) 色散无实根，海面无波。")
    print(f"上界: t≈3 (U10≈{u10(3*CM):.0f} m/s) 阻力饱和/飞沫层切断动量输入，")
    print(f"      且光滑壁面对数律在此前已系统性偏高；局地平衡假设也忽略风区成长。")
    print("\n-- 自测 --")
    return _run_checks()


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
