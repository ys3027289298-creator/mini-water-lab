# wave

Gerstner 波叠加：位移面、解析法线与中心差分法线。

`make test` 跑自检（28 条）。

- 解析法线用切向量叉积 `N = normalize(∂P/∂z × ∂P/∂x)`，不能用 `(−ΣAk cosφ, 1, ...)`
  的旧闭式（它在叠加时误差可达 25°，单波也不对）。
- 中心差分法线 `gerstner_fd`：误差由每波的 `sinc(kh)` 决定，主项 `θ ≈ C h²`。
- `gerstner_fd_bound_deg` / `gerstner_fd_h_max` / `gerstner_fd_guard`：可验证的误差上界、
  按容差反解最大间距、以及 `λ > 2h` 的反号保护。

推导、误差界常数、间距取舍与反例见 [doc/normal-error.md](doc/normal-error.md)，
可视化见 [doc/normal-error.html](doc/normal-error.html)。
