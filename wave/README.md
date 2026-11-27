# wave

`make test` 跑自检。

- `src/wave.c`：Gerstner 波叠加、位移与法线、陡度约束。
- `src/surface.c`：正弦高度场的水面高度与单位法线采样
  （`water_surface_sample`），含三种边界错误码与三条不变式测试；
  默认 float，`-DWATER_DOUBLE` 构建双精度版。设计与精度推导见
  `surface_design.md`。
- `precision_exp.c`：float 与 double 的法线角度误差对照实验，
  支撑设计文档 5.3/5.4 的位深推导。
