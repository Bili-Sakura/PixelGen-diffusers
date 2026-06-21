"""Lagrange interpolation coefficients for Adam-LM sampling."""

from __future__ import annotations


def lagrange_preint_o1(t1, v1, int_t_start, int_t_end):
    int1 = int_t_end - int_t_start
    return int1 * v1, (int1 / int1,)


def lagrange_preint_o2(t1, t2, v1, v2, int_t_start, int_t_end):
    int1 = 0.5 / (t1 - t2) * ((int_t_end - t2) ** 2 - (int_t_start - t2) ** 2)
    int2 = 0.5 / (t2 - t1) * ((int_t_end - t1) ** 2 - (int_t_start - t1) ** 2)
    int_sum = int1 + int2
    return int1 * v1 + int2 * v2, (int1 / int_sum, int2 / int_sum)


def lagrange_preint_o3(t1, t2, t3, v1, v2, v3, int_t_start, int_t_end):
    int1_denom = (t1 - t2) * (t1 - t3)
    int1_end = 1 / 3 * (int_t_end) ** 3 - 1 / 2 * (t2 + t3) * (int_t_end) ** 2 + (t2 * t3) * int_t_end
    int1_start = 1 / 3 * (int_t_start) ** 3 - 1 / 2 * (t2 + t3) * (int_t_start) ** 2 + (t2 * t3) * int_t_start
    int1 = (int1_end - int1_start) / int1_denom
    int2_denom = (t2 - t1) * (t2 - t3)
    int2_end = 1 / 3 * (int_t_end) ** 3 - 1 / 2 * (t1 + t3) * (int_t_end) ** 2 + (t1 * t3) * int_t_end
    int2_start = 1 / 3 * (int_t_start) ** 3 - 1 / 2 * (t1 + t3) * (int_t_start) ** 2 + (t1 * t3) * int_t_start
    int2 = (int2_end - int2_start) / int2_denom
    int3_denom = (t3 - t1) * (t3 - t2)
    int3_end = 1 / 3 * (int_t_end) ** 3 - 1 / 2 * (t1 + t2) * (int_t_end) ** 2 + (t1 * t2) * int_t_end
    int3_start = 1 / 3 * (int_t_start) ** 3 - 1 / 2 * (t1 + t2) * (int_t_start) ** 2 + (t1 * t2) * int_t_start
    int3 = (int3_end - int3_start) / int3_denom
    int_sum = int1 + int2 + int3
    return int1 * v1 + int2 * v2 + int3 * v3, (int1 / int_sum, int2 / int_sum, int3 / int_sum)


def larange_preint_o4(t1, t2, t3, t4, v1, v2, v3, v4, int_t_start, int_t_end):
    int1_denom = (t1 - t2) * (t1 - t3) * (t1 - t4)
    int1_end = (
        1 / 4 * (int_t_end) ** 4
        - 1 / 3 * (t2 + t3 + t4) * (int_t_end) ** 3
        + 1 / 2 * (t3 * t4 + t2 * t3 + t2 * t4) * int_t_end**2
        - t2 * t3 * t4 * int_t_end
    )
    int1_start = (
        1 / 4 * (int_t_start) ** 4
        - 1 / 3 * (t2 + t3 + t4) * (int_t_start) ** 3
        + 1 / 2 * (t3 * t4 + t2 * t3 + t2 * t4) * int_t_start**2
        - t2 * t3 * t4 * int_t_start
    )
    int1 = (int1_end - int1_start) / int1_denom
    int2_denom = (t2 - t1) * (t2 - t3) * (t2 - t4)
    int2_end = (
        1 / 4 * (int_t_end) ** 4
        - 1 / 3 * (t1 + t3 + t4) * (int_t_end) ** 3
        + 1 / 2 * (t3 * t4 + t1 * t3 + t1 * t4) * int_t_end**2
        - t1 * t3 * t4 * int_t_end
    )
    int2_start = (
        1 / 4 * (int_t_start) ** 4
        - 1 / 3 * (t1 + t3 + t4) * (int_t_start) ** 3
        + 1 / 2 * (t3 * t4 + t1 * t3 + t1 * t4) * int_t_start**2
        - t1 * t3 * t4 * int_t_start
    )
    int2 = (int2_end - int2_start) / int2_denom
    int3_denom = (t3 - t1) * (t3 - t2) * (t3 - t4)
    int3_end = (
        1 / 4 * (int_t_end) ** 4
        - 1 / 3 * (t1 + t2 + t4) * (int_t_end) ** 3
        + 1 / 2 * (t4 * t2 + t1 * t2 + t1 * t4) * int_t_end**2
        - t1 * t2 * t4 * int_t_end
    )
    int3_start = (
        1 / 4 * (int_t_start) ** 4
        - 1 / 3 * (t1 + t2 + t4) * (int_t_start) ** 3
        + 1 / 2 * (t4 * t2 + t1 * t2 + t1 * t4) * int_t_start**2
        - t1 * t2 * t4 * int_t_start
    )
    int3 = (int3_end - int3_start) / int3_denom
    int4_denom = (t4 - t1) * (t4 - t2) * (t4 - t3)
    int4_end = (
        1 / 4 * (int_t_end) ** 4
        - 1 / 3 * (t1 + t2 + t3) * (int_t_end) ** 3
        + 1 / 2 * (t3 * t2 + t1 * t2 + t1 * t3) * int_t_end**2
        - t1 * t2 * t3 * int_t_end
    )
    int4_start = (
        1 / 4 * (int_t_start) ** 4
        - 1 / 3 * (t1 + t2 + t3) * (int_t_start) ** 3
        + 1 / 2 * (t3 * t2 + t1 * t2 + t1 * t3) * int_t_start**2
        - t1 * t2 * t3 * int_t_start
    )
    int4 = (int4_end - int4_start) / int4_denom
    int_sum = int1 + int2 + int3 + int4
    return int1 * v1 + int2 * v2 + int3 * v3 + int4 * v4, (
        int1 / int_sum,
        int2 / int_sum,
        int3 / int_sum,
        int4 / int_sum,
    )


def lagrange_preint(order, pre_vs, pre_ts, int_t_start, int_t_end):
    order = min(order, len(pre_vs), len(pre_ts))
    if order == 1:
        return lagrange_preint_o1(pre_ts[-1], pre_vs[-1], int_t_start, int_t_end)
    if order == 2:
        return lagrange_preint_o2(pre_ts[-2], pre_ts[-1], pre_vs[-2], pre_vs[-1], int_t_start, int_t_end)
    if order == 3:
        return lagrange_preint_o3(
            pre_ts[-3], pre_ts[-2], pre_ts[-1], pre_vs[-3], pre_vs[-2], pre_vs[-1], int_t_start, int_t_end
        )
    if order == 4:
        return larange_preint_o4(
            pre_ts[-4], pre_ts[-3], pre_ts[-2], pre_ts[-1],
            pre_vs[-4], pre_vs[-3], pre_vs[-2], pre_vs[-1],
            int_t_start, int_t_end,
        )
    raise ValueError("Invalid order")
