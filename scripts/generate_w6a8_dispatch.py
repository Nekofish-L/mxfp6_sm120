#!/usr/bin/env python3
"""Compile the checked-in SM-aware MXFP6 (W6A8) static dispatch policy into C++."""

import argparse
import hashlib
import json
from pathlib import Path


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def evaluate_policy(
    policy: dict,
    m: int,
    n: int,
    k: int,
    sm_count: int = 0,
    stream_k: bool = True,
) -> tuple[int, int, int, int]:
    """Reference Python evaluator mirroring generated w6a8_dispatch_policy.hpp bit-for-bit.

    Returns (config_id, splits, swizzle, raster_order).
    """
    assert policy["version"] == 1
    assert m > 0 and n > 0 and k > 0
    s = int(sm_count) if sm_count > 0 else int(policy["default_sm_count"])
    assert s > 0
    t = {name: tuple(cfg) for name, cfg in policy["tactics"].items()}
    dec = policy["decode"]
    tr = policy["transition"]
    pf = policy["prefill"]

    nps = float(n) / float(s)
    # A short, narrow down projection fits a single K=512 tile. Avoid
    # Stream-K setup and use smaller M tiles to fill the available SMs.
    narrow_k512 = k == 512 and nps < dec["k512_narrow_nps"]

    # ---- Regime 1: Priority Decode & Small-Batch (M <= 64) ----
    if m <= dec["m_tiny_max"]:
        if nps < dec["m8_narrow_nps"]:
            return t["sb_16x8_k512_wk4"]
        if nps < dec["m8_med_nps"]:
            if k >= dec["m8_med_deep_k"]:
                return t["sb_16x8_k512_wk4"]
            return t["sb_32x8_k256_wk2"]
        if (
            dec["m8_wide_k256_nps_lo"] <= nps < dec["m8_wide_k256_nps_hi"]
            and k <= dec["m8_wide_k256_kmax"]
        ):
            return t["sb_64x8_k256_wk1"]
        return t["sb_64x8_k512_wk2"]

    if m <= dec["m_small_max"]:
        if narrow_k512:
            return t["sb_32x16_k512_wk2"]
        if k <= dec["short_k_max"]:
            return t["sb_64x32_k256_wk1"]
        if nps < dec["m16_med_nps"]:
            return t["sb_32x16_k512_wk2"]
        if nps < dec["m16_wide_nps"] and k <= dec["m16_wide_kmax"]:
            return t["sb_64x16_k256_wk1"]
        return t["sb_32x16_k512_wk2"]

    if m <= dec["m_mid_max"]:
        if nps < dec["m32_ultra_narrow_nps"] and k > dec["short_k_max"]:
            return t["sb_32x16_k512_wk2"]
        if nps < dec["m32_narrow_nps"]:
            return t["sb_32x32_k512_wk2"]
        if nps < dec["m32_wide_nps"]:
            return t["sb_64x32_k256_wk1"]
        if nps < dec["m32_ultra_wide_nps"]:
            return t["pt_32x128_an"]
        return t["sb_64x32_k256_wk1"]

    if m <= dec["m_max"]:
        if narrow_k512:
            return t["sb_64x16_k256_wk1"]
        if k <= dec["short_k_max"]:
            return t["pt_32x128_an"]
        if nps < dec["m64_narrow_nps"]:
            if k >= dec["m64_sk2_min_k"]:
                return t["sb_32x64_k256_sk2"]
            return t["sb_32x32_k512_wk2"]
        if (
            dec["m64_pt32_nps_lo"] <= nps < dec["m64_pt32_nps_hi"]
            and m < dec["m64_pt32_m_lt"]
        ):
            return t["pt_32x128_an"]
        if nps < dec["m64_wide_nps"]:
            return t["pt_64x64_an"]
        if nps < dec["m64_ultra_wide_nps"]:
            return t["cut_64x128_coop"]
        return t["pt_64x64_an"]

    # ---- Regime 2: Transition Batch (65 <= M <= 128) ----
    if m <= tr["m_max"]:
        if narrow_k512:
            return t["sb_64x32_k256_wk1"]
        if k <= tr["short_k_max"]:
            if m <= tr["m_mid96_max"]:
                return t["pt_32x128_an"]
            return t["cut_128x64_sk"] if stream_k else t["cut_64x128_coop"]
        if nps < tr["ultra_narrow_nps"]:
            return (
                t["sb_32x16_k512_wk2"]
                if m <= tr["m_mid96_max"]
                else t["sb_32x32_k512_wk2"]
            )
        if nps < tr["narrow_nps"]:
            if stream_k and m > tr["m_mid96_max"] and k >= tr["narrow_sk2_kmin"]:
                base_128x64 = _cdiv(m, 128) * _cdiv(n, 64)
                if base_128x64 * 2 <= s:
                    return t["cut_128x64_sk2"]
            return t["sb_64x32_k256_wk1"]
        if nps < tr["med_nps"]:
            if (
                m <= tr["m_mid96_max"]
                and _cdiv(m, 32) * _cdiv(n, 128) <= s
                and nps >= tr["med_pt32_nps_min"]
            ):
                return t["pt_32x128_an"]
            if stream_k and k >= tr["med_sk_kmin"]:
                base_128x64 = _cdiv(m, 128) * _cdiv(n, 64)
                return (
                    t["cut_128x64_sk2"]
                    if base_128x64 * 2 <= s
                    else t["cut_128x64_sk"]
                )
            return t["pt_64x64_an"]
        if nps < tr["wide_nps"]:
            if m <= tr["m_mid96_max"] and nps < tr["wide_pt32_nps_max"]:
                return t["pt_32x128_an"]
            if m <= tr["m_mid96_max"] and nps >= tr["wide_coop_nps_min"]:
                return t["cut_64x128_coop"]
            return t["pt_64x128_am"]
        if nps < tr["ultra_wide_nps"]:
            if m <= tr["m_mid96_max"]:
                return t["pt_32x128_an"]
            return t["cut_128x128_pp"]
        t_128x128 = _cdiv(m, 128) * _cdiv(n, 128)
        if t_128x128 > s and m > tr["m_mid96_max"]:
            return t["cut_128x64_sk"] if stream_k else t["pt_128x256"]
        if k >= tr["wide_pp_kmin"] or m > tr["m_mid96_max"]:
            return t["cut_128x128_pp"]
        return t["cut_64x128_coop"]

    # ---- Regime 3: Prefill / Compute-Bound (M >= 129) ----
    best_score = -1.0
    best_cfg = t["cut_128x128_pp"]

    def consider(score: float, cfg: tuple[int, int, int, int]) -> None:
        nonlocal best_score, best_cfg
        if score > best_score:
            best_score = score
            best_cfg = cfg

    def score_tile(
        bm: int, bn: int, peak: float, tiles_override: int = 0
    ) -> tuple[float, int, int, float]:
        tm = _cdiv(m, bm)
        tn = _cdiv(n, bn)
        tiles = tiles_override if tiles_override > 0 else (tm * tn)
        waves = _cdiv(tiles, s)
        raw_eff = float(tiles) / float(waves * s)
        wave_eff = (
            raw_eff
            if waves <= 2
            else (
                pf["multiwave_raw_weight"] * raw_eff
                + (1.0 - pf["multiwave_raw_weight"])
            )
        )
        pad_eff = (float(m) * float(n)) / (float(tm * bm) * float(tn * bn))
        return (
            peak * wave_eff * (pf["pad_base"] + pf["pad_weight"] * pad_eff),
            tiles,
            waves,
            raw_eff,
        )

    pp_eff_peak = pf["pp_128x128_peak"] * (
        float(k) / (float(k) + pf["pp_128x128_k_overhead"])
    )
    sc_128, t128, w128, re128 = score_tile(128, 128, pp_eff_peak)
    consider(sc_128, t["cut_128x128_pp"])

    if m >= pf["pt_128x256_min_m"] and k >= pf["pt_128x256_min_k"]:
        t_128x256 = _cdiv(m, 128) * _cdiv(n, 256)
        if float(t_128x256) >= pf["pt_128x256_min_ratio"] * float(s):
            base_p = (
                pf["pt_128x256_peak_wide"]
                if nps >= pf["pt_128x256_wide_nps"]
                else pf["pt_128x256_peak_std"]
            )
            eff_p = base_p * (
                float(k) / (float(k) + pf["pt_128x256_k_overhead"])
            )
            sc, _, _, _ = score_tile(128, 256, eff_p)
            consider(sc, t["pt_128x256"])

    if m >= pf["pt_256x128_min_m"] and k >= pf["pt_256x128_min_k"]:
        t_256x128 = _cdiv(m, 256) * _cdiv(n, 128)
        if float(t_256x128) >= pf["pt_256x128_min_ratio"] * float(s):
            eff_p = pf["pt_256x128_peak"] * (
                float(k) / (float(k) + pf["pt_256x128_k_overhead"])
            )
            sc, _, _, _ = score_tile(256, 128, eff_p)
            consider(sc, t["pt_256x128"])

    sk_re_max = (
        pf["streamk_w2_max_raw_eff"]
        if w128 == 2
        else pf["streamk_max_raw_eff"]
    )
    if (
        stream_k
        and m >= pf["streamk_min_m"]
        and k >= pf["streamk_min_k"]
        and w128 >= pf["streamk_min_waves"]
        and re128 < sk_re_max
    ):
        tm, tn = _cdiv(m, 128), _cdiv(n, 128)
        pad_eff = (float(m) * float(n)) / (float(tm * 128) * float(tn * 128))
        sk_eff = pf["streamk_eff"] * (
            float(k) / (float(k) + pf["streamk_k_overhead"])
        )
        consider(
            pf["streamk_peak"]
            * sk_eff
            * (pf["pad_base"] + pf["pad_weight"] * pad_eff),
            t["cut_128x128_sk"],
        )

    if (
        stream_k
        and m >= pf["sk2_128_min_m"]
        and k >= pf["sk2_128_min_k"]
        and float(t128) < pf["sk2_128_max_tile_ratio"] * float(s)
    ):
        sk2_p = pf["sk2_128_peak"] * (
            float(k) / (float(k) + pf["sk2_128_k_overhead"])
        )
        sc_sk2, _, _, _ = score_tile(128, 128, sk2_p, t128 * 2)
        consider(sc_sk2, t["cut_128x128_sk2"])

    if stream_k and m <= pf["sk2_64_max_m"] and k >= pf["sk2_64_min_k"]:
        t_128x64 = _cdiv(m, 128) * _cdiv(n, 64)
        if float(t_128x64) < pf["sk2_64_max_tile_ratio"] * float(s):
            sk2_p = pf["sk2_64_peak"] * (
                float(k) / (float(k) + pf["sk2_64_k_overhead"])
            )
            sc_sk2, _, _, _ = score_tile(128, 64, sk2_p, t_128x64 * 2)
            consider(sc_sk2, t["cut_128x64_sk2"])

    m_rem128 = m % 128
    if t128 < s or (m <= pf["coop_64x128_max_m"] and 0 < m_rem128 <= 64):
        if 0 < m_rem128 <= 64 and m <= pf["coop_64x128_max_m"]:
            peak = pf["coop_64x128_peak_half"]
        elif m <= pf["coop_64x128_max_m"]:
            peak = pf["coop_64x128_peak_small"]
        else:
            peak = pf["coop_64x128_peak_tall"]
        sc, _, _, _ = score_tile(64, 128, peak)
        consider(sc, t["cut_64x128_coop"])

    if t128 < s:
        sc_64x128, _, _, _ = score_tile(64, 128, pf["pt_64x128_peak"])
        consider(sc_64x128, t["pt_64x128_am"])
        sc_64x64, _, _, _ = score_tile(64, 64, pf["pt_64x64_peak"])
        consider(sc_64x64, t["pt_64x64_an"])
        if m <= pf["sb_64x32_max_m"] and nps < tr["narrow_nps"]:
            sc_sb, _, _, _ = score_tile(32, 64, pf["sb_64x32_peak"])
            consider(sc_sb, t["sb_64x32_k256_wk1"])

    return best_cfg


def _cfg_lit(cfg: list[int]) -> str:
    assert len(cfg) == 4 and all(isinstance(v, int) for v in cfg)
    return "W6A8PolicyConfig{" + ", ".join(map(str, cfg)) + "}"


def generate(source: Path) -> str:
    policy = json.loads(source.read_text())
    assert policy["version"] == 1, f"Unsupported W6A8 dispatch policy version: {policy.get('version')}"
    t = policy["tactics"]
    dec = policy["decode"]
    tr = policy["transition"]
    pf = policy["prefill"]
    sha = hashlib.sha256(source.read_bytes()).hexdigest()

    def lit(name: str) -> str:
        return _cfg_lit(t[name])

    def flt(val: float) -> str:
        return repr(float(val))

    return f"""#pragma once
// Generated by scripts/generate_w6a8_dispatch.py from python/mxfp6/w6a8_dispatch.json.
#include <cstdint>

namespace mxfp6_w6a8_policy {{

struct W6A8PolicyConfig {{
  int64_t config_id;
  int64_t splits;
  int64_t swizzle;
  int64_t raster_order;
}};

inline constexpr char policy_sha256[] = "{sha}";
inline constexpr int64_t default_policy_sm_count = {int(policy["default_sm_count"])};
inline constexpr int64_t num_configs = {max(cfg[0] for cfg in t.values()) + 1};

inline int64_t dispatch_cdiv(int64_t a, int64_t b) {{
  return (a + b - 1) / b;
}}

inline W6A8PolicyConfig select_config(int64_t m, int64_t n, int64_t k,
                                      int64_t sm_count = default_policy_sm_count,
                                      bool stream_k = true) {{
  const int64_t s = sm_count > 0 ? sm_count : default_policy_sm_count;
  const double sd = static_cast<double>(s);
  const double nps = static_cast<double>(n) / sd;
  const bool narrow_k512 = k == 512 && nps < {flt(dec["k512_narrow_nps"])};

  // ---- Regime 1: Priority Decode & Small-Batch (M <= {int(dec["m_max"])}) ----
  if (m <= {int(dec["m_tiny_max"])}) {{
    if (nps < {flt(dec["m8_narrow_nps"])}) {{
      return {lit("sb_16x8_k512_wk4")};
    }}
    if (nps < {flt(dec["m8_med_nps"])}) {{
      if (k >= {int(dec["m8_med_deep_k"])}) {{
        return {lit("sb_16x8_k512_wk4")};
      }}
      return {lit("sb_32x8_k256_wk2")};
    }}
    if (nps >= {flt(dec["m8_wide_k256_nps_lo"])} &&
        nps < {flt(dec["m8_wide_k256_nps_hi"])} &&
        k <= {int(dec["m8_wide_k256_kmax"])}) {{
      return {lit("sb_64x8_k256_wk1")};
    }}
    return {lit("sb_64x8_k512_wk2")};
  }}

  if (m <= {int(dec["m_small_max"])}) {{
    if (narrow_k512) return {lit("sb_32x16_k512_wk2")};
    if (k <= {int(dec["short_k_max"])}) {{
      return {lit("sb_64x32_k256_wk1")};
    }}
    if (nps < {flt(dec["m16_med_nps"])}) {{
      return {lit("sb_32x16_k512_wk2")};
    }}
    if (nps < {flt(dec["m16_wide_nps"])} && k <= {int(dec["m16_wide_kmax"])}) {{
      return {lit("sb_64x16_k256_wk1")};
    }}
    return {lit("sb_32x16_k512_wk2")};
  }}

  if (m <= {int(dec["m_mid_max"])}) {{
    if (nps < {flt(dec["m32_ultra_narrow_nps"])} && k > {int(dec["short_k_max"])}) {{
      return {lit("sb_32x16_k512_wk2")};
    }}
    if (nps < {flt(dec["m32_narrow_nps"])}) {{
      return {lit("sb_32x32_k512_wk2")};
    }}
    if (nps < {flt(dec["m32_wide_nps"])}) {{
      return {lit("sb_64x32_k256_wk1")};
    }}
    if (nps < {flt(dec["m32_ultra_wide_nps"])}) {{
      return {lit("pt_32x128_an")};
    }}
    return {lit("sb_64x32_k256_wk1")};
  }}

  if (m <= {int(dec["m_max"])}) {{
    if (narrow_k512) return {lit("sb_64x16_k256_wk1")};
    if (k <= {int(dec["short_k_max"])}) {{
      return {lit("pt_32x128_an")};
    }}
    if (nps < {flt(dec["m64_narrow_nps"])}) {{
      if (k >= {int(dec["m64_sk2_min_k"])}) {{
        return {lit("sb_32x64_k256_sk2")};
      }}
      return {lit("sb_32x32_k512_wk2")};
    }}
    if (nps >= {flt(dec["m64_pt32_nps_lo"])} &&
        nps < {flt(dec["m64_pt32_nps_hi"])} && m < {int(dec["m64_pt32_m_lt"])}) {{
      return {lit("pt_32x128_an")};
    }}
    if (nps < {flt(dec["m64_wide_nps"])}) {{
      return {lit("pt_64x64_an")};
    }}
    if (nps < {flt(dec["m64_ultra_wide_nps"])}) {{
      return {lit("cut_64x128_coop")};
    }}
    return {lit("pt_64x64_an")};
  }}

  // ---- Regime 2: Transition Batch ({int(dec["m_max"]) + 1} <= M <= {int(tr["m_max"])}) ----
  if (m <= {int(tr["m_max"])}) {{
    if (narrow_k512) return {lit("sb_64x32_k256_wk1")};
    if (k <= {int(tr["short_k_max"])}) {{
      if (m <= {int(tr["m_mid96_max"])}) {{
        return {lit("pt_32x128_an")};
      }}
      return stream_k ? {lit("cut_128x64_sk")} : {lit("cut_64x128_coop")};
    }}
    if (nps < {flt(tr["ultra_narrow_nps"])}) {{
      return (m <= {int(tr["m_mid96_max"])}) ? {lit("sb_32x16_k512_wk2")} : {lit("sb_32x32_k512_wk2")};
    }}
    if (nps < {flt(tr["narrow_nps"])}) {{
      if (stream_k && m > {int(tr["m_mid96_max"])} && k >= {int(tr["narrow_sk2_kmin"])}) {{
        const int64_t base_128x64 = dispatch_cdiv(m, 128) * dispatch_cdiv(n, 64);
        if (base_128x64 * 2 <= s) {{
          return {lit("cut_128x64_sk2")};
        }}
      }}
      return {lit("sb_64x32_k256_wk1")};
    }}
    if (nps < {flt(tr["med_nps"])}) {{
      if (m <= {int(tr["m_mid96_max"])} &&
          dispatch_cdiv(m, 32) * dispatch_cdiv(n, 128) <= s &&
          nps >= {flt(tr["med_pt32_nps_min"])}) {{
        return {lit("pt_32x128_an")};
      }}
      if (stream_k && k >= {int(tr["med_sk_kmin"])}) {{
        const int64_t base_128x64 = dispatch_cdiv(m, 128) * dispatch_cdiv(n, 64);
        return (base_128x64 * 2 <= s) ? {lit("cut_128x64_sk2")} : {lit("cut_128x64_sk")};
      }}
      return {lit("pt_64x64_an")};
    }}
    if (nps < {flt(tr["wide_nps"])}) {{
      if (m <= {int(tr["m_mid96_max"])} && nps < {flt(tr["wide_pt32_nps_max"])}) {{
        return {lit("pt_32x128_an")};
      }}
      if (m <= {int(tr["m_mid96_max"])} && nps >= {flt(tr["wide_coop_nps_min"])}) {{
        return {lit("cut_64x128_coop")};
      }}
      return {lit("pt_64x128_am")};
    }}
    if (nps < {flt(tr["ultra_wide_nps"])}) {{
      if (m <= {int(tr["m_mid96_max"])}) {{
        return {lit("pt_32x128_an")};
      }}
      return {lit("cut_128x128_pp")};
    }}
    const int64_t t_128x128 = dispatch_cdiv(m, 128) * dispatch_cdiv(n, 128);
    if (t_128x128 > s && m > {int(tr["m_mid96_max"])}) {{
      return stream_k ? {lit("cut_128x64_sk")} : {lit("pt_128x256")};
    }}
    if (k >= {int(tr["wide_pp_kmin"])} || m > {int(tr["m_mid96_max"])}) {{
      return {lit("cut_128x128_pp")};
    }}
    return {lit("cut_64x128_coop")};
  }}

  // ---- Regime 3: Prefill / Compute-Bound (M >= {int(tr["m_max"]) + 1}) ----
  double best_score = -1.0;
  W6A8PolicyConfig best_cfg = {lit("cut_128x128_pp")};
  auto consider = [&](double score, W6A8PolicyConfig cfg) {{
    if (score > best_score) {{
      best_score = score;
      best_cfg = cfg;
    }}
  }};

  auto score_tile = [&](int64_t bm, int64_t bn, double peak, int64_t tiles_override,
                        int64_t& out_tiles, int64_t& out_waves, double& out_raw_eff) -> double {{
    const int64_t tm = dispatch_cdiv(m, bm);
    const int64_t tn = dispatch_cdiv(n, bn);
    const int64_t tiles = tiles_override > 0 ? tiles_override : (tm * tn);
    const int64_t waves = dispatch_cdiv(tiles, s);
    const double raw_eff = static_cast<double>(tiles) / static_cast<double>(waves * s);
    const double wave_eff = (waves <= 2)
        ? raw_eff
        : ({flt(pf["multiwave_raw_weight"])} * raw_eff + (1.0 - {flt(pf["multiwave_raw_weight"])}));
    const double pad_eff =
        (static_cast<double>(m) * static_cast<double>(n)) /
        (static_cast<double>(tm * bm) * static_cast<double>(tn * bn));
    out_tiles = tiles;
    out_waves = waves;
    out_raw_eff = raw_eff;
    return peak * wave_eff * ({flt(pf["pad_base"])} + {flt(pf["pad_weight"])} * pad_eff);
  }};

  int64_t tmp_t = 0;
  int64_t tmp_w = 0;
  double tmp_re = 0.0;

  const double kd = static_cast<double>(k);
  const double pp_eff_peak =
      {flt(pf["pp_128x128_peak"])} * (kd / (kd + {flt(pf["pp_128x128_k_overhead"])}));
  int64_t t128 = 0;
  int64_t w128 = 0;
  double re128 = 0.0;
  consider(score_tile(128, 128, pp_eff_peak, 0, t128, w128, re128), {lit("cut_128x128_pp")});

  if (m >= {int(pf["pt_128x256_min_m"])} && k >= {int(pf["pt_128x256_min_k"])}) {{
    const int64_t t_128x256 = dispatch_cdiv(m, 128) * dispatch_cdiv(n, 256);
    if (static_cast<double>(t_128x256) >= {flt(pf["pt_128x256_min_ratio"])} * sd) {{
      const double base_p =
          (nps >= {flt(pf["pt_128x256_wide_nps"])})
              ? {flt(pf["pt_128x256_peak_wide"])}
              : {flt(pf["pt_128x256_peak_std"])};
      const double eff_p = base_p * (kd / (kd + {flt(pf["pt_128x256_k_overhead"])}));
      consider(score_tile(128, 256, eff_p, 0, tmp_t, tmp_w, tmp_re), {lit("pt_128x256")});
    }}
  }}

  if (m >= {int(pf["pt_256x128_min_m"])} && k >= {int(pf["pt_256x128_min_k"])}) {{
    const int64_t t_256x128 = dispatch_cdiv(m, 256) * dispatch_cdiv(n, 128);
    if (static_cast<double>(t_256x128) >= {flt(pf["pt_256x128_min_ratio"])} * sd) {{
      const double eff_p =
          {flt(pf["pt_256x128_peak"])} * (kd / (kd + {flt(pf["pt_256x128_k_overhead"])}));
      consider(score_tile(256, 128, eff_p, 0, tmp_t, tmp_w, tmp_re), {lit("pt_256x128")});
    }}
  }}

  const double sk_re_max =
      (w128 == 2) ? {flt(pf["streamk_w2_max_raw_eff"])} : {flt(pf["streamk_max_raw_eff"])};
  if (stream_k &&
      m >= {int(pf["streamk_min_m"])} &&
      k >= {int(pf["streamk_min_k"])} &&
      w128 >= {int(pf["streamk_min_waves"])} &&
      re128 < sk_re_max) {{
    const int64_t tm = dispatch_cdiv(m, 128);
    const int64_t tn = dispatch_cdiv(n, 128);
    const double pad_eff =
        (static_cast<double>(m) * static_cast<double>(n)) /
        (static_cast<double>(tm * 128) * static_cast<double>(tn * 128));
    const double sk_eff =
        {flt(pf["streamk_eff"])} * (kd / (kd + {flt(pf["streamk_k_overhead"])}));
    consider({flt(pf["streamk_peak"])} * sk_eff * ({flt(pf["pad_base"])} + {flt(pf["pad_weight"])} * pad_eff),
             {lit("cut_128x128_sk")});
  }}

  if (stream_k &&
      m >= {int(pf["sk2_128_min_m"])} &&
      k >= {int(pf["sk2_128_min_k"])} &&
      static_cast<double>(t128) < {flt(pf["sk2_128_max_tile_ratio"])} * sd) {{
    const double sk2_p =
        {flt(pf["sk2_128_peak"])} * (kd / (kd + {flt(pf["sk2_128_k_overhead"])}));
    consider(score_tile(128, 128, sk2_p, t128 * 2, tmp_t, tmp_w, tmp_re), {lit("cut_128x128_sk2")});
  }}

  if (stream_k && m <= {int(pf["sk2_64_max_m"])} && k >= {int(pf["sk2_64_min_k"])}) {{
    const int64_t t_128x64 = dispatch_cdiv(m, 128) * dispatch_cdiv(n, 64);
    if (static_cast<double>(t_128x64) < {flt(pf["sk2_64_max_tile_ratio"])} * sd) {{
      const double sk2_p =
          {flt(pf["sk2_64_peak"])} * (kd / (kd + {flt(pf["sk2_64_k_overhead"])}));
      consider(score_tile(128, 64, sk2_p, t_128x64 * 2, tmp_t, tmp_w, tmp_re), {lit("cut_128x64_sk2")});
    }}
  }}

  const int64_t m_rem128 = m % 128;
  if (t128 < s || (m <= {int(pf["coop_64x128_max_m"])} && m_rem128 > 0 && m_rem128 <= 64)) {{
    double peak = {flt(pf["coop_64x128_peak_tall"])};
    if (m_rem128 > 0 && m_rem128 <= 64 && m <= {int(pf["coop_64x128_max_m"])}) {{
      peak = {flt(pf["coop_64x128_peak_half"])};
    }} else if (m <= {int(pf["coop_64x128_max_m"])}) {{
      peak = {flt(pf["coop_64x128_peak_small"])};
    }}
    consider(score_tile(64, 128, peak, 0, tmp_t, tmp_w, tmp_re), {lit("cut_64x128_coop")});
  }}

  if (t128 < s) {{
    consider(score_tile(64, 128, {flt(pf["pt_64x128_peak"])}, 0, tmp_t, tmp_w, tmp_re),
             {lit("pt_64x128_am")});
    consider(score_tile(64, 64, {flt(pf["pt_64x64_peak"])}, 0, tmp_t, tmp_w, tmp_re),
             {lit("pt_64x64_an")});
    if (m <= {int(pf["sb_64x32_max_m"])} && nps < {flt(tr["narrow_nps"])}) {{
      consider(score_tile(32, 64, {flt(pf["sb_64x32_peak"])}, 0, tmp_t, tmp_w, tmp_re),
               {lit("sb_64x32_k256_wk1")});
    }}
  }}

  return best_cfg;
}}

}} // namespace mxfp6_w6a8_policy
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    text = generate(a.source)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if not a.output.exists() or a.output.read_text() != text:
        a.output.write_text(text)
