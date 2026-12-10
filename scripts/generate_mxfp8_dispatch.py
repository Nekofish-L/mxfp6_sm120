#!/usr/bin/env python3
"""Compile the checked-in SM-aware MXFP8 static dispatch policy into C++."""

import argparse
import hashlib
import json
from pathlib import Path


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def evaluate_policy(policy: dict, m: int, n: int, k: int, sm_count: int = 0) -> tuple[int, int, int, int]:
    """Reference Python evaluator mirroring generated dispatch_policy.hpp bit-for-bit."""
    assert policy["version"] == 3
    assert m > 0 and n > 0 and k > 0
    s = int(sm_count) if sm_count > 0 else int(policy["default_sm_count"])
    assert s > 0
    t = {name: tuple(cfg) for name, cfg in policy["tactics"].items()}
    dec = policy["decode"]
    tr = policy["transition"]
    pf = policy["prefill"]

    n_per_sm = float(n) / float(s)

    # ---- Regime 1: Decode / Small-Batch (M <= 32) ----
    if m <= dec["m_mid_max"]:
        if n_per_sm < dec["narrow_n_per_sm"]:
            if m <= dec["m_small_max"] or n_per_sm < dec["ultra_narrow_n_per_sm"]:
                return t["sb_8x16_wk4"]
            return t["sb_16x32_wk2"]
        wide_thresh = dec["wide_m8_n_per_sm"] if m <= dec["m_small_max"] else dec["wide_m16_n_per_sm"]
        if n_per_sm < wide_thresh:
            if m <= dec["m_small_max"] and (
                k >= dec["ultra_deep_k_min"]
                or (k <= dec["short_k_max"] and n_per_sm < dec["short_k_n_per_sm"])
            ):
                return t["sb_8x16_wk4"]
            if k <= dec["short_k_max"] and m > dec["m_small_max"] and n_per_sm < dec["short_k_n_per_sm"]:
                return t["sb_16x32_wk2"]
            return t["sb_8x64"]
        if n_per_sm >= dec["ultra_wide_n_per_sm"] and k <= dec["stream_k_max"]:
            return t["pt_32x128"]
        return t["sb_16x128"]

    if m <= dec["m_max"]:
        if n_per_sm < dec["narrow_n_per_sm"]:
            if n_per_sm >= dec["m32_tile_32x32_n_per_sm"] or (
                k >= dec["deep_k_min"] and (k <= dec["deep_k_mid_max"] or k >= dec["deep_k_high_min"])
            ):
                return t["sb_32x32_wk2"]
            return t["sb_16x32_wk2"]
        if n_per_sm < dec["medium_m32_n_per_sm"]:
            return t["sb_32x64"]
        if n_per_sm < dec["wide_m32_n_per_sm"]:
            return t["sb_16x128"]
        return t["pt_32x128"]

    # ---- Regime 2: Transition Batch (33 <= M <= 128) ----
    if m <= tr["m_max"]:
        if n_per_sm < tr["ultra_narrow_n_per_sm"]:
            if m <= tr["m_mid_max"] or n_per_sm < tr["tiny_narrow_n_per_sm"]:
                return t["sb_16x32_wk2"]
            return t["sb_32x32_wk2"]

        base_128x64 = _cdiv(m, 128) * _cdiv(n, 64)
        if m <= tr["m_mid_max"]:
            if k >= tr["splitk_k_min"] and float(base_128x64) < tr["splitk_base_tile_ratio"] * float(s):
                if n_per_sm < tr["m64_deep_narrow_n_per_sm"]:
                    if (
                        n_per_sm < tr["m64_deep_wk2_n_per_sm"]
                        and tr["m64_deep_k_lo"] <= k <= tr["m64_deep_k_hi"]
                    ):
                        return t["sb_32x32_wk2"]
                    return t["sb_32x64"]
                return t["rel_64x64_dyn"]
            t_64x128 = _cdiv(m, 64) * _cdiv(n, 128)
            t_32x128 = _cdiv(m, 32) * _cdiv(n, 128)
            if float(t_64x128) >= tr["m64_tile_64x128_ratio"] * float(s):
                if float(t_64x128) >= tr["m64_tile_64x128_wide_ratio"] * float(s):
                    return t["pt_64x128_am"]
                return t["pt_64x128_an"]
            if float(t_32x128) >= tr["m64_tile_32x128_ratio"] * float(s):
                return t["pt_32x128"]
            return t["sb_32x64"] if n_per_sm >= tr["m64_medium_n_per_sm"] else t["sb_32x32_wk2"]

        # 65 <= M <= 96: 3 M-tiles of BM=32 avoid 33-50% padding waste when strictly 1 wave.
        if m <= tr["m_mid96_max"]:
            t_32x64 = _cdiv(m, 32) * _cdiv(n, 64)
            if t_32x64 <= s:
                return t["sb_32x64"]
            t_32x128 = _cdiv(m, 32) * _cdiv(n, 128)
            if k <= dec["stream_k_max"] and t_32x128 <= s:
                return t["pt_32x128"]

        if k >= tr["splitk_m128_k_min"] and base_128x64 * 2 <= s:
            max_splits = min(int(tr["splitk_max_splits"]), max(1, k // int(tr["splitk_k_divisor"])))
            max_1wave = s // max(1, base_128x64)
            splits = 4 if max_1wave >= 4 else (2 if max_1wave >= 2 else 1)
            splits = min(splits, max_splits)
            if splits >= 2:
                base_sk = t["rel_128x64_sk"]
                return (base_sk[0], splits, base_sk[2], base_sk[3])

        t_128x128 = _cdiv(m, 128) * _cdiv(n, 128)
        t_64x128 = _cdiv(m, 64) * _cdiv(n, 128)
        if t_128x128 > s:
            return t["pt_128x256_stream"]
        if float(t_128x128) >= tr["m128_tile_128x128_ratio"] * float(s):
            return t["pt_128x128"]
        if float(t_64x128) >= tr["m128_tile_64x128_ratio"] * float(s):
            return t["pt_64x128_am"]
        return t["pt_64x64"]

    # ---- Regime 3: Prefill / Compute-Bound (M >= 129) ----
    best_score = -1.0
    best_cfg = t["rel_128x128_dyn"]

    def consider(score: float, cfg: tuple[int, int, int, int]) -> None:
        nonlocal best_score, best_cfg
        if score > best_score:
            best_score = score
            best_cfg = cfg

    def score_tile(bm: int, bn: int, peak: float, tiles_override: int = 0) -> tuple[float, int, int, float]:
        tm = _cdiv(m, bm)
        tn = _cdiv(n, bn)
        tiles = tiles_override if tiles_override > 0 else (tm * tn)
        waves = _cdiv(tiles, s)
        raw_eff = float(tiles) / float(waves * s)
        wave_eff = raw_eff if waves <= 2 else (pf["multiwave_raw_weight"] * raw_eff + (1.0 - pf["multiwave_raw_weight"]))
        pad_eff = (float(m) * float(n)) / (float(tm * bm) * float(tn * bn))
        return peak * wave_eff * (pf["pad_base"] + pf["pad_weight"] * pad_eff), tiles, waves, raw_eff

    # 256x128
    if m >= pf["pt_256x128_min_m"]:
        tiles = _cdiv(m, 256) * _cdiv(n, 128)
        if float(tiles) >= pf["big_tile_min_ratio"] * float(s):
            waves = _cdiv(tiles, s)
            kf = 1.0 if (k > pf["short_k_max"] or waves == 1) else pf["big_tile_short_k_scale"]
            sc, _, _, _ = score_tile(256, 128, pf["pt_256x128_peak"] * kf)
            consider(sc, t["pt_256x128"])

    # 128x256
    if m >= pf["pt_128x256_min_m"]:
        tiles = _cdiv(m, 128) * _cdiv(n, 256)
        if float(tiles) >= pf["big_tile_min_ratio"] * float(s):
            waves = _cdiv(tiles, s)
            kf = 1.0 if (k > pf["short_k_max"] or waves == 1) else pf["big_tile_short_k_scale"]
            cfg_128x256 = (
                t["pt_128x256_stream"]
                if _cdiv(m, 128) <= pf["pt_128x256_stream_max_mtiles"]
                else t["pt_128x256_reuse"]
            )
            base_p = (
                pf["pt_128x256_peak_wide"]
                if (float(n) > float(m) * pf["pt_128x256_wide_aspect"] or (m % 256 != 0))
                else pf["pt_128x256_peak_tall"]
            )
            sc, _, _, _ = score_tile(128, 256, base_p * kf)
            consider(sc, cfg_128x256)

    # 128x128 (short-K 1-wave pipe_tile, large-M swizzled 909, or dynamic 781)
    t128 = _cdiv(m, 128) * _cdiv(n, 128)
    if k <= pf["short_k_max"] and t128 <= s:
        cfg_128 = t["pt_128x128"]
        peak_128 = pf["pt_128x128_one_wave_peak"]
    elif (
        k >= pf["rel_128x128_swz_min_k"]
        and m >= pf["rel_128x128_swz_min_m"]
        and m % (128 * t["rel_128x128_swz8"][2]) == 0
        and n >= pf["rel_128x128_swz_min_n"]
        and t128 >= pf["rel_128x128_swz_min_waves"] * s
    ):
        cfg_128 = t["rel_128x128_swz8"]
        peak_128 = pf["rel_128x128_swz_peak"]
    else:
        cfg_128 = t["rel_128x128_dyn"]
        peak_128 = pf["rel_128x128_dyn_peak"]
    sc_128, _, w128, re128 = score_tile(128, 128, peak_128)
    consider(sc_128, cfg_128)

    # 128x128 Split-K=2 for deep K under-occupied on SMs
    if m >= pf["sk2_min_m"] and k >= pf["sk2_min_k"] and float(t128) < pf["sk2_max_tile_ratio"] * float(s):
        sc_sk2, _, _, _ = score_tile(
            128, 128, pf["sk2_peak"] * (float(k) / (float(k) + pf["sk2_k_overhead"])), t128 * 2
        )
        consider(sc_sk2, t["rel_128x128_sk2"])

    # 128x128 Stream-K for deep K multi-wave tail quantization
    if (
        m >= pf["streamk_min_m"]
        and k >= pf["streamk_min_k"]
        and w128 >= pf["streamk_min_waves"]
        and re128 < pf["streamk_max_raw_eff"]
    ):
        tm, tn = _cdiv(m, 128), _cdiv(n, 128)
        pad_eff = (float(m) * float(n)) / (float(tm * 128) * float(tn * 128))
        sk_eff = pf["streamk_eff"] * (float(k) / (float(k) + pf["streamk_k_overhead"]))
        consider(pf["streamk_peak"] * sk_eff * (pf["pad_base"] + pf["pad_weight"] * pad_eff), t["rel_128x128_streamk"])

    # 64x128 Coop competes when 128x128 under-fills 1 wave OR when M % 128 in [1..64] (M <= 512)
    # where BM=64 eliminates a full wasted 64-row half-tile compared to BM=128.
    m_rem128 = m % 128
    if t128 < s or (m <= pf["rel_64x128_max_m"] and 0 < m_rem128 <= 64):
        p_64x128 = pf["rel_64x128_peak"] if (m <= pf["rel_64x128_max_m"] or n > m) else pf["rel_64x128_peak_tall"]
        sc_64x128, _, _, _ = score_tile(64, 128, p_64x128)
        consider(sc_64x128, t["rel_64x128_coop"])

    # 128x64, 64x64, and ultra-narrow 32x64 compete only when 128x128 cannot fill 1 full SM wave.
    if t128 < s:
        if m >= pf["pt_128x64_min_m"]:
            p_128x64 = pf["pt_128x64_peak_tall"] if (m >= n or k <= dec["stream_k_max"]) else pf["pt_128x64_peak_wide"]
            sc_128x64, _, _, _ = score_tile(128, 64, p_128x64)
            consider(sc_128x64, t["pt_128x64"])
        sc_64x64, _, _, _ = score_tile(64, 64, pf["pt_64x64_peak"])
        consider(sc_64x64, t["pt_64x64"])
        if m <= pf["sb_32x64_max_m"] and n_per_sm < tr["ultra_narrow_n_per_sm"]:
            sc_32x64, _, _, _ = score_tile(32, 64, pf["sb_32x64_peak"])
            consider(sc_32x64, t["sb_32x64"])

    return best_cfg


def _cfg_lit(cfg: list[int]) -> str:
    assert len(cfg) == 4 and all(isinstance(v, int) for v in cfg)
    return "LaunchConfig{" + ", ".join(map(str, cfg)) + "}"


def generate(source: Path) -> str:
    policy = json.loads(source.read_text())
    assert policy["version"] == 3, f"Unsupported dispatch policy version: {policy.get('version')}"
    t = policy["tactics"]
    dec = policy["decode"]
    tr = policy["transition"]
    pf = policy["prefill"]
    sha = hashlib.sha256(source.read_bytes()).hexdigest()

    def lit(name: str) -> str:
        return _cfg_lit(t[name])

    def flt(val: float) -> str:
        return repr(float(val))

    sk = t["rel_128x64_sk"]
    active_tactics = ", ".join(str(v) for v in sorted({int(cfg[0]) for cfg in t.values()}))
    return f"""#pragma once
// Generated by scripts/generate_mxfp8_dispatch.py from python/mxfp6/mxfp8_dispatch.json.
#include <algorithm>
#include <cstdint>

namespace mxfp8_runtime {{

inline constexpr char policy_sha256[] = "{sha}";
inline constexpr int64_t default_policy_sm_count = {int(policy["default_sm_count"])};
inline constexpr int64_t kActiveTactics[] = {{{active_tactics}}};

inline int64_t dispatch_cdiv(int64_t a, int64_t b) {{
  return (a + b - 1) / b;
}}

inline LaunchConfig select_config(int64_t m, int64_t n, int64_t k,
                                  int64_t sm_count = default_policy_sm_count) {{
  TORCH_CHECK(m > 0 && n > 0 && k > 0, "MXFP8 dimensions must be positive");
  int64_t s = sm_count > 0 ? sm_count : default_policy_sm_count;
  TORCH_CHECK(s > 0, "SM count must be positive");
  const double sd = static_cast<double>(s);
  const double n_per_sm = static_cast<double>(n) / sd;

  // ---- Regime 1: Decode / Small-Batch (M <= {int(dec["m_max"])}) ----
  if (m <= {int(dec["m_mid_max"])}) {{
    if (n_per_sm < {flt(dec["narrow_n_per_sm"])}) {{
      if (m <= {int(dec["m_small_max"])} || n_per_sm < {flt(dec["ultra_narrow_n_per_sm"])}) {{
        return {lit("sb_8x16_wk4")};
      }}
      return {lit("sb_16x32_wk2")};
    }}
    const double wide_thresh = (m <= {int(dec["m_small_max"])}) ? {flt(dec["wide_m8_n_per_sm"])} : {flt(dec["wide_m16_n_per_sm"])};
    if (n_per_sm < wide_thresh) {{
      if (m <= {int(dec["m_small_max"])} &&
          (k >= {int(dec["ultra_deep_k_min"])} ||
           (k <= {int(dec["short_k_max"])} && n_per_sm < {flt(dec["short_k_n_per_sm"])}))) {{
        return {lit("sb_8x16_wk4")};
      }}
      if (k <= {int(dec["short_k_max"])} && m > {int(dec["m_small_max"])} &&
          n_per_sm < {flt(dec["short_k_n_per_sm"])}) {{
        return {lit("sb_16x32_wk2")};
      }}
      return {lit("sb_8x64")};
    }}
    if (n_per_sm >= {flt(dec["ultra_wide_n_per_sm"])} && k <= {int(dec["stream_k_max"])}) {{
      return {lit("pt_32x128")};
    }}
    return {lit("sb_16x128")};
  }}

  if (m <= {int(dec["m_max"])}) {{
    if (n_per_sm < {flt(dec["narrow_n_per_sm"])}) {{
      if (n_per_sm >= {flt(dec["m32_tile_32x32_n_per_sm"])} ||
          (k >= {int(dec["deep_k_min"])} &&
           (k <= {int(dec["deep_k_mid_max"])} || k >= {int(dec["deep_k_high_min"])}))) {{
        return {lit("sb_32x32_wk2")};
      }}
      return {lit("sb_16x32_wk2")};
    }}
    if (n_per_sm < {flt(dec["medium_m32_n_per_sm"])}) return {lit("sb_32x64")};
    if (n_per_sm < {flt(dec["wide_m32_n_per_sm"])}) return {lit("sb_16x128")};
    return {lit("pt_32x128")};
  }}

  // ---- Regime 2: Transition Batch ({int(dec["m_max"]) + 1} <= M <= {int(tr["m_max"])}) ----
  if (m <= {int(tr["m_max"])}) {{
    if (n_per_sm < {flt(tr["ultra_narrow_n_per_sm"])}) {{
      if (m <= {int(tr["m_mid_max"])} || n_per_sm < {flt(tr["tiny_narrow_n_per_sm"])}) {{
        return {lit("sb_16x32_wk2")};
      }}
      return {lit("sb_32x32_wk2")};
    }}

    const int64_t base_128x64 = dispatch_cdiv(m, 128) * dispatch_cdiv(n, 64);
    if (m <= {int(tr["m_mid_max"])}) {{
      if (k >= {int(tr["splitk_k_min"])} &&
          static_cast<double>(base_128x64) < {flt(tr["splitk_base_tile_ratio"])} * sd) {{
        if (n_per_sm < {flt(tr["m64_deep_narrow_n_per_sm"])}) {{
          if (n_per_sm < {flt(tr["m64_deep_wk2_n_per_sm"])} &&
              k >= {int(tr["m64_deep_k_lo"])} && k <= {int(tr["m64_deep_k_hi"])}) {{
            return {lit("sb_32x32_wk2")};
          }}
          return {lit("sb_32x64")};
        }}
        return {lit("rel_64x64_dyn")};
      }}
      const int64_t t_64x128 = dispatch_cdiv(m, 64) * dispatch_cdiv(n, 128);
      const int64_t t_32x128 = dispatch_cdiv(m, 32) * dispatch_cdiv(n, 128);
      if (static_cast<double>(t_64x128) >= {flt(tr["m64_tile_64x128_ratio"])} * sd) {{
        if (static_cast<double>(t_64x128) >= {flt(tr["m64_tile_64x128_wide_ratio"])} * sd) {{
          return {lit("pt_64x128_am")};
        }}
        return {lit("pt_64x128_an")};
      }}
      if (static_cast<double>(t_32x128) >= {flt(tr["m64_tile_32x128_ratio"])} * sd) {{
        return {lit("pt_32x128")};
      }}
      return (n_per_sm >= {flt(tr["m64_medium_n_per_sm"])}) ? {lit("sb_32x64")} : {lit("sb_32x32_wk2")};
    }}

    if (m <= {int(tr["m_mid96_max"])}) {{
      const int64_t t_32x64 = dispatch_cdiv(m, 32) * dispatch_cdiv(n, 64);
      if (t_32x64 <= s) {{
        return {lit("sb_32x64")};
      }}
      const int64_t t_32x128 = dispatch_cdiv(m, 32) * dispatch_cdiv(n, 128);
      if (k <= {int(dec["stream_k_max"])} && t_32x128 <= s) {{
        return {lit("pt_32x128")};
      }}
    }}

    if (k >= {int(tr["splitk_m128_k_min"])} && base_128x64 * 2 <= s) {{
      const int64_t max_splits = std::min<int64_t>(
          {int(tr["splitk_max_splits"])},
          std::max<int64_t>(1, k / {int(tr["splitk_k_divisor"])}));
      const int64_t max_1wave = s / std::max<int64_t>(1, base_128x64);
      int64_t splits = (max_1wave >= 4) ? 4 : (max_1wave >= 2 ? 2 : 1);
      splits = std::min(splits, max_splits);
      if (splits >= 2) {{
        return LaunchConfig{{{int(sk[0])}, splits, {int(sk[2])}, {int(sk[3])}}};
      }}
    }}

    const int64_t t_128x128 = dispatch_cdiv(m, 128) * dispatch_cdiv(n, 128);
    const int64_t t_64x128 = dispatch_cdiv(m, 64) * dispatch_cdiv(n, 128);
    if (t_128x128 > s) {{
      return {lit("pt_128x256_stream")};
    }}
    if (static_cast<double>(t_128x128) >= {flt(tr["m128_tile_128x128_ratio"])} * sd) {{
      return {lit("pt_128x128")};
    }}
    if (static_cast<double>(t_64x128) >= {flt(tr["m128_tile_64x128_ratio"])} * sd) {{
      return {lit("pt_64x128_am")};
    }}
    return {lit("pt_64x64")};
  }}

  // ---- Regime 3: Prefill / Compute-Bound (M >= {int(tr["m_max"]) + 1}) ----
  double best_score = -1.0;
  LaunchConfig best_cfg = {lit("rel_128x128_dyn")};
  auto consider = [&](double score, LaunchConfig cfg) {{
    if (score > best_score) {{
      best_score = score;
      best_cfg = cfg;
    }}
  }};

  auto score_tile = [&](int64_t bm, int64_t bn, double peak, int64_t tiles_override,
                        int64_t& out_waves, double& out_raw_eff) -> double {{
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
    out_waves = waves;
    out_raw_eff = raw_eff;
    return peak * wave_eff * ({flt(pf["pad_base"])} + {flt(pf["pad_weight"])} * pad_eff);
  }};

  int64_t tmp_w = 0;
  double tmp_re = 0.0;

  if (m >= {int(pf["pt_256x128_min_m"])}) {{
    const int64_t tiles = dispatch_cdiv(m, 256) * dispatch_cdiv(n, 128);
    if (static_cast<double>(tiles) >= {flt(pf["big_tile_min_ratio"])} * sd) {{
      const int64_t waves = dispatch_cdiv(tiles, s);
      const double kf = (k > {int(pf["short_k_max"])} || waves == 1) ? 1.0 : {flt(pf["big_tile_short_k_scale"])};
      consider(score_tile(256, 128, {flt(pf["pt_256x128_peak"])} * kf, 0, tmp_w, tmp_re),
               {lit("pt_256x128")});
    }}
  }}

  if (m >= {int(pf["pt_128x256_min_m"])}) {{
    const int64_t tiles = dispatch_cdiv(m, 128) * dispatch_cdiv(n, 256);
    if (static_cast<double>(tiles) >= {flt(pf["big_tile_min_ratio"])} * sd) {{
      const int64_t waves = dispatch_cdiv(tiles, s);
      const double kf = (k > {int(pf["short_k_max"])} || waves == 1) ? 1.0 : {flt(pf["big_tile_short_k_scale"])};
      const LaunchConfig cfg_128x256 =
          (dispatch_cdiv(m, 128) <= {int(pf["pt_128x256_stream_max_mtiles"])})
              ? {lit("pt_128x256_stream")}
              : {lit("pt_128x256_reuse")};
      const double base_p =
          (static_cast<double>(n) > static_cast<double>(m) * {flt(pf["pt_128x256_wide_aspect"])} || (m % 256 != 0))
              ? {flt(pf["pt_128x256_peak_wide"])}
              : {flt(pf["pt_128x256_peak_tall"])};
      consider(score_tile(128, 256, base_p * kf, 0, tmp_w, tmp_re), cfg_128x256);
    }}
  }}

  const int64_t t128 = dispatch_cdiv(m, 128) * dispatch_cdiv(n, 128);
  LaunchConfig cfg_128 = {lit("rel_128x128_dyn")};
  double peak_128 = {flt(pf["rel_128x128_dyn_peak"])};
  if (k <= {int(pf["short_k_max"])} && t128 <= s) {{
    cfg_128 = {lit("pt_128x128")};
    peak_128 = {flt(pf["pt_128x128_one_wave_peak"])};
  }} else if (k >= {int(pf["rel_128x128_swz_min_k"])} &&
             m >= {int(pf["rel_128x128_swz_min_m"])} &&
             (m % {int(128 * t["rel_128x128_swz8"][2])} == 0) &&
             n >= {int(pf["rel_128x128_swz_min_n"])} &&
             t128 >= {int(pf["rel_128x128_swz_min_waves"])} * s) {{
    cfg_128 = {lit("rel_128x128_swz8")};
    peak_128 = {flt(pf["rel_128x128_swz_peak"])};
  }}
  int64_t w128 = 0;
  double re128 = 0.0;
  consider(score_tile(128, 128, peak_128, 0, w128, re128), cfg_128);

  if (m >= {int(pf["sk2_min_m"])} && k >= {int(pf["sk2_min_k"])} && static_cast<double>(t128) < {flt(pf["sk2_max_tile_ratio"])} * sd) {{
    const double sk2_p = {flt(pf["sk2_peak"])} * (static_cast<double>(k) / (static_cast<double>(k) + {flt(pf["sk2_k_overhead"])}));
    consider(score_tile(128, 128, sk2_p, t128 * 2, tmp_w, tmp_re), {lit("rel_128x128_sk2")});
  }}

  if (m >= {int(pf["streamk_min_m"])} && k >= {int(pf["streamk_min_k"])} && w128 >= {int(pf["streamk_min_waves"])} && re128 < {flt(pf["streamk_max_raw_eff"])}) {{
    const int64_t tm = dispatch_cdiv(m, 128);
    const int64_t tn = dispatch_cdiv(n, 128);
    const double pad_eff =
        (static_cast<double>(m) * static_cast<double>(n)) /
        (static_cast<double>(tm * 128) * static_cast<double>(tn * 128));
    const double sk_eff =
        {flt(pf["streamk_eff"])} * (static_cast<double>(k) / (static_cast<double>(k) + {flt(pf["streamk_k_overhead"])}));
    consider({flt(pf["streamk_peak"])} * sk_eff * ({flt(pf["pad_base"])} + {flt(pf["pad_weight"])} * pad_eff),
             {lit("rel_128x128_streamk")});
  }}

  const int64_t m_rem128 = m % 128;
  if (t128 < s || (m <= {int(pf["rel_64x128_max_m"])} && m_rem128 > 0 && m_rem128 <= 64)) {{
    const double p_64x128 =
        (m <= {int(pf["rel_64x128_max_m"])} || n > m)
            ? {flt(pf["rel_64x128_peak"])}
            : {flt(pf["rel_64x128_peak_tall"])};
    consider(score_tile(64, 128, p_64x128, 0, tmp_w, tmp_re),
             {lit("rel_64x128_coop")});
  }}

  if (t128 < s) {{
    if (m >= {int(pf["pt_128x64_min_m"])}) {{
      const double p_128x64 =
          (m >= n || k <= {int(dec["stream_k_max"])})
              ? {flt(pf["pt_128x64_peak_tall"])}
              : {flt(pf["pt_128x64_peak_wide"])};
      consider(score_tile(128, 64, p_128x64, 0, tmp_w, tmp_re), {lit("pt_128x64")});
    }}
    consider(score_tile(64, 64, {flt(pf["pt_64x64_peak"])}, 0, tmp_w, tmp_re), {lit("pt_64x64")});
    if (m <= {int(pf["sb_32x64_max_m"])} && n_per_sm < {flt(tr["ultra_narrow_n_per_sm"])}) {{
      consider(score_tile(32, 64, {flt(pf["sb_32x64_peak"])}, 0, tmp_w, tmp_re), {lit("sb_32x64")});
    }}
  }}

  return best_cfg;
}}

}} // namespace mxfp8_runtime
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
